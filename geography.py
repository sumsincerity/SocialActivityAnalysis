import re
import unicodedata
from collections import defaultdict

from geonamescache import GeonamesCache


MOSCOW = {"москва", "moscow", "мск", "msk", "мsk", "moscow city", "moscow-city"}
MOSCOW_ID = 524901
SEPARATE_PLACES = re.compile(r"[;/–—]|\s+-\s+")


def normalize(text):
    return " ".join(text.casefold().split())


def place_parts(location):
    location = re.sub(r"(?<!\w)new\s*-\s*york(?!\w)", "new-york", location)
    for place in SEPARATE_PLACES.split(location):
        parts = []
        for raw in place.split(","):
            part = raw.strip()
            symbols = "".join(ch for ch in part if unicodedata.category(ch).startswith("S"))
            part = part.strip(symbols + " \ufe0e\ufe0f")
            if part:
                parts.append(part)
        if parts:
            yield parts


def country_names(spark, gazetteer):
    names = {normalize(row["name"]): code for code, row in gazetteer.get_countries().items()}
    locale = spark.sparkContext._jvm.java.util.Locale
    languages = [locale.forLanguageTag(tag) for tag in ("en", "ru", "es", "de", "it", "ar", "uk", "nl")]
    for code in locale.getISOCountries():
        country = locale.forLanguageTag("und-" + code)
        for lang in languages:
            names[normalize(country.getDisplayCountry(lang))] = code
    for code, aliases in {
        "RU": ("рф", "ru", "rus", "российская федерация", "russian federation"),
        "US": ("сша", "us", "usa", "u.s.a", "u.s.a.", "the us"),
        "GB": ("uk", "england"),
    }.items():
        names.update(dict.fromkeys(aliases, code))
    return names


def combine(groups):
    if not groups or "unknown" in groups:
        return "unknown"
    if groups == {"moscow", "russia"}:
        return "russia"
    return next(iter(groups)) if len(groups) == 1 else "unknown"


class LocationResolver:
    def __init__(self, spark, locations):
        gazetteer = GeonamesCache(min_city_population=15000)
        self.countries = country_names(spark, gazetteer)
        states = gazetteer.get_us_states()
        self.states = {code.lower() for code in states} | {normalize(s["name"]) for s in states.values()}

        terms = {part for location in locations for parts in place_parts(location) for part in parts}
        self.cities = defaultdict(set)
        for city in gazetteer.get_cities().values():
            code = "moscow" if city["geonameid"] == MOSCOW_ID else city["countrycode"]
            for name in (city["name"], *city["alternatenames"]):
                key = normalize(name)
                if key in terms:
                    self.cities[key].add(code)

    def resolve(self, location):
        return combine({self._place(parts) for parts in place_parts(location)})

    def _place(self, parts):
        countries = {self.countries[p] for p in parts if p in self.countries}
        if countries:
            if "RU" not in countries:
                return "foreign"
            if len(countries) > 1:
                return "unknown"
            other = [p for p in parts if p not in self.countries]
            if other and all(p in MOSCOW or "moscow" in self.cities[p] for p in other):
                return "moscow"
            return "russia"

        if len(parts) == 2 and parts[1] in self.states:
            candidates = self.cities[parts[0]]
            return "foreign" if not candidates or "US" in candidates else "unknown"
        return combine({self._part_region(part) for part in parts})

    def _part_region(self, part):
        if part in MOSCOW:
            return "moscow"
        if part in {"новгород", "novgorod", "петербург", "петербруг"}:
            return "russia"
        if part == "new-york" or part in self.states:
            return "foreign"
        regions = {"RU": "russia", "moscow": "moscow"}
        return combine({regions.get(code, "foreign") for code in self.cities[part]})
