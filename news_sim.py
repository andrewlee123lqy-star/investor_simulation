"""VTEHub 1.12.0 daily news-event simulator for Stage-3 training.

Mirrors TradingManagerDailyNewsPatch:
  * 5-10 events per game day, deterministic per-day target, weighted by
    commonality, no duplicate def within the same day.
  * event kinds: company, sector, macro, goods (native faction/settlement and
    VTEHub global commodity events).
  * stock effects jump the company value by the news impact (same multiplicative
    / divide rule as NewsWorker_CompanyAction); goods effects shift the product
    price via a persistent, slowly decaying goods factor.
  * impact is scaled by 0.35 by default, matching VTEHub 1.12.0.

News are generated at the start of the day, before that day's price/profit
settlement.  All VTE / VTEHub news delays are 300-6600 ticks (< one game day),
so they are applied in the same daily bar.  The daily bar therefore observes the
event; the next day's return reflects mean reversion and any persistent goods
price effect.  No future information is used.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CATALOG_PATH = HERE / 'news_catalog.json'

SECTORS = ('General', 'Materials', 'Food', 'Arms', 'Apparel', 'Medical', 'Luxury', 'Contraband')
SECTOR_INDEX = {name: index for index, name in enumerate(SECTORS)}

# Companies are assigned one product category consistent with their sector; a
# global/faction/settlement goods event affects only companies whose current
# product is in one of the event's thing categories.
SECTOR_CATEGORIES = {
    'General': ('ResourcesRaw', 'StoneBlocks', 'Foods', 'FoodRaw', 'MeatRaw', 'Textiles', 'Leathers', 'Wools',
                'Medicine', 'Drugs', 'Weapons', 'WeaponsRanged', 'WeaponsMelee', 'Apparel', 'ApparelArmor',
                'Techprints', 'BodyParts', 'MortarShells'),
    'Materials': ('ResourcesRaw', 'StoneBlocks', 'Techprints', 'MortarShells'),
    'Food': ('Foods', 'FoodRaw', 'MeatRaw', 'Wools', 'Leathers'),
    'Arms': ('Weapons', 'WeaponsRanged', 'WeaponsMelee', 'MortarShells', 'ApparelArmor'),
    'Apparel': ('Apparel', 'ApparelArmor', 'Textiles', 'Leathers', 'Wools'),
    'Medical': ('Medicine', 'BodyParts', 'Drugs', 'Techprints'),
    'Luxury': ('Apparel', 'ApparelArmor', 'Textiles', 'Leathers', 'Wools', 'Drugs'),
    'Contraband': ('Drugs', 'Weapons', 'WeaponsRanged', 'ApparelArmor'),
}
CATEGORIES = tuple(sorted({category for values in SECTOR_CATEGORIES.values() for category in values}))
CATEGORY_INDEX = {name: index for index, name in enumerate(CATEGORIES)}
SECTOR_CATEGORY_INDICES = {
    SECTOR_INDEX[sector]: np.array([CATEGORY_INDEX[c] for c in categories], dtype=int)
    for sector, categories in SECTOR_CATEGORIES.items()
}

# Native VTE news can name a ThingDef instead of a ThingCategory; map the six
# thing defs used by the current News.xml to the company product categories.
THING_DEF_CATEGORY = {
    'Chemfuel': 'ResourcesRaw',
    'WoodLog': 'ResourcesRaw',
    'Plasteel': 'ResourcesRaw',
    'Steel': 'ResourcesRaw',
    'ComponentIndustrial': 'ResourcesRaw',
    'InsectJelly': 'FoodRaw',
}


@dataclass
class DayNews:
    events: list[dict] = field(default_factory=list)
    stock_multiplier: np.ndarray | None = None
    company_tone: np.ndarray | None = None
    sector_tone: np.ndarray | None = None
    macro_tone: np.ndarray | None = None
    goods_tone: np.ndarray | None = None
    goods_multiplier: np.ndarray | None = None
    affected_stock_count: int = 0
    affected_goods_count: int = 0


def load_catalog(path=None):
    with Path(path or CATALOG_PATH).open(encoding='utf-8') as stream:
        return json.load(stream)


def daily_target(day, minimum=5, maximum=10):
    """Bit-exact port of VTETradingHub.TradingManagerDailyNewsPatch.DailyTarget."""
    h = ((int(day) * 2654435761) + 0x9E3779B9) & 0xFFFFFFFF
    h ^= h >> 15
    h = (h * 0x2C1B3C6D) & 0xFFFFFFFF
    h ^= h >> 12
    return int(minimum) + (h % int(maximum - minimum + 1))


def initial_company_attributes(rng, stocks):
    """Assign each company a StockSector and a product thing category."""
    sectors = rng.integers(0, len(SECTORS), int(stocks))
    categories = np.empty(int(stocks), dtype=int)
    for index, sector in enumerate(sectors):
        choices = SECTOR_CATEGORY_INDICES[int(sector)]
        categories[index] = choices[int(rng.integers(0, len(choices)))]
    return sectors, categories


def _impact_factor(impact):
    return 1.0 + impact if impact >= 0.0 else 1.0 / (1.0 + abs(impact))


def _affected_categories(def_record):
    result = set(def_record.get('categories') or [])
    for thing_def in def_record.get('thing_defs') or []:
        category = THING_DEF_CATEGORY.get(thing_def)
        if category:
            result.add(category)
    return result


def empty_day_news(stocks):
    ones = np.ones(int(stocks), dtype=float)
    zeros = np.zeros(int(stocks), dtype=float)
    return DayNews(events=[], stock_multiplier=ones, company_tone=zeros.copy(), sector_tone=zeros.copy(),
                   macro_tone=zeros.copy(), goods_tone=zeros.copy(), goods_multiplier=ones.copy())


def simulate_day_news(rng, day, catalog, sectors, product_categories, impact_scale=None):
    """Generate and apply one day's news on arrays of company attributes."""
    stocks = len(sectors)
    if stocks == 0:
        return empty_day_news(0)
    minimum = int(catalog.get('min_per_day', 5))
    maximum = int(catalog.get('max_per_day', 10))
    target = min(maximum, max(minimum, daily_target(day, minimum, maximum)))
    scale = float(catalog.get('impact_scale', 0.35) if impact_scale is None else impact_scale)
    defs = catalog['defs']

    # Weighted sampling without replacement, weighting by commonality (as the
    # game uses RandomElementByWeight after excluding already-used defs).
    chosen = []
    available = list(range(len(defs)))
    for _ in range(min(target, len(available))):
        weights = np.array([max(0.0, float(defs[i]['commonality'])) for i in available], dtype=float)
        total = weights.sum()
        if total <= 0:
            break
        pick = int(rng.choice(len(available), p=weights / total))
        chosen.append(defs[available.pop(pick)])
        if not available:
            break

    stock_multiplier = np.ones(stocks, dtype=float)
    goods_multiplier = np.ones(stocks, dtype=float)
    company_tone = np.zeros(stocks, dtype=float)
    sector_tone = np.zeros(stocks, dtype=float)
    macro_tone = np.zeros(stocks, dtype=float)
    goods_tone = np.zeros(stocks, dtype=float)
    events = []

    for record in chosen:
        low, high = float(record['impact_min']), float(record['impact_max'])
        if low > high:
            low, high = high, low
        raw_impact = float(rng.uniform(low, high))
        impact = raw_impact * scale
        factor = _impact_factor(impact)
        delay_low, delay_high = int(record.get('delay_min_ticks', 0)), int(record.get('delay_max_ticks', 0))
        delay = int(rng.integers(min(delay_low, delay_high), max(delay_low, delay_high) + 1))
        kind = record['kind']
        event = {
            'def': record['def'], 'kind': kind, 'raw_impact': raw_impact,
            'impact': impact, 'factor': factor, 'delay_ticks': delay,
        }
        if kind == 'company':
            company = int(rng.integers(0, stocks))
            stock_multiplier[company] *= factor
            company_tone[company] += impact
            event['company_index'] = company
        elif kind == 'sector':
            anchor = int(rng.integers(0, stocks))
            sector = int(sectors[anchor])
            mask = sectors == sector
            stock_multiplier[mask] *= factor
            sector_tone[mask] += impact
            event['sector'] = SECTORS[sector]
            event['company_index'] = anchor
        elif kind == 'macro':
            stock_multiplier[:] *= factor
            macro_tone[:] += impact
        elif kind in ('goods_global', 'goods_faction', 'goods_settlement'):
            categories = _affected_categories(record)
            category_indices = [CATEGORY_INDEX[c] for c in categories if c in CATEGORY_INDEX]
            mask = np.isin(product_categories, category_indices)
            if mask.any():
                goods_multiplier[mask] *= factor
                goods_tone[mask] += impact
                event['affected_companies'] = int(mask.sum())
            else:
                event['affected_companies'] = 0
            event['categories'] = sorted(categories)
        else:
            raise ValueError(f'Unknown news kind {kind!r} for {record["def"]}')
        events.append(event)

    return DayNews(
        events=events,
        stock_multiplier=stock_multiplier,
        company_tone=company_tone,
        sector_tone=sector_tone,
        macro_tone=macro_tone,
        goods_tone=goods_tone,
        goods_multiplier=goods_multiplier,
        affected_stock_count=int(np.sum(stock_multiplier != 1.0)),
        affected_goods_count=int(np.sum(goods_multiplier != 1.0)),
    )
