"""Daily VTE stock model calibrated to VTETradingHub 1.11.3.

The current game model is a quarterly product plant:
  SupplyCapacity = round(clamp(1200 / ReferencePrice, 1, 200))
  opening stock  = 2 * SupplyCapacity (cost = 0.65 * ReferencePrice)
  daily supply   = min(SupplyCapacity, max(0, 5 * SupplyCapacity - stock))
  daily demand   = seeded 0.35 / 0.8 / 1.4 factor * (0.7 + 0.6 * U)
  sales          = min(stock above SupplyCapacity, target demand)
  daily profit   = sales revenue - FIFO/average inventory cost - fixed cost
  quarterly P&L  = sum(daily profit) - remaining inventory write-off
  valuation      = smoothed-profit / inventory / quarterly-surprise anchor
  price          = mean reversion to anchor + GARCH(1,1) + jumps + limit moves

The random product-price factor (VTE's modified price / ReferencePrice) is
modelled as a lognormal draw around 1.0.  The old stage-2 synthetic
production/demand model is intentionally replaced; load_history() still reads
the ledger CSV exports (schema v1 and v2) for replay/audit.
"""

from dataclasses import dataclass, replace
import csv
from pathlib import Path

import numpy as np

from news_sim import (SECTORS, empty_day_news, initial_company_attributes, load_catalog,
                      simulate_day_news)

SCENARIOS = ('normal', 'high_vol', 'supply_shock', 'capacity_bottleneck', 'trend')


@dataclass
class MarketData:
    days: np.ndarray
    symbols: tuple[str, ...]
    price: np.ndarray
    valuation: np.ndarray
    volatility: np.ndarray
    inventory: np.ndarray
    quarter_profit: np.ndarray
    inventory_baseline: np.ndarray
    reported_profit_change: np.ndarray
    inventory_days: np.ndarray | None = None
    capacity_utilization: np.ndarray | None = None
    company_news_tone: np.ndarray | None = None
    sector_news_tone: np.ndarray | None = None
    macro_news_tone: np.ndarray | None = None
    goods_news_tone: np.ndarray | None = None
    goods_price_pressure: np.ndarray | None = None
    news_events: list | None = None


@dataclass
class MarketState:
    reference_price: np.ndarray
    supply_capacity: np.ndarray
    available: np.ndarray
    inventory_cost: np.ndarray
    sales_history: np.ndarray       # (7, stocks), newest row first
    history_count: np.ndarray
    sales_today: np.ndarray
    used_today: np.ndarray
    supply_start_day: np.ndarray
    price: np.ndarray
    anchor: np.ndarray
    variance: np.ndarray
    prev_close: np.ndarray
    initial_cap: np.ndarray
    share_count: np.ndarray
    smoothed_profit: np.ndarray
    quarter_profit: np.ndarray
    previous_report_profit: np.ndarray
    reported_profit_change: np.ndarray
    quarter_id: int
    inventory_days: np.ndarray
    capacity_utilization: np.ndarray
    sector: np.ndarray
    product_category: np.ndarray
    goods_factor: np.ndarray
    company_news_tone: np.ndarray
    sector_news_tone: np.ndarray
    macro_news_tone: np.ndarray
    goods_news_tone: np.ndarray
    goods_price_pressure: np.ndarray


@dataclass(frozen=True)
class DailyInputs:
    """Exogenous draws for one simulated day.

    production_factor scales the replenishment quantity (raw-material or
    capacity shock).  sale_factor is the VTE modified product price divided by
    ReferencePrice.  demand_roll/demand_u reproduce WorldResourceLedger's two
    seeded uniforms.  new_reference_price > 0 rotates the product at a quarter
    boundary and opens a fresh 2*capacity stock.
    """
    production_factor: object = 1.0
    demand_roll: object = 0.5
    demand_u: object = 0.5
    sale_factor: object = 1.0
    demand_multiplier: object = 1.0
    cost_factor: object = 1.0
    new_reference_price: object = 0.0
    normal: object = 0.0
    jump: object = 0.0
    price_shock: object = 0.0


@dataclass(frozen=True)
class ModelConfig:
    operating_pressure: float = 1.0
    volatility_scale: float = 1.0
    reversion: float = 0.02
    price_limit: float = 0.10
    goods_news_decay: float = 0.94

    def __post_init__(self):
        for value, lower, upper in ((self.operating_pressure, 0, 2),
                                    (self.volatility_scale, 0.25, 3),
                                    (self.reversion, 0, 0.2),
                                    (self.price_limit, 0.01, 0.5),
                                    (self.goods_news_decay, 0.0, 1.0)):
            if not lower <= value <= upper:
                raise ValueError('Model setting outside VTE Hub range')


def scenario_for_seed(seed):
    return SCENARIOS[int(seed) % len(SCENARIOS)]


def initial_state(rng, stocks, start_day=0):
    # ReferencePrice is the Def MarketValue (VTE basket item); capacity follows
    # the same inverse relation as IndustrialPlant.SetSupplyParameters.
    reference_price = np.exp(rng.uniform(np.log(8.0), np.log(320.0), stocks))
    supply_capacity = np.round(np.clip(1200.0 / reference_price, 1, 200))
    available = supply_capacity * 2.0
    inventory_cost = available * reference_price * 0.65
    price = rng.integers(5, 1001, stocks).astype(float)
    expected_profit = np.maximum(1.0, supply_capacity * reference_price * 0.21)
    share_count = np.clip(expected_profit * 30.0 / price, 10, 100000)
    sector, product_category = initial_company_attributes(rng, stocks)
    return MarketState(
        reference_price=reference_price,
        supply_capacity=supply_capacity,
        available=available,
        inventory_cost=inventory_cost,
        sales_history=np.zeros((7, stocks)),
        history_count=np.zeros(stocks, dtype=int),
        sales_today=np.zeros(stocks),
        used_today=np.zeros(stocks),
        supply_start_day=np.full(stocks, int(start_day), dtype=int),
        price=price,
        anchor=price.copy(),
        variance=np.full(stocks, 0.0004),
        prev_close=price.copy(),
        initial_cap=price * share_count,
        share_count=share_count,
        smoothed_profit=expected_profit,
        quarter_profit=np.zeros(stocks),
        previous_report_profit=np.full(stocks, np.nan),
        reported_profit_change=np.full(stocks, np.nan),
        quarter_id=int(start_day) // 15,
        inventory_days=np.full(stocks, np.nan),
        capacity_utilization=np.zeros(stocks),
        sector=sector,
        product_category=product_category,
        goods_factor=np.ones(stocks),
        company_news_tone=np.zeros(stocks),
        sector_news_tone=np.zeros(stocks),
        macro_news_tone=np.zeros(stocks),
        goods_news_tone=np.zeros(stocks),
        goods_price_pressure=np.zeros(stocks),
    )


def sample_inputs(rng, stocks, pressure=1.0, day=None, scenario='normal'):
    roll = rng.random(stocks)
    demand_u = rng.random(stocks)
    normal = rng.normal(size=stocks)
    jump = np.where(rng.random(stocks) < 0.01,
                    rng.uniform(0.05, 0.10, stocks) * rng.choice((-1.0, 1.0), stocks), 0.0)
    # VTE's modified product price moves around the static ReferencePrice.
    sale_factor = rng.lognormal(mean=-0.5 * 0.06 ** 2, sigma=0.06, size=stocks)
    new_reference_price = np.zeros(stocks)
    if day is not None and int(day) > 0 and int(day) % 15 == 0:
        new_reference_price = np.exp(rng.uniform(np.log(8.0), np.log(320.0), stocks))
    return DailyInputs(1.0, roll, demand_u, sale_factor, 1.0, 1.0,
                       new_reference_price, normal, jump, 0.0)


def advance_day(s, day, draws, config=ModelConfig(), news=None):
    """Settle one day of the IndustrialPlant + StockDynamics.Step model."""
    quarter = day // 15
    if quarter != s.quarter_id:
        # Close the previous product quarter and write off remaining stock.
        write_off = s.inventory_cost.copy()
        report_profit = s.quarter_profit - write_off
        previous = s.previous_report_profit
        valid = np.isfinite(previous) & (np.abs(previous) >= 1e-8)
        s.reported_profit_change = np.divide(report_profit - previous, np.abs(previous),
                                             out=np.full_like(report_profit, np.nan), where=valid)
        s.previous_report_profit = report_profit
        surprise = report_profit / np.maximum(1.0, s.initial_cap / 2.0) - 1.0
        s.anchor = np.clip(s.anchor * np.clip(1.0 + 0.25 * surprise, 0.85, 1.15), 1, 100000)
        s.quarter_profit[:] = 0.0
        s.quarter_id = quarter

        # New quarterly product: rotate ReferencePrice, reopen stock at 2*capacity.
        new_ref = np.asarray(draws.new_reference_price, dtype=float)
        rotate = new_ref > 0
        if not rotate.any():
            # Direct API tests may not supply a new quote; keep the old price.
            new_ref = s.reference_price
            rotate = np.ones(len(new_ref), dtype=bool)
        s.reference_price = np.where(rotate, new_ref, s.reference_price)
        s.supply_capacity = np.round(np.clip(1200.0 / np.maximum(1e-6, s.reference_price), 1, 200))
        s.available = np.where(rotate, s.supply_capacity * 2.0, s.available)
        s.inventory_cost = np.where(rotate, s.available * s.reference_price * 0.65, s.inventory_cost)
        s.sales_history[:] = 0
        s.history_count[:] = 0
        s.sales_today[:] = 0.0
        s.used_today[:] = 0.0
        s.supply_start_day = np.where(rotate, int(day), s.supply_start_day)
        # A new quarterly product starts without the previous product's news premium.
        s.goods_factor = np.where(rotate, 1.0, s.goods_factor)

    if news is None:
        news = empty_day_news(len(s.price))
    # Goods-news price modifiers (VTE priceModifiers) fade slowly toward base.
    s.goods_factor = 1.0 + (s.goods_factor - 1.0) * config.goods_news_decay
    s.goods_factor *= news.goods_multiplier
    s.goods_price_pressure = s.goods_factor - 1.0
    s.company_news_tone = np.asarray(news.company_tone, dtype=float).copy()
    s.sector_news_tone = np.asarray(news.sector_tone, dtype=float).copy()
    s.macro_news_tone = np.asarray(news.macro_tone, dtype=float).copy()
    s.goods_news_tone = np.asarray(news.goods_tone, dtype=float).copy()

    # IndustrialPlant.StartDay(recordPreviousDay): append yesterday's sales.
    record_previous = s.supply_start_day < day
    added = np.where(record_previous, s.sales_today, 0.0)
    shifted = np.empty_like(s.sales_history)
    shifted[0] = added
    shifted[1:] = s.sales_history[:-1]
    s.sales_history = shifted
    s.history_count = np.minimum(7, np.where(record_previous, s.history_count + 1, s.history_count))
    s.sales_today = np.zeros_like(s.sales_today)
    s.used_today = np.zeros_like(s.used_today)

    cap = s.supply_capacity
    ref = s.reference_price
    # Replenishment: up to capacity, topping the stock towards 5 days of supply.
    replenishment = np.minimum(cap, np.maximum(0.0, cap * 5.0 - s.available))
    supply = np.floor(np.maximum(0.0, replenishment * np.asarray(draws.production_factor, dtype=float)))
    s.available += supply
    s.inventory_cost += supply * ref * 0.65 * np.asarray(draws.cost_factor, dtype=float)
    s.used_today = supply

    # WorldResourceLedger demand draw: 12% slump / 5% boom (scaled by pressure).
    roll = np.asarray(draws.demand_roll, dtype=float)
    pressure = config.operating_pressure
    demand_factor = np.where(roll < 0.12 * pressure, 0.35,
                             np.where(roll > 1.0 - 0.05 * pressure, 1.4, 0.8))
    target = np.rint(cap * demand_factor * (0.7 + 0.6 * np.asarray(draws.demand_u, dtype=float)))
    sellable = np.minimum(np.maximum(0.0, s.available - cap),
                          np.maximum(0.0, target * np.asarray(draws.demand_multiplier, dtype=float)))
    sold = np.floor(sellable)
    # Weighted-average inventory cost removal, matching IndustrialPlant.RemoveStock.
    cogs = np.divide(s.inventory_cost * sold, s.available,
                     out=np.zeros_like(sold), where=s.available > 0)
    sold = np.minimum(sold, s.available)
    s.available -= sold
    s.inventory_cost -= cogs
    s.sales_today = sold

    sale_price = ref * np.asarray(draws.sale_factor, dtype=float) * s.goods_factor
    revenue = sold * sale_price
    fixed_cost = cap * ref * 0.14 * pressure
    expense = cogs + fixed_cost
    profit = revenue - expense
    s.quarter_profit += profit

    # CSV v2 features are measured after the close.
    units = s.sales_history.sum(axis=0)
    s.inventory_days = np.divide(s.available * s.history_count, units,
                                 out=np.full_like(units, np.nan),
                                 where=(s.history_count >= 3) & (units > 0))
    s.capacity_utilization = np.where(cap > 0, np.minimum(1.0, s.used_today / cap), np.nan)

    # StockDynamics.Step: smoothed profit and valuation anchor.
    s.smoothed_profit += (profit - s.smoothed_profit) * 0.1
    profit_factor = np.clip(s.smoothed_profit / np.maximum(1.0, s.initial_cap / 30.0), 0.5, 1.5)
    inventory_factor = np.clip(1.05 - 0.1 * s.available / np.maximum(1.0, cap * 5.0), 0.85, 1.1)
    target_anchor = np.clip(s.initial_cap * (0.7 + 0.3 * profit_factor) * inventory_factor
                            / np.maximum(1.0, s.share_count), 1.0, 100000.0)
    s.anchor += (target_anchor - s.anchor) * 0.05

    # Price layer: VTE pre-shock, mean reversion, GARCH noise, jump and limit.
    previous = s.price
    # Company/sector/macro news multiply currentValue before the daily model step
    # (same as NewsWorker_CompanyAction and the game's currentValue updates).
    price = np.maximum(1.0, previous * np.asarray(news.stock_multiplier, dtype=float)
                       * (1.0 + np.asarray(draws.price_shock, dtype=float)))
    sigma = np.sqrt(np.maximum(1e-6, s.variance)) * config.volatility_scale
    change = np.clip(config.reversion * np.log(s.anchor / price)
                     + sigma * np.asarray(draws.normal, dtype=float)
                     + np.asarray(draws.jump, dtype=float), -0.5, 0.5)
    s.price = np.clip(np.clip(price * np.exp(change),
                              np.maximum(1.0, previous * (1.0 - config.price_limit)),
                              previous * (1.0 + config.price_limit)), 1.0, 1e7)
    returns = np.log(s.price / np.maximum(0.01, previous))
    omega = 0.018 ** 2 * (1.0 - 0.08 - 0.90)
    s.variance = np.clip(omega + 0.08 * returns ** 2 + 0.90 * s.variance, 1e-6, 0.09)
    s.prev_close = s.price
    return s


def generate_market(seed, days=120, stocks=32, config=ModelConfig(), external=None,
                    start_day=0, scenario=None, news_enabled=True, news_catalog=None,
                    record_news=False):
    """Generate a daily market for one seed.

    scenario=None maps seed%5 to normal/high_vol/supply_shock/
    capacity_bottleneck/trend, so every contiguous seed pool covers all stress
    regimes.  external(day) may return a dict overriding DailyInputs fields.
    """
    if days < 1 or stocks < 1:
        raise ValueError('days and stocks must be positive')
    if scenario is None:
        scenario = scenario_for_seed(seed)
    if scenario not in SCENARIOS:
        raise ValueError(f'Unknown scenario {scenario}')
    rng = np.random.default_rng(seed)
    s = initial_state(rng, stocks, start_day)
    catalog = load_catalog(news_catalog) if news_enabled and news_catalog is None else news_catalog
    if news_enabled and catalog is None:
        catalog = load_catalog()
    news_rng = np.random.default_rng((int(seed) * 1000003 + 7919) & 0xFFFFFFFF)
    effective = config
    if scenario == 'high_vol':
        effective = replace(config, volatility_scale=min(3.0, config.volatility_scale * 1.7),
                            operating_pressure=min(2.0, config.operating_pressure * 1.15))
    calendar = np.arange(start_day, start_day + days)
    arrays = [np.empty((days, stocks)) for _ in range(14)]
    news_days = [] if record_news else None
    trend_sign = 1.0 if seed % 2 == 0 else -1.0
    for i, day in enumerate(calendar):
        inputs = sample_inputs(rng, stocks, effective.operating_pressure, day=int(day), scenario=scenario)
        if scenario == 'high_vol':
            inputs = replace(inputs, normal=inputs.normal * 1.6)
        elif scenario == 'supply_shock' and 20 <= i < 35:
            inputs = replace(inputs, production_factor=0.20, cost_factor=1.25,
                             sale_factor=np.asarray(inputs.sale_factor) * 1.15)
        elif scenario == 'capacity_bottleneck' and i >= 15:
            inputs = replace(inputs, production_factor=0.55,
                             demand_roll=np.full(stocks, 0.99), demand_u=np.full(stocks, 0.85),
                             sale_factor=np.asarray(inputs.sale_factor) * 1.10)
        elif scenario == 'trend':
            # Persistent one-sided price drift for the whole episode.
            shock = trend_sign * 0.008
            inputs = replace(inputs, price_shock=np.asarray(inputs.price_shock) + shock)
        if external:
            override = external(int(day)) or {}
            if override:
                inputs = replace(inputs, **override)
        if news_enabled:
            news = simulate_day_news(news_rng, int(day), catalog, s.sector, s.product_category)
        else:
            news = empty_day_news(len(s.price))
        advance_day(s, day, inputs, effective, news=news)
        if record_news:
            news_days.append(news.events)
        values = (s.price, s.anchor, np.sqrt(s.variance), s.available, s.quarter_profit,
                  s.supply_capacity * 5.0, s.reported_profit_change,
                  s.inventory_days, s.capacity_utilization,
                  s.company_news_tone, s.sector_news_tone, s.macro_news_tone,
                  s.goods_news_tone, s.goods_price_pressure)
        for array, value in zip(arrays, values):
            array[i] = value
    return MarketData(calendar, tuple(f'Company_{i}' for i in range(stocks)), *arrays,
                      news_events=news_days)


def load_history(path):
    """Collapse replicated investor quotes and keep the original ledger rows for audit."""
    path = Path(path)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'day', 'investor_id', 'stock_id', 'price', 'valuation'}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f'{path.name}: missing investor CSV columns')
        rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f'{path.name}: empty or malformed CSV')
    versions = {row.get('schema_version', '1') for row in rows}
    if versions not in ({'1'}, {'2'}):
        raise ValueError(f'{path.name}: unsupported or mixed investor CSV schema')
    if versions == {'2'} and not {'inventory_days', 'capacity_utilization'}.issubset(rows[0]):
        raise ValueError(f'{path.name}: incomplete v2 header')
    days = sorted({int(row['day']) for row in rows})
    symbols = tuple(sorted({row['stock_id'] for row in rows}))
    day_index = {day: i for i, day in enumerate(days)}
    stock_index = {symbol: i for i, symbol in enumerate(symbols)}
    arrays = [np.full((len(days), len(symbols)), np.nan) for _ in range(9)]
    keys = ('price', 'valuation', 'volatility', 'inventory', 'quarter_profit', 'inventory_baseline',
            'reported_profit_change', 'inventory_days', 'capacity_utilization')
    seen = set()
    for row in rows:
        key = (int(row['day']), row['stock_id'], row['investor_id'])
        if key in seen:
            raise ValueError(f'{path.name}: duplicate observation {key}')
        seen.add(key)
        i, j = day_index[key[0]], stock_index[key[1]]
        for array, column in zip(arrays, keys):
            raw = row.get(column, '')
            if raw == '':
                continue
            value = float(raw)
            if not np.isfinite(value) or (column in ('price', 'valuation') and value <= 0):
                raise ValueError(f'{path.name}: invalid {column} on day {key[0]}')
            if (column == 'inventory_days' and value < 0) or (column == 'capacity_utilization' and not 0 <= value <= 1):
                raise ValueError(f'{path.name}: invalid {column} on day {key[0]}')
            if np.isfinite(array[i, j]) and array[i, j] != value:
                raise ValueError(f'{path.name}: conflicting quotes for {key[:2]}')
            array[i, j] = value
    return MarketData(np.asarray(days), symbols, *arrays), rows
