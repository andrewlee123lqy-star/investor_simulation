"""Daily VTE stock model and importer for complete or partial investor CSV sessions."""

from dataclasses import dataclass
import csv
from pathlib import Path

import numpy as np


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


@dataclass
class MarketState:
    capacity: np.ndarray
    base_unit_price: np.ndarray
    unit_cost: np.ndarray
    fixed_cost: np.ndarray
    initial_cap: np.ndarray
    share_count: np.ndarray
    price: np.ndarray
    anchor: np.ndarray
    variance: np.ndarray
    inventory: np.ndarray
    smoothed_profit: np.ndarray
    quarter_profit: np.ndarray
    previous_report_profit: np.ndarray
    reported_profit_change: np.ndarray
    quarter_id: int


@dataclass(frozen=True)
class DailyInputs:
    """Realized random draws and exogenous inputs, all scalar or per symbol.

    price_shock is the signed proportional change already applied by VTE to the
    stock before the daily model. jump is the model's separate log-price jump.
    """
    production_factor: object = 1.0
    demand_factor: object = 1.0
    demand_shock: object = 1.0
    cost_factor: object = 1.0
    normal: object = 0.0
    jump: object = 0.0
    sector_index: object = 1.0
    goodwill: object = 0.5
    price_shock: object = 0.0


@dataclass(frozen=True)
class ModelConfig:
    operating_pressure: float = 1.0
    volatility_scale: float = 1.0
    reversion: float = 0.02
    price_limit: float = 0.10

    def __post_init__(self):
        for value, lower, upper in ((self.operating_pressure, 0, 2),
                                    (self.volatility_scale, 0.25, 3),
                                    (self.reversion, 0, 0.2),
                                    (self.price_limit, 0.01, 0.5)):
            if not lower <= value <= upper:
                raise ValueError('Model setting outside VTE Hub range')


def initial_state(rng, stocks, start_day=0):
    capacity = rng.uniform(15, 60, stocks)
    inventory = capacity * rng.uniform(2, 8, stocks)
    # The game reads a goods basket from its Def database; use the vanilla
    # fallback basket price unless a caller supplies their own initial state.
    base_unit_price = np.full(stocks, 50.0)
    unit_cost = base_unit_price * rng.uniform(0.58, 0.72, stocks)
    price = rng.integers(5, 1001, stocks).astype(float)
    gross = capacity * np.maximum(0.01, base_unit_price - unit_cost)
    fixed_cost = gross * rng.uniform(0.30, 0.55, stocks)
    smoothed_profit = np.maximum(1.0, gross - fixed_cost)
    share_count = np.clip(smoothed_profit * 30 / price, 10, 100000)
    return MarketState(capacity, base_unit_price, unit_cost, fixed_cost,
                       price * share_count, share_count, price, price.copy(),
                       np.full(stocks, 0.0004), inventory, smoothed_profit,
                       np.zeros(stocks), np.full(stocks, np.nan),
                       np.full(stocks, np.nan), start_day // 15)


def sample_inputs(rng, stocks, pressure=1.0, **external):
    roll = rng.random(stocks)
    slump = roll < 0.12 * pressure
    boom = roll < 0.17 * pressure
    demand_shock = np.where(slump, rng.uniform(0.2, 0.6, stocks),
                            np.where(boom, rng.uniform(1.3, 1.8, stocks), rng.uniform(0.85, 1.15, stocks)))
    cost_factor = np.where(rng.random(stocks) < 0.04 * pressure, rng.uniform(1.15, 1.5, stocks), 1.0)
    jump = np.where(rng.random(stocks) < 0.01,
                    rng.uniform(0.05, 0.10, stocks) * rng.choice((-1, 1), stocks), 0.0)
    return DailyInputs(rng.uniform(0.85, 1.15, stocks), rng.uniform(0.8, 1.2, stocks),
                       demand_shock, cost_factor, rng.normal(size=stocks), jump, **external)


def advance_day(s, day, draws, config=ModelConfig()):
    """Apply StockDynamics.Step with supplied draws. The previous price is prevClose."""
    quarter = day // 15
    if quarter != s.quarter_id:
        report = s.quarter_profit.copy()
        previous = s.previous_report_profit
        valid = np.isfinite(previous) & (np.abs(previous) >= 1e-8)
        s.reported_profit_change = np.divide(report - previous, np.abs(previous),
                                             out=np.full_like(report, np.nan), where=valid)
        s.previous_report_profit = report
        surprise = report / np.maximum(1.0, s.initial_cap / 2) - 1
        s.anchor = np.clip(s.anchor * np.clip(1 + 0.25 * surprise, 0.85, 1.15), 1, 100000)
        s.quarter_profit = np.zeros_like(report)
        s.quarter_id = quarter

    production = s.capacity * draws.production_factor
    demand = s.capacity * draws.demand_factor * (0.8 + 0.4 * np.clip(draws.goodwill, 0, 1)) * draws.demand_shock
    available = s.inventory + production
    sales = np.minimum(available, demand)
    remaining = available - sales
    spoilage = np.maximum(0.0, remaining - s.capacity * 8) * 0.1
    s.inventory = remaining - spoilage
    revenue = sales * np.maximum(0.01, s.base_unit_price * np.clip(draws.sector_index, 0.5, 2))
    cost = (production + spoilage) * s.unit_cost * draws.cost_factor + s.fixed_cost * config.operating_pressure
    profit = revenue - cost
    s.quarter_profit += profit
    s.smoothed_profit += (profit - s.smoothed_profit) * 0.1

    profit_factor = np.clip(s.smoothed_profit / np.maximum(1.0, s.initial_cap / 30), 0.5, 1.5)
    inventory_factor = np.clip(1.05 - 0.1 * s.inventory / np.maximum(1.0, s.capacity * 5), 0.85, 1.1)
    target = np.clip(s.initial_cap * (0.7 + 0.3 * profit_factor) * inventory_factor / np.maximum(1.0, s.share_count), 1, 100000)
    s.anchor += (target - s.anchor) * 0.05

    previous = s.price
    price = np.maximum(1.0, previous * (1 + np.asarray(draws.price_shock)))
    sigma = np.sqrt(np.maximum(1e-6, s.variance)) * config.volatility_scale
    change = np.clip(config.reversion * np.log(s.anchor / price) + sigma * draws.normal + draws.jump, -0.5, 0.5)
    s.price = np.clip(np.clip(price * np.exp(change), np.maximum(1.0, previous * (1 - config.price_limit)),
                              previous * (1 + config.price_limit)), 1, 1e7)
    returns = np.log(s.price / np.maximum(0.01, previous))
    omega = 0.018 ** 2 * (1 - 0.08 - 0.90)
    s.variance = np.clip(omega + 0.08 * returns ** 2 + 0.90 * s.variance, 1e-6, 0.09)
    return s


def generate_market(seed, days=120, stocks=32, config=ModelConfig(), external=None, start_day=0):
    """Generate daily marks. external(day) supplies sector_index, goodwill or price_shock."""
    if days < 1 or stocks < 1:
        raise ValueError('days and stocks must be positive')
    rng = np.random.default_rng(seed)
    s = initial_state(rng, stocks, start_day)
    calendar = np.arange(start_day, start_day + days)
    arrays = [np.empty((days, stocks)) for _ in range(7)]
    for i, day in enumerate(calendar):
        if i:
            inputs = sample_inputs(rng, stocks, config.operating_pressure, **(external(int(day)) if external else {}))
            advance_day(s, day, inputs, config)
        for array, field in zip(arrays, (s.price, s.anchor, np.sqrt(s.variance), s.inventory,
                                         s.quarter_profit, s.capacity * 5, s.reported_profit_change)):
            array[i] = field
    return MarketData(calendar, tuple(f'Company_{i}' for i in range(stocks)), *arrays)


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
    days = sorted({int(row['day']) for row in rows})
    symbols = tuple(sorted({row['stock_id'] for row in rows}))
    day_index = {day: i for i, day in enumerate(days)}
    stock_index = {symbol: i for i, symbol in enumerate(symbols)}
    arrays = [np.full((len(days), len(symbols)), np.nan) for _ in range(7)]
    keys = ('price', 'valuation', 'volatility', 'inventory', 'quarter_profit', 'inventory_baseline', 'reported_profit_change')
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
            if np.isfinite(array[i, j]) and array[i, j] != value:
                raise ValueError(f'{path.name}: conflicting quotes for {key[:2]}')
            array[i, j] = value
    return MarketData(np.asarray(days), symbols, *arrays), rows
