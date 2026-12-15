"""Gym-style daily portfolio environment with VTE execution constraints."""

from dataclasses import dataclass
from pathlib import Path
import json
import math
from operator import index

import numpy as np

from market_sim import ModelConfig, generate_market

HOLD, BUY, SELL = 0, 1, 2
MAX_SHARES = 2**31 - 1


@dataclass(frozen=True)
class TradeConfig:
    initial_cash: float = 20000.0
    max_weight: float = 0.40
    min_cash: float = 0.10
    fee_rate: float = 0.0
    slippage: float = 0.0
    buy_fraction: float = 0.25
    sell_fraction: float = 0.50
    deadzone: float = 0.05
    cost_penalty: float = 0.0
    turnover_penalty: float = 0.0
    ruin_fraction: float = 0.30
    ruin_penalty: float = 1.0

    def __post_init__(self):
        bounded = (self.max_weight, self.min_cash, self.buy_fraction, self.sell_fraction,
                   self.deadzone, self.ruin_fraction)
        nonnegative = (self.cost_penalty, self.turnover_penalty, self.ruin_penalty)
        if (not math.isfinite(self.initial_cash) or self.initial_cash <= 0
                or not all(0 <= x <= 1 for x in bounded)
                or not all(0 <= x < 1 for x in (self.fee_rate, self.slippage))
                or not all(math.isfinite(x) and x >= 0 for x in nonnegative)):
            raise ValueError('Invalid trading configuration')


@dataclass
class Position:
    shares: int
    average_cost: float


@dataclass(frozen=True)
class Fill:
    stock: int
    side: int
    shares: int
    marked_value: float
    cost: float


class Account:
    def __init__(self, cash):
        self.cash = float(cash)
        self.positions = {}
        self.marks = None

    def reprice(self, price):
        # A missing quote leaves its most recent mark in place for NAV only.
        self.marks = price.copy() if self.marks is None else np.where(np.isfinite(price), price, self.marks)

    def equity(self):
        nav = self.cash
        for stock, position in self.positions.items():
            nav += float(self.marks[stock]) * position.shares
        return nav

    def count(self, stock):
        position = self.positions.get(stock)
        return position.shares if position is not None else 0

    def position_values(self):
        values = np.zeros(len(self.marks))
        for stock, position in self.positions.items():
            values[stock] = self.marks[stock] * position.shares
        return values


def buy_capacity(cash, equity, price, held, config, unit_cost=None):
    if not (0 < price < math.inf and 0 < equity < math.inf):
        return 0
    unit_cost = price if unit_cost is None else unit_cost
    reserve = equity * config.min_cash
    limit = equity * config.max_weight
    if unit_cost == price:
        # Same operation order and boundary check as C# TradeExecutor.
        budget = min(cash - reserve, limit - held * price)
        if budget < price:
            return 0
        shares = min(MAX_SHARES - held, math.floor(budget / price))
        if shares > 0 and (cash - shares * price < reserve or (held + shares) * price > limit):
            shares -= 1
        return shares
    friction = unit_cost - price
    budget = min((cash - reserve) / (unit_cost - friction * config.min_cash),
                 (limit - held * price) / (price + friction * config.max_weight), cash / unit_cost)
    shares = max(0, min(MAX_SHARES - held, math.floor(budget)))
    if shares:
        after = equity - shares * friction
        if cash - shares * unit_cost < after * config.min_cash or (held + shares) * price > after * config.max_weight:
            shares -= 1
    return shares


def execute(account, stock, price, side, requested, config):
    if requested <= 0 or not 0 < price < math.inf:
        return None
    position = account.positions.get(stock)
    held = position.shares if position is not None else 0
    if side == BUY:
        unit = price * (1 + config.slippage) * (1 + config.fee_rate)
        quantity = min(requested, buy_capacity(account.cash, account.equity(), price, held, config, unit))
        if quantity <= 0:
            return None
        amount = quantity * unit
        account.cash -= amount
        avg = 0.0 if position is None else position.average_cost
        account.positions[stock] = Position(held + quantity, (avg * held + amount) / (held + quantity))
        cost = amount - price * quantity
    elif side == SELL:
        if requested > held:
            return None
        quantity = requested
        amount = quantity * price * (1 - config.slippage) * (1 - config.fee_rate)
        account.cash += amount
        if held == quantity:
            del account.positions[stock]
        else:
            position.shares -= quantity
        cost = price * quantity - amount
    else:
        return None
    return Fill(stock, side, quantity, price * quantity, cost)


class FeaturePipeline:
    def __init__(self, market, config_path=None):
        with Path(config_path or Path(__file__).with_name('feature_config.json')).open(encoding='utf-8') as f:
            config = json.load(f)
        if config['schema_version'] not in (1, 2, 3) or config['layout'] != 'values_then_validity_mask_per_symbol' or config['dtype'] != 'float32':
            raise ValueError('Unsupported feature schema')
        definitions = config['features']
        self.names = [item['name'] for item in definitions]
        if len(self.names) != len(set(self.names)):
            raise ValueError('Duplicate feature name')
        self.width = len(definitions)
        self.missing = config['missing_value']
        epsilon = config['denominator_epsilon']
        self.lower, self.upper = np.array([item['clip'] for item in definitions], dtype=np.float32).T
        if not math.isfinite(self.missing) or not 0 < epsilon < math.inf or not np.isfinite(self.lower).all() \
                or not np.isfinite(self.upper).all() or np.any(self.lower > self.upper):
            raise ValueError('Invalid feature bounds or missing-value settings')
        self.rules = {}
        self.base = np.full((*market.price.shape, self.width * 2), self.missing, dtype=np.float32)
        self.base[..., self.width:] = 0
        days = {int(day): i for i, day in enumerate(market.days)}
        for i, feature in enumerate(definitions):
            formula = feature['formula']
            lower, upper = feature['clip']
            if formula in ('cash_over_portfolio_nav', 'position_value_over_portfolio_nav'):
                self.rules[formula] = (i, lower, upper)
                continue
            if formula == 'price_over_valuation_minus_one':
                numerator, denominator = market.price, market.valuation
                values = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator >= epsilon) - 1
            elif formula == 'close_return':
                window = feature['days']
                if not isinstance(window, int) or window <= 0:
                    raise ValueError('Return window must be positive')
                values = np.full_like(market.price, np.nan)
                for row, day in enumerate(market.days):
                    previous = days.get(int(day) - window)
                    if previous is not None:
                        ref = market.price[previous]
                        np.divide(market.price[row], ref, out=values[row], where=ref >= epsilon)
                values -= 1
            elif formula == 'garch_sigma':
                if not 0 < feature['scale'] < math.inf:
                    raise ValueError('Volatility scale must be positive and finite')
                values = market.volatility / feature['scale']
            elif formula in ('inventory_days', 'capacity_utilization', 'company_news_tone',
                             'sector_news_tone', 'macro_news_tone', 'goods_news_tone',
                             'goods_price_pressure'):
                value = getattr(market, formula, None)
                scale = feature.get('scale', 1.0)
                if not 0 < scale < math.inf:
                    raise ValueError('Industrial feature scale must be positive and finite')
                values = np.full_like(market.price, np.nan) if value is None else value / scale
            elif formula == 'difference_over_abs_previous_report':
                values = market.reported_profit_change
            elif formula == 'inventory_over_five_day_capacity_minus_one':
                denominator = market.inventory_baseline
                values = np.divide(market.inventory, denominator, out=np.full_like(market.inventory, np.nan), where=denominator >= epsilon) - 1
            else:
                raise ValueError(f'Unsupported formula {formula}')
            valid = np.isfinite(values)
            self.base[..., i] = np.where(valid, np.clip(values, lower, upper), self.missing)
            self.base[..., i + self.width] = valid

    def observe(self, row, account, nav):
        features = self.base[row].copy()
        if nav > 0:
            for formula, (i, lower, upper) in self.rules.items():
                value = account.cash / nav if formula == 'cash_over_portfolio_nav' else account.position_values() / nav
                features[:, i] = np.clip(value, lower, upper)
                features[:, i + self.width] = 1
        return features


def rule_orders(account, price, valuation, symbols, threshold, config):
    """Actions use one pre-trade snapshot, ordered by C# quote ratio and ordinal ID."""
    nav = account.equity()
    valid = np.flatnonzero(np.isfinite(price) & (price > 0) & np.isfinite(valuation) & (valuation > 0))
    ordered = sorted(valid, key=lambda i: (price[i] / valuation[i], symbols[i]))
    orders = []
    for i in ordered:
        p, v, held = float(price[i]), float(valuation[i]), account.count(i)
        if p > v * (1 + threshold) and held > 0:
            orders.append((int(i), SELL, held))
        elif p < v * (1 - threshold):
            request = buy_capacity(nav, nav, p, held, config)
            if request > 0:
                orders.append((int(i), BUY, request))
    return orders


class TradingEnv:
    """reset -> (observation, info), step -> (obs, reward, terminated, truncated, info).

    Actions trade at the currently observed close. Reward marks that portfolio at
    the next close. The final observation can trade; then only costs affect NAV.
    One action per listed symbol. Omit any symbol by choosing Hold or current weight.
    """
    def __init__(self, market=None, action_mode='discrete', config=TradeConfig(),
                 feature_config=None, days=120, stocks=32, model_config=ModelConfig()):
        if action_mode not in ('discrete', 'continuous'):
            raise ValueError('action_mode must be discrete or continuous')
        self.market = market
        self.synthetic = market is None
        self.config = config
        self.action_mode = action_mode
        self.feature_config = feature_config
        self.days = days
        self.stocks = stocks
        self.model_config = model_config
        self.pipeline = None
        self.done = True

    def reset(self, seed=None):
        if self.synthetic:
            self.market = generate_market(seed, self.days, self.stocks, self.model_config)
            self.pipeline = None
        if self.pipeline is None:
            self.pipeline = FeaturePipeline(self.market, self.feature_config)
        self.row = 0
        self.account = Account(self.config.initial_cash)
        self.account.reprice(self.market.price[0])
        self.done = False
        return self.pipeline.observe(0, self.account, self.account.cash), {'day': int(self.market.days[0])}

    def step(self, action):
        self._require_active()
        values = np.asarray(action, dtype=float)
        if values.shape != (len(self.market.symbols),) or not np.isfinite(values).all():
            raise ValueError('Expected one finite action per stock')
        max_action = 2 if self.action_mode == 'discrete' else 1
        if np.any(values < 0) or np.any(values > max_action) or (self.action_mode == 'discrete' and np.any(values != np.floor(values))):
            raise ValueError('Action outside the configured space')
        prices = self.market.price[self.row]
        nav, cash = self.account.equity(), self.account.cash
        orders = []
        if self.action_mode == 'discrete':
            indices = np.flatnonzero((values != HOLD) & np.isfinite(prices) & (prices > 0))
        else:
            delta = values - self.account.position_values() / nav
            indices = np.flatnonzero((np.abs(delta) > self.config.deadzone) & np.isfinite(prices) & (prices > 0))
        for i in indices:
            price, held = float(prices[i]), self.account.count(i)
            if self.action_mode == 'discrete':
                side = int(values[i])
                shares = (math.floor(cash * self.config.buy_fraction / price) if side == BUY else
                          min(held, max(1, math.floor(held * self.config.sell_fraction))))
            else:
                target = min(MAX_SHARES, math.floor(values[i] * nav / price))
                side = BUY if target > held else SELL
                shares = abs(target - held)
            if shares:
                orders.append((int(i), side, shares))
        return self.step_orders(orders)

    def _require_active(self):
        if self.done:
            raise RuntimeError('Call reset before stepping an episode')

    def step_orders(self, orders):
        """Shared settlement path for strategies that specify integer quantities."""
        self._require_active()
        nav = self.account.equity()
        prices = self.market.price[self.row]
        day = int(self.market.days[self.row])
        orders = tuple((index(stock), index(side), index(shares)) for stock, side, shares in orders)
        if any(not 0 <= stock < len(prices) or side not in (BUY, SELL) or shares <= 0
               for stock, side, shares in orders):
            raise ValueError('Invalid order')
        fills = []
        for side in (SELL, BUY):
            for stock, action, requested in orders:
                if action == side:
                    fill = execute(self.account, stock, float(prices[stock]), side, requested, self.config)
                    if fill is not None:
                        fills.append(fill)
        close_nav = self.account.equity()
        exhausted = self.row + 1 == len(self.market.days)
        if not exhausted:
            self.row += 1
            self.account.reprice(self.market.price[self.row])
        end = self.account.equity()
        costs = sum(fill.cost for fill in fills)
        turnover = sum(fill.marked_value for fill in fills) / nav
        reward = ((end - nav) / nav - self.config.cost_penalty * costs / nav
                  - self.config.turnover_penalty * turnover)
        ruined = end <= 0 or end < self.config.initial_cash * self.config.ruin_fraction
        if ruined:
            reward -= self.config.ruin_penalty
        self.done = exhausted or ruined
        info = {'day': day, 'nav_before': nav, 'nav_after': end, 'close_nav': close_nav,
                'cost': costs, 'turnover': turnover, 'fills': fills}
        return self.pipeline.observe(self.row, self.account, end), reward, ruined, exhausted and not ruined, info
