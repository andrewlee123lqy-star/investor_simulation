"""The three Stage-3 benchmark policies and shared execution entry points.

All policies use the exact same TradingEnv / TradeExecutor risk limits:
  * max 40% of NAV per stock
  * minimum 10% cash reserve
  * sell before buy on each daily close
"""

from __future__ import annotations

import math

import numpy as np

from trading_env import BUY, SELL, rule_orders


def rule_step(env, market, config, threshold=0.15):
    """Rule-based C# parity: valuation thresholds, ordered by price/valuation."""
    row = env.row
    orders = rule_orders(env.account, market.price[row], market.valuation[row],
                         market.symbols, float(threshold), config)
    return env.step_orders(orders)


def buy_hold_step(env, market, config, state):
    """Equal-weight first-day purchase, then hold to the end (no rebalancing)."""
    if not state.get('invested'):
        price = market.price[env.row]
        valid = np.isfinite(price) & (price > 0)
        if valid.any():
            target = min(config.max_weight, (1.0 - config.min_cash) / int(valid.sum()))
            orders = []
            for index in np.flatnonzero(valid):
                shares = math.floor(config.initial_cash * target / price[index])
                if shares > 0:
                    orders.append((int(index), BUY, shares))
            state['invested'] = True
            return env.step_orders(orders)
        state['invested'] = True
    return env.step_orders([])


def random_step(env, market, rng):
    """Uniform random Buy/Hold/Sell per stock (uses discrete env actions)."""
    return env.step(rng.integers(0, 3, len(market.symbols)))


def baseline_step(name, env, market, config, state, rng, threshold=0.15):
    if name == 'rule':
        return rule_step(env, market, config, threshold)
    if name == 'buy_hold':
        return buy_hold_step(env, market, config, state)
    if name == 'random':
        return random_step(env, market, rng)
    raise ValueError(f'Unknown baseline {name}')


BASELINE_NAMES = ('buy_hold', 'rule', 'random')
