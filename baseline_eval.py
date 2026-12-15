"""Evaluate common baselines or audit an exported VTE rule-investor ledger."""

import argparse
import json
import math
from collections import defaultdict
from dataclasses import replace
from statistics import mean

import numpy as np

from market_sim import generate_market, load_history
from trading_env import (Account, BUY, HOLD, SELL, Position, TradeConfig,
                         TradingEnv, execute, rule_orders)

SIDE_NAMES = {HOLD: 'Hold', BUY: 'Buy', SELL: 'Sell'}


def metrics(nav, days, trades, initial_cash, ruined):
    # A RimWorld year is 60 game days. Sparse CSV gaps are not daily returns.
    values = np.array([initial_cash, *nav])
    peaks = np.maximum.accumulate(values)
    daily = np.asarray(nav[1:]) / np.asarray(nav[:-1]) - 1
    daily = daily[np.diff(days) == 1]
    deviation = float(np.std(daily, ddof=1)) if len(daily) >= 2 else 0.0
    return {'return': nav[-1] / initial_cash - 1, 'max_drawdown': float(np.max(1 - values / peaks)),
            'sharpe': float(np.mean(daily) / deviation * math.sqrt(60)) if deviation > 1e-12 else None,
            'trades': trades, 'ruined': ruined, 'final_nav': nav[-1]}


def evaluate(market, strategy, config=TradeConfig(), seed=0, threshold=0.15, feature_config=None):
    mode = 'continuous' if strategy == 'buy_hold' else 'discrete'
    env = TradingEnv(market, action_mode=mode, config=config, feature_config=feature_config)
    env.reset()
    rng = np.random.default_rng(seed)
    count = len(market.symbols)
    invested = False
    nav, days, trades = [], [], 0
    while not env.done:
        price = market.price[env.row]
        if strategy == 'rule':
            orders = rule_orders(env.account, price, market.valuation[env.row], market.symbols, threshold, config)
            result = env.step_orders(orders)
        elif strategy == 'buy_hold':
            valid = np.isfinite(price)
            if not invested and valid.any():
                # One equal-weight purchase of available symbols within the same risk limits.
                target = min(config.max_weight, (1 - config.min_cash) / int(valid.sum()))
                orders = []
                for i in np.flatnonzero(valid):
                    shares = math.floor(config.initial_cash * target / price[i])
                    if shares:
                        orders.append((int(i), BUY, shares))
                result = env.step_orders(orders)
                invested = True
            else:
                result = env.step_orders([])
        elif strategy == 'random':
            result = env.step(rng.integers(0, 3, count))
        else:
            raise ValueError(f'Unknown strategy {strategy}')
        _, _, ruined, _, info = result
        nav.append(info['close_nav'])
        days.append(info['day'])
        trades += len(info['fills'])
    if ruined and info['nav_after'] != nav[-1]:
        nav.append(info['nav_after'])
        days.append(int(market.days[env.row]))
    return metrics(nav, days, trades, config.initial_cash, ruined)


def audit_history(market, rows):
    """Recompute logged rule decisions in zero-cost mode using opening ledger snapshots."""
    config = TradeConfig()
    symbols = {name: i for i, name in enumerate(market.symbols)}
    day_indices = {int(day): i for i, day in enumerate(market.days)}
    by_investor = defaultdict(lambda: defaultdict(dict))
    needed = {'cash_before', 'equity_before', 'shares_before', 'threshold', 'action', 'requested_shares',
              'filled_shares', 'filled_value', 'cash', 'shares', 'average_cost', 'equity'}
    if not needed.issubset(rows[0]):
        raise ValueError('Baseline audit needs the phase-one ledger columns')
    for row in rows:
        by_investor[row['investor_id']][int(row['day'])][symbols[row['stock_id']]] = row
    summary = {}
    for investor, history in sorted(by_investor.items()):
        account = None
        trade_count = 0
        for day, entries in sorted(history.items()):
            sample = next(iter(entries.values()))
            i = day_indices[day]
            # Some older logs omit a stock on a given day. Preserve its last mark.
            prices = np.array([float(entries[j]['price']) if j in entries else np.nan for j in range(len(symbols))])
            valuation = market.valuation[i]
            if account is None:
                account = Account(float(sample['cash_before']))
                account.reprice(prices)
                for j, row in entries.items():
                    held = int(row['shares_before'])
                    if held:
                        # A resumed log has no starting cost field. Reconstruct it from
                        # post-trade average when observable. Full liquidation needs no cost.
                        avg = float(row['average_cost'])
                        filled = int(row['filled_shares'])
                        if filled and row['action'] == 'Buy':
                            avg = (avg * (held + filled) - filled * prices[j]) / held
                        account.positions[j] = Position(held, avg)
            else:
                account.reprice(prices)

            def equal(key, actual, row):
                expected = float(row[key])
                if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-8):
                    raise ValueError(f'{investor} day {day} {row["stock_id"]}: {key} {actual} != {expected}')

            opening_equity = account.equity()
            orders = rule_orders(account, prices, valuation, market.symbols, float(sample['threshold']), config)
            requests = {j: (side, shares) for j, side, shares in orders}
            for j, row in entries.items():
                equal('cash_before', account.cash, row)
                equal('equity_before', opening_equity, row)
                equal('shares_before', account.count(j), row)
                side, qty = requests.get(j, (HOLD, 0))
                if SIDE_NAMES[side] != row['action']:
                    raise ValueError(f'{investor} day {day} {row["stock_id"]}: mismatched decision')
                equal('requested_shares', qty, row)
            fills = {}
            for side in (SELL, BUY):
                for j, action, qty in orders:
                    if side != action:
                        continue
                    fill = execute(account, j, float(prices[j]), action, qty, config)
                    if fill is not None:
                        fills[j] = fill
            trade_count += len(fills)
            equity = account.equity()
            for j, row in entries.items():
                fill = fills.get(j)
                equal('filled_shares', fill.shares if fill else 0, row)
                equal('filled_value', fill.marked_value if fill else 0, row)
                equal('cash', account.cash, row)
                equal('shares', account.count(j), row)
                equal('average_cost', account.positions[j].average_cost if account.count(j) else 0.0, row)
                equal('equity', equity, row)
        summary[investor] = {'days': len(history), 'fills': trade_count, 'final_nav': account.equity()}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--csv', help='Run the same baselines on exported historical quotes')
    source.add_argument('--audit-csv', help='Verify the actual game rule ledger at zero cost')
    parser.add_argument('--feature-config', help='Use an alternate feature schema')
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--days', type=int, default=120)
    parser.add_argument('--stocks', type=int, default=32)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--fee', type=float, default=0.0)
    parser.add_argument('--slippage', type=float, default=0.0)
    args = parser.parse_args()
    if args.audit_csv:
        data, rows = load_history(args.audit_csv)
        print(json.dumps(audit_history(data, rows), indent=2, allow_nan=False))
        return
    if args.seeds < 1:
        parser.error('--seeds must be positive')
    config = replace(TradeConfig(), fee_rate=args.fee, slippage=args.slippage)
    historical = load_history(args.csv)[0] if args.csv else None
    results = defaultdict(list)
    for seed in range(args.seed, args.seed + (1 if historical is not None else args.seeds)):
        market = historical if historical is not None else generate_market(seed, args.days, args.stocks)
        for strategy in ('buy_hold', 'random', 'rule'):
            results[strategy].append(evaluate(market, strategy, config, seed, feature_config=args.feature_config))
    summary = {}
    for strategy, reports in results.items():
        aggregated = {}
        for key in ('return', 'max_drawdown', 'sharpe', 'trades', 'ruined', 'final_nav'):
            values = [r[key] for r in reports if r[key] is not None]
            aggregated[key] = mean(values) if values else None
        summary[strategy] = {'runs': len(reports), **aggregated}
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
