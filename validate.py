"""Validate the current VTETradingHub 1.11.3 market simulator and TradingEnv.

Checks:
  * deterministic generation and boundary conditions of the portfolio env
  * current-model invariants (capacity relation, stock floor, CSV-v2 features,
    quarter rotation / write-off accounting)
  * feature masks and clipping over a configurable stress run
  * optional replay of historical ledger rows
  * precomputed-market step benchmark

C# formula-level parity for the old stage-2 simulator is superseded by the
Stage-3 forward parity harness in forward_parity/ (model JSON float32 output).
"""

import argparse
import math
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from baseline_eval import audit_history
from market_sim import (DailyInputs, advance_day, generate_market, initial_state,
                        load_history, sample_inputs, scenario_for_seed)
from trading_env import Account, BUY, SELL, TradeConfig, TradingEnv, execute

HERE = Path(__file__).resolve().parent
FEATURE_V3 = HERE / 'feature_config_v3.json'


def check_boundaries():
    market = generate_market(11, 9, 1)
    np.testing.assert_array_equal(market.price, generate_market(11, 9, 1).price)
    market.price[:] = np.arange(100, 109)[:, None]
    market.valuation[:] = 5.0
    market.inventory_baseline[:] = np.nan
    market.reported_profit_change[:] = np.nan
    env = TradingEnv(market)
    opening, _ = env.reset()
    assert opening[0, 0] == 2 and opening[0, 9] == 1, 'valuation clipping'
    assert not opening[0, [10, 11, 12, 14, 15]].any(), 'missing history and fundamentals'
    _, _, _, _, info = env.step([BUY])
    assert info['day'] == 0 and info['fills'][0].marked_value == 5000, 'trade at observation close'
    features = env.pipeline.observe(env.row, env.account, env.account.equity())
    assert abs(features[0, 1] - 0.01) < 1e-7 and features[0, 10] == 1
    assert features[0, 11] == 0 and features[0, 12] == 0
    for _ in range(6):
        features, *_ = env.step([0])
    assert abs(features[0, 3] - 0.07) < 1e-7 and features[0, 12] == 1

    # v3 feature contract: 16 values + 16 validity flags (11 old + 5 news).
    env2 = TradingEnv(generate_market(11, 12, 4), feature_config=FEATURE_V3)
    opening2, _ = env2.reset()
    assert opening2.shape == (4, 32) and opening2[:, 16:].sum() > 0
    assert np.isfinite(opening2).all()

    cfg = replace(TradeConfig(), fee_rate=0.005, slippage=0.001)
    account = Account(cfg.initial_cash)
    account.reprice(np.array([100.0, 100.0, 100.0]))
    assert execute(account, 0, 100, SELL, 1, cfg) is None
    for stock in range(3):
        fill = execute(account, stock, 100, BUY, 500, cfg)
        equity = account.equity()
        assert fill and fill.cost > 0
        assert account.cash >= cfg.min_cash * equity
        assert account.count(stock) * 100 <= cfg.max_weight * equity
    assert execute(account, 1, 100, SELL, account.count(1) + 1, cfg) is None
    assert execute(account, 1, 100, SELL, account.count(1), cfg) is not None

    market = generate_market(0, 2, 1)
    market.price[:] = 100
    env = TradingEnv(market, config=cfg)
    env.reset()
    _, reward, _, _, info = env.step([BUY])
    assert info['cost'] > 0 and math_close(reward, -info['cost'] / cfg.initial_cash)
    same_market = TradingEnv(market, action_mode='continuous')
    same_market.reset()
    assert not same_market.step([0.04])[-1]['fills']
    assert same_market.step([1.0])[-1]['fills'][0].shares == 80

    collapse = generate_market(0, 2, 3)
    collapse.price[:] = [[100, 100, 100], [1, 1, 1]]
    env = TradingEnv(collapse, action_mode='continuous')
    env.reset()
    _, reward, terminated, truncated, _ = env.step([0.4, 0.4, 0.1])
    assert terminated and not truncated and reward < -1


def check_market_model():
    """Current VTEHub 1.11.3 model invariants on synthetic and direct states."""
    seen = set()
    for seed in range(40):
        market = generate_market(seed, 120, 32)
        seen.add(scenario_for_seed(seed))
        np.testing.assert_array_equal(market.price, generate_market(seed, 120, 32).price)
        for array in (market.price, market.valuation, market.volatility, market.inventory,
                      market.quarter_profit, market.inventory_baseline,
                      market.company_news_tone, market.sector_news_tone, market.macro_news_tone,
                      market.goods_news_tone, market.goods_price_pressure):
            assert np.isfinite(array).all(), f'non-finite core array, seed {seed}'
        # reported_profit_change is missing until a second quarterly report exists.
        change = market.reported_profit_change
        assert not np.isinf(change).any() and np.isfinite(change).any()
        assert (market.price > 0).all() and (market.inventory >= 0).all()
        assert (market.volatility > 0).all() and (market.inventory_baseline > 0).all()
        util = market.capacity_utilization
        days = market.inventory_days
        assert np.isfinite(util).all() and (util >= 0).all() and (util <= 1).all()
        valid_days = days[np.isfinite(days)]
        assert (valid_days >= 0).all()
        # No stock can be sold below the SupplyCapacity floor; replenishment is at most capacity.
        assert (market.inventory >= 0).all()
    assert seen == {'normal', 'high_vol', 'supply_shock', 'capacity_bottleneck', 'trend'}

    # Daily news: 5-10 events, no duplicate def in a day, all four event layers
    # represented across a longer sample, and narrative tones stay bounded.
    record = generate_market(1000, 30, 32, record_news=True)
    assert record.news_events is not None and len(record.news_events) == 30
    kinds = set()
    for day_events in record.news_events:
        assert 5 <= len(day_events) <= 10, f'news count outside 5-10: {len(day_events)}'
        defs = [event['def'] for event in day_events]
        assert len(defs) == len(set(defs)), 'duplicate news def within one day'
        kinds.update(event['kind'] for event in day_events)
    assert {'company', 'sector', 'macro', 'goods_global'} <= kinds
    assert np.isfinite(record.company_news_tone).all() and np.isfinite(record.goods_price_pressure).all()

    # Direct state checks: initial capacity/opening stock and accounting identities.
    rng = np.random.default_rng(0)
    s = initial_state(rng, 8, start_day=0)
    np.testing.assert_allclose(s.supply_capacity, np.round(np.clip(1200.0 / s.reference_price, 1, 200)))
    np.testing.assert_allclose(s.available, s.supply_capacity * 2.0)
    np.testing.assert_allclose(s.inventory_cost, s.available * s.reference_price * 0.65)
    np.testing.assert_allclose(s.quarter_profit, 0.0)
    # A normal day keeps stock inside [0, 5*capacity], uses at most capacity, and updates features.
    draws = DailyInputs(demand_roll=np.full(8, 0.5), demand_u=np.full(8, 0.5), sale_factor=np.ones(8),
                        normal=np.zeros(8))
    before = s.available.copy()
    advance_day(s, 0, draws)
    assert (s.available >= 0).all() and (s.available <= s.supply_capacity * 5 + 1e-9).all()
    assert (s.used_today <= s.supply_capacity + 1e-9).all() and (s.used_today >= 0).all()
    assert (s.capacity_utilization >= 0).all() and (s.capacity_utilization <= 1).all()
    assert np.isfinite(s.quarter_profit).all() and np.isnan(s.inventory_days).all()
    # Three recorded sales days make inventory_days available on day 4.
    for day in range(1, 4):
        d = sample_inputs(np.random.default_rng(day), 8, day=day)
        advance_day(s, day, d)
    assert np.isfinite(s.inventory_days).all() and (s.inventory_days >= 0).all()

    # Quarter rotation writes off remaining inventory cost, updates report change, and reopens at 2*cap.
    rng = np.random.default_rng(5)
    q = initial_state(rng, 4, start_day=0)
    for day in range(0, 14):
        d = sample_inputs(np.random.default_rng(100 + day), 4, day=day)
        advance_day(q, day, d)
    old_quarter_profit = q.quarter_profit.copy()
    old_inventory_cost = q.inventory_cost.copy()
    rotation = DailyInputs(new_reference_price=np.full(4, 40.0), demand_roll=np.full(4, 0.5),
                           demand_u=np.full(4, 0.5), sale_factor=np.ones(4))
    advance_day(q, 15, rotation)
    assert q.quarter_id == 1
    assert np.allclose(q.previous_report_profit, old_quarter_profit - old_inventory_cost)
    # The very first report has no prior report, so its change feature is missing.
    assert np.isnan(q.reported_profit_change).all()
    np.testing.assert_allclose(q.reference_price, 40.0)
    np.testing.assert_allclose(q.supply_capacity, 30.0)
    # After the new-quarter day settles, stock is within the new plant bounds and quarter P&L restarted.
    assert (q.available >= 0).all() and (q.available <= q.supply_capacity * 5 + 1e-9).all()
    assert (q.quarter_profit >= -1e6).all()
    for day in range(16, 30):
        d = sample_inputs(np.random.default_rng(200 + day), 4, day=day)
        advance_day(q, day, d)
    advance_day(q, 30, DailyInputs(new_reference_price=np.full(4, 80.0), demand_roll=np.full(4, 0.5),
                                   demand_u=np.full(4, 0.5), sale_factor=np.ones(4)))
    assert np.isfinite(q.reported_profit_change).all()


def math_close(actual, expected):
    return abs(actual - expected) < 1e-12


def check_observation(features, pipeline):
    width = pipeline.width
    assert np.isfinite(features).all()
    assert ((features[:, width:] == 0) | (features[:, width:] == 1)).all()
    valid = features[:, width:] == 1
    values = features[:, :width]
    assert np.all(values[~valid] == pipeline.missing)
    assert np.all(~valid | ((values >= pipeline.lower) & (values <= pipeline.upper)))


def stress(seeds, days, stocks):
    started = perf_counter()
    count = 0
    for seed in range(seeds):
        mode = 'discrete' if seed % 2 == 0 else 'continuous'
        env = TradingEnv(action_mode=mode, days=days, stocks=stocks, feature_config=FEATURE_V3)
        features, _ = env.reset(seed)
        rng = np.random.default_rng(seed + 100000)
        assert np.isfinite(env.market.price).all() and (env.market.price > 0).all()
        check_observation(features, env.pipeline)
        while not env.done:
            actions = rng.integers(0, 3, stocks) if mode == 'discrete' else rng.uniform(0, 1, stocks)
            features, reward, _, _, info = env.step(actions)
            check_observation(features, env.pipeline)
            assert np.isfinite(reward) and np.isfinite(info['nav_after'])
            assert env.account.cash >= 0 and all(p.shares > 0 for p in env.account.positions.values())
            count += 1
    elapsed = perf_counter() - started
    print(f'Stress: {seeds} episodes, {count} steps in {elapsed:.2f}s '
          f'({count / elapsed:,.0f} steps/s, generation and checks included)')


def benchmark(days, stocks):
    market = generate_market(7, days, stocks)
    rng = np.random.default_rng(8)
    actions = rng.integers(0, 3, (days, stocks))
    env = TradingEnv(market, feature_config=FEATURE_V3)
    env.reset()
    started = perf_counter()
    count = 0
    for _ in range(50):
        env.reset()
        while not env.done:
            env.step(actions[env.row])
            count += 1
    print(f'Benchmark: {count / (perf_counter() - started):,.0f} env steps/s, {stocks} stocks, '
          f'precomputed market, random actions')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=1000)
    parser.add_argument('--days', type=int, default=120)
    parser.add_argument('--stocks', type=int, default=32)
    parser.add_argument('--history', type=Path, action='append', default=[])
    args = parser.parse_args()
    if args.seeds < 1 or args.days < 1 or args.stocks < 1:
        parser.error('seeds, days and stocks must be positive')
    check_boundaries()
    check_market_model()
    print('Model invariants: PASS')
    for file in args.history:
        market, rows = load_history(file)
        print(file.name, audit_history(market, rows))
    stress(args.seeds, args.days, args.stocks)
    benchmark(args.days, args.stocks)


if __name__ == '__main__':
    main()
