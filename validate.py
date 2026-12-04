"""Run offline formula parity, feature stress tests and an environment benchmark."""

import argparse
import csv
from dataclasses import fields, replace
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from baseline_eval import audit_history
from market_sim import DailyInputs, advance_day, generate_market, initial_state, load_history
from trading_env import Account, BUY, SELL, TradeConfig, TradingEnv, execute

HERE = Path(__file__).resolve().parent


def compare_formulas(csv_file):
    samples = {}
    rng = np.random.default_rng(0)
    with csv_file.open(newline='') as file:
        for row in csv.DictReader(file):
            seed, day = int(row['seed']), int(row['day'])
            if seed not in samples:
                state = initial_state(rng, 1)
                for field, value in dict(capacity=30, base_unit_price=50, unit_cost=30, fixed_cost=200,
                                         initial_cap=12000, share_count=120, price=100, anchor=100,
                                         variance=0.0004, inventory=150, smoothed_profit=400).items():
                    setattr(state, field, np.array([value], dtype=float))
                samples[seed] = state, [], []
            state, python_prices, csharp_prices = samples[seed]
            draws = DailyInputs(**{f.name: float(row[f.name]) for f in fields(DailyInputs) if f.name in row})
            advance_day(state, day, draws)
            for key in ('price', 'anchor', 'variance', 'inventory', 'smoothed_profit', 'quarter_profit'):
                actual, expected = float(getattr(state, key)[0]), float(row[key])
                np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-8 if key == 'variance' else 0.01,
                                           err_msg=f'{key}, seed {seed}, day {day}')
            python_prices.append(state.price[0])
            csharp_prices.append(float(row['price']))
    py = np.array([v[1] for v in samples.values()])
    cs = np.array([v[2] for v in samples.values()])
    assert py.shape == (12, 120)
    py_vol, cs_vol = (float(np.std(np.diff(np.log(prices), axis=1))) for prices in (py, cs))
    print(f'C# parity: {py.size} company-days, max price diff {np.abs(py - cs).max():.6g} silver, '
          f'daily log vol Python {py_vol:.6%}, C# {cs_vol:.6%}')


def run_csharp(rimworld, compiler, harmony, vte, hub_dll):
    managed = rimworld / 'RimWorldWin64_Data' / 'Managed'
    workshop = rimworld.parent.parent / 'workshop/content/294100'
    harmony = (harmony or workshop / '1662119905/1.6/Assemblies/0Harmony.dll').resolve()
    vte = (vte or workshop / '2785616901/1.6/Assemblies/VanillaTradingExpanded.dll').resolve()
    dll = (hub_dll or rimworld / 'Mods/VTETradingHub/Assemblies/VTETradingHub.dll').resolve()
    with tempfile.TemporaryDirectory(prefix='vte-eval-') as folder:
        path = Path(folder)
        refs = (managed / 'Assembly-CSharp.dll', vte, harmony, dll)
        for file in (*refs, compiler):
            if not file.is_file():
                raise FileNotFoundError(file)
        shutil.copy2(dll, path)
        shutil.copy2(harmony, path)
        exe = path / 'FormulaCheck.exe'
        subprocess.run([str(compiler), '-nologo', '-out:' + str(exe),
                        *['-reference:' + str(p) for p in refs], str(HERE / 'FormulaCheck.cs')], check=True)
        subprocess.run([str(exe), str(managed), str(vte.parent)], cwd=path, check=True)
        compare_formulas(path / 'csharp-formulas.csv')
        ledger = next((path / 'VTETradingHub/InvestorLogs').glob('*.csv'))
        market, rows = load_history(ledger)
        assert {'Buy', 'Sell', 'Hold'} <= {row['action'] for row in rows}
        assert any(int(row['filled_shares']) < int(row['requested_shares']) for row in rows)
        print('C# ledger parity', audit_history(market, rows))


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
        env = TradingEnv(action_mode=mode, days=days, stocks=stocks)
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
    print(f'Stress: {seeds} episodes, {count} steps in {perf_counter() - started:.2f}s (generation and checks included)')


def benchmark(days, stocks):
    market = generate_market(7, days, stocks)
    rng = np.random.default_rng(8)
    actions = rng.integers(0, 3, (days, stocks))
    env = TradingEnv(market)
    env.reset()
    started = perf_counter()
    count = 0
    for _ in range(50):
        env.reset()
        while not env.done:
            env.step(actions[env.row])
            count += 1
    print(f'Benchmark: {count / (perf_counter() - started):.0f} env steps/s, {stocks} stocks, precomputed market, random actions')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=1000)
    parser.add_argument('--days', type=int, default=120)
    parser.add_argument('--stocks', type=int, default=32)
    parser.add_argument('--history', type=Path, action='append', default=[])
    parser.add_argument('--csharp', action='store_true')
    parser.add_argument('--rimworld', type=Path, help='RimWorld installation directory, required with --csharp')
    parser.add_argument('--hub-dll', type=Path, help='VTETradingHub DLL override for C# parity tests')
    parser.add_argument('--csc', type=Path, default=Path('C:/Windows/Microsoft.NET/Framework64/v4.0.30319/csc.exe'))
    parser.add_argument('--harmony', type=Path)
    parser.add_argument('--vte', type=Path)
    args = parser.parse_args()
    if args.seeds < 1 or args.days < 1 or args.stocks < 1:
        parser.error('seeds, days and stocks must be positive')
    if args.csharp and args.rimworld is None:
        parser.error('--csharp requires --rimworld')
    check_boundaries()
    for file in args.history:
        market, rows = load_history(file)
        print(file.name, audit_history(market, rows))
    if args.csharp:
        run_csharp(args.rimworld.resolve(), args.csc.resolve(), args.harmony, args.vte, args.hub_dll)
    stress(args.seeds, args.days, args.stocks)
    benchmark(args.days, args.stocks)


if __name__ == '__main__':
    main()
