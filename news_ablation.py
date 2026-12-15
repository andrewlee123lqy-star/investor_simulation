"""News-feature ablation on the same blind-test, news-enabled market paths.

Compares:
  * value_news_aware : current v3 model (16 features, trained with news)
  * value_news_blind : pre-news Stage-3 value model (11 features, trained
                       before the news system existed), evaluated on the same
                       news-enabled blind seeds.

Both are evaluated on seeds 3000..3299 with identical markets, initial cash,
risk limits and zero fees.  The legacy model is preserved under
artifacts/legacy_stage3_pre_news/.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from backtest_evaluator import aggregate, run_episode
from market_sim import generate_market
from model_runtime import ExportedModel, NeuralPortfolioPolicy, load_feature_config
from trading_env import TradeConfig, TradingEnv
from train_pipeline import load_personas

HERE = Path(__file__).resolve().parent


def load_new_value_rows(path, seeds):
    rows = []
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['strategy'] != 'value' or int(row['seed']) not in seeds:
                continue
            rows.append({
                'strategy': 'value_news_aware', 'seed': int(row['seed']), 'scenario': row['scenario'],
                'return': float(row['return']), 'final_nav': float(row['final_nav']),
                'max_drawdown': float(row['max_drawdown']), 'sharpe': float(row['sharpe']) if row['sharpe'] else None,
                'calmar': float(row['calmar']) if row['calmar'] else None, 'trades': int(row['trades']),
                'active_day_ratio': float(row['active_day_ratio']), 'turnover': float(row['turnover']),
                'friction_cost_pct': float(row['friction_cost_pct']), 'ruined': row['ruined'] == 'True',
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--personas', type=Path, default=HERE / 'personas.json')
    parser.add_argument('--legacy', type=Path, default=HERE / 'artifacts' / 'legacy_stage3_pre_news' / 'value_model_export.json')
    parser.add_argument('--reports', type=Path, default=HERE / 'reports' / 'stage3')
    parser.add_argument('--test-start', type=int, default=3000)
    parser.add_argument('--test-count', type=int, default=300)
    parser.add_argument('--rule-threshold', type=float, default=0.15)
    args = parser.parse_args()
    seeds = list(range(args.test_start, args.test_start + args.test_count))
    config = load_personas(args.personas)
    feature_v3 = HERE / config['feature_config']
    feature_v2 = HERE / 'feature_config_v2.json'
    legacy_model = ExportedModel.load(args.legacy)
    legacy_model.verify_feature_config(load_feature_config(feature_v2))
    trade_config = TradeConfig()
    blind_rows = []
    for index, seed in enumerate(seeds):
        market = generate_market(seed)
        row, _, _ = run_episode(market, 'value_news_blind', seed, trade_config,
                                feature_config=feature_v2, model=legacy_model)
        row['strategy'] = 'value_news_blind'
        blind_rows.append(row)
        if (index + 1) % 50 == 0:
            print(f'  evaluated {index + 1}/{len(seeds)} seeds', flush=True)
    aware_rows = load_new_value_rows(args.reports / 'per_seed_metrics.csv', set(seeds))
    if len(aware_rows) != len(seeds):
        raise ValueError('Run backtest_evaluator.py first so per_seed_metrics.csv contains the new value model')
    all_rows = aware_rows + blind_rows
    summary = aggregate(all_rows)
    order = ('value_news_aware', 'value_news_blind')
    fields = ['strategy', 'runs', 'mean_return', 'median_return', 'p10_return', 'p90_return',
              'mean_max_drawdown', 'p90_max_drawdown', 'mean_sharpe', 'mean_calmar',
              'mean_trades', 'mean_active_day_ratio', 'mean_turnover', 'mean_friction_cost_pct',
              'ruin_rate', 'mean_final_nav', 'mean_return_minus_rule', 'win_rate_vs_rule']
    out = args.reports / 'news_ablation.csv'
    with out.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for strategy in order:
            writer.writerow({'strategy': strategy, **summary[strategy]})
    diffs = np.array([a['return'] - b['return'] for a, b in zip(aware_rows, blind_rows)])
    metadata = {
        'test_seeds': [seeds[0], seeds[-1]],
        'runs': len(seeds),
        'news_aware_summary': {key: summary['value_news_aware'][key] for key in
                               ('mean_return', 'median_return', 'mean_max_drawdown', 'p90_max_drawdown',
                                'mean_sharpe', 'mean_calmar', 'mean_trades')},
        'news_blind_summary': {key: summary['value_news_blind'][key] for key in
                               ('mean_return', 'median_return', 'mean_max_drawdown', 'p90_max_drawdown',
                                'mean_sharpe', 'mean_calmar', 'mean_trades')},
        'paired_mean_return_diff': float(diffs.mean()),
        'paired_win_rate': float(np.mean(diffs > 0)),
        'legacy_model': str(args.legacy.relative_to(HERE)),
        'legacy_feature_config': 'feature_config_v2.json',
        'note': 'Same news-enabled blind markets; legacy model sees only 11 pre-news features, new model sees 16 including news.',
    }
    (args.reports / 'news_ablation.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
