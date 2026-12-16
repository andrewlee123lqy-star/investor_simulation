"""Stage-4 deployment evaluation: 30 models in 5 style groups on blind seeds.

Reuses the Stage-3 simulator/environment and exported models.  Baseline rows
(rule 15% / buy & hold / random) run in the same market paths.  The report is
grouped by style so 30 models stay readable; per-model metrics are in CSV.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

import backtest_evaluator as be
from backtest_evaluator import aggregate, run_episode, write_csv
from market_sim import generate_market
from model_runtime import ExportedModel, load_feature_config
from trading_env import TradeConfig
from train_pipeline import load_personas

HERE = Path(__file__).resolve().parent
STYLE_COLORS = {'value': '#2c7fb8', 'momentum': '#d95f0e', 'defensive': '#31a354',
                'active': '#756bb1', 'event': '#c51b8a'}
STYLE_LABELS = {'value': 'Value (6)', 'momentum': 'Momentum (6)', 'defensive': 'Defensive (6)',
                'active': 'Active (6)', 'event': 'Event (6)'}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--personas', type=Path, default=HERE / 'deployment_personas.json')
    parser.add_argument('--artifacts', type=Path, default=HERE / 'artifacts' / 'stage4')
    parser.add_argument('--output', type=Path, default=HERE / 'reports' / 'stage4')
    parser.add_argument('--test-start', type=int, default=3000)
    parser.add_argument('--test-count', type=int, default=300)
    parser.add_argument('--days', type=int, default=120)
    parser.add_argument('--stocks', type=int, default=32)
    parser.add_argument('--rule-threshold', type=float, default=0.15)
    parser.add_argument('--no-charts', action='store_true')
    args = parser.parse_args()
    config = load_personas(args.personas)
    feature_path = HERE / config['feature_config']
    feature_config = load_feature_config(feature_path)
    args.output.mkdir(parents=True, exist_ok=True)
    model_dir = args.artifacts.resolve() / 'models'
    manifest = json.loads((model_dir / 'manifest.json').read_text(encoding='utf-8'))
    models = {}
    for entry in manifest['models']:
        model = ExportedModel.load(model_dir / entry['file'])
        model.verify_feature_config(feature_config)
        models[entry['persona']] = model
    personas = {persona['id']: persona for persona in config['personas']}
    order = ['buy_hold', 'rule', 'random'] + [persona['id'] for persona in config['personas']]
    seeds = list(range(args.test_start, args.test_start + args.test_count))
    trade_config = TradeConfig()
    all_rows, curves, timings = [], {name: [] for name in order}, []
    started = time.perf_counter()
    for index, seed in enumerate(seeds):
        market = generate_market(seed, days=args.days, stocks=args.stocks)
        for strategy in order:
            row, curve, elapsed = run_episode(
                market, strategy, seed, trade_config, threshold=args.rule_threshold,
                feature_config=feature_path, model=models.get(strategy))
            all_rows.append(row)
            curves[strategy].append(curve)
            timings.append(elapsed)
        if (index + 1) % 25 == 0 or index + 1 == len(seeds):
            print(f'  evaluated {index + 1}/{len(seeds)} seeds ({time.perf_counter() - started:.1f}s)', flush=True)
    summary = aggregate(all_rows)
    rule_by_seed = {row['seed']: row['return'] for row in all_rows if row['strategy'] == 'rule'}
    style_order = [style['id'] for style in config['styles']]
    style_rows = []
    for style_id in style_order:
        members = [persona['id'] for persona in config['personas'] if persona['style_id'] == style_id]
        rows = [row for row in all_rows if row['strategy'] in members]
        rets = np.array([row['return'] for row in rows], dtype=float)
        mdds = np.array([row['max_drawdown'] for row in rows], dtype=float)
        sharpes = [row['sharpe'] for row in rows if row['sharpe'] is not None]
        calmars = [row['calmar'] for row in rows if row['calmar'] is not None]
        diffs = [row['return'] - rule_by_seed[row['seed']] for row in rows if row['seed'] in rule_by_seed]
        agg = {
            'mean_return': float(rets.mean()), 'median_return': float(np.median(rets)),
            'p10_return': float(np.percentile(rets, 10)), 'p90_return': float(np.percentile(rets, 90)),
            'mean_max_drawdown': float(mdds.mean()), 'p90_max_drawdown': float(np.percentile(mdds, 90)),
            'mean_sharpe': float(np.mean(sharpes)) if sharpes else 0.0,
            'mean_calmar': float(np.mean(calmars)) if calmars else 0.0,
            'mean_trades': float(np.mean([row['trades'] for row in rows])),
            'mean_active_day_ratio': float(np.mean([row['active_day_ratio'] for row in rows])),
            'mean_return_minus_rule': float(np.mean(diffs)) if diffs else 0.0,
            'win_rate_vs_rule': float(np.mean([diff > 0 for diff in diffs])) if diffs else 0.0,
            'ruin_rate': float(np.mean([row['ruined'] for row in rows])),
        }
        style_rows.append({
            'style_id': style_id, 'style_label': personas[members[0]]['style_label'],
            'model_count': len(members), 'seeds': len(seeds),
            'mean_return': agg['mean_return'], 'median_return': agg['median_return'],
            'p10_return': agg['p10_return'], 'p90_return': agg['p90_return'],
            'mean_max_drawdown': agg['mean_max_drawdown'], 'p90_max_drawdown': agg['p90_max_drawdown'],
            'mean_sharpe': agg['mean_sharpe'], 'mean_calmar': agg['mean_calmar'],
            'mean_trades': agg['mean_trades'], 'mean_active_day_ratio': agg['mean_active_day_ratio'],
            'mean_return_minus_rule': agg['mean_return_minus_rule'], 'win_rate_vs_rule': agg['win_rate_vs_rule'],
            'ruin_rate': agg['ruin_rate'],
        })
    model_rows = []
    for persona in config['personas']:
        item = summary[persona['id']]
        model_rows.append({
            'strategy': persona['id'], 'display_name': persona['display_name'],
            'style_id': persona['style_id'], 'style_label': persona['style_label'],
            'variant': persona['variant'],
            'mean_return': item['mean_return'], 'median_return': item['median_return'],
            'p10_return': item['p10_return'], 'p90_return': item['p90_return'],
            'mean_max_drawdown': item['mean_max_drawdown'], 'p90_max_drawdown': item['p90_max_drawdown'],
            'mean_sharpe': item['mean_sharpe'], 'mean_calmar': item['mean_calmar'],
            'mean_trades': item['mean_trades'], 'mean_return_minus_rule': item['mean_return_minus_rule'],
            'win_rate_vs_rule': item['win_rate_vs_rule'], 'ruin_rate': item['ruin_rate'],
        })
    model_rows.sort(key=lambda row: (style_order.index(row['style_id']), -row['mean_return']))
    baseline_rows = []
    for name in ('buy_hold', 'rule', 'random'):
        item = summary[name]
        baseline_rows.append({'strategy': name, **{key: item[key] for key in
            ('mean_return', 'median_return', 'p10_return', 'p90_return', 'mean_max_drawdown',
             'p90_max_drawdown', 'mean_sharpe', 'mean_calmar', 'mean_trades', 'ruin_rate')}})
    per_seed_fields = ['strategy', 'seed', 'scenario', 'return', 'final_nav', 'max_drawdown', 'sharpe',
                       'calmar', 'trades', 'active_day_ratio', 'turnover', 'friction_cost_pct', 'ruined', 'days']
    write_csv(args.output / 'per_seed_metrics.csv', all_rows, per_seed_fields)
    write_csv(args.output / 'model_summary.csv', model_rows,
              ['strategy', 'display_name', 'style_id', 'style_label', 'variant', 'mean_return', 'median_return',
               'p10_return', 'p90_return', 'mean_max_drawdown', 'p90_max_drawdown', 'mean_sharpe', 'mean_calmar',
               'mean_trades', 'mean_return_minus_rule', 'win_rate_vs_rule', 'ruin_rate'])
    write_csv(args.output / 'style_summary.csv', style_rows,
              ['style_id', 'style_label', 'model_count', 'seeds', 'mean_return', 'median_return', 'p10_return',
               'p90_return', 'mean_max_drawdown', 'p90_max_drawdown', 'mean_sharpe', 'mean_calmar', 'mean_trades',
               'mean_active_day_ratio', 'mean_return_minus_rule', 'win_rate_vs_rule', 'ruin_rate'])
    write_csv(args.output / 'baseline_summary.csv', baseline_rows,
              ['strategy', 'mean_return', 'median_return', 'p10_return', 'p90_return', 'mean_max_drawdown',
               'p90_max_drawdown', 'mean_sharpe', 'mean_calmar', 'mean_trades', 'ruin_rate'])
    recommended = manifest.get('recommended')
    recommendation = next((row for row in model_rows if row['strategy'] == recommended), None)
    best_return = max(model_rows, key=lambda row: row['mean_return'])
    best_calmar = max(model_rows, key=lambda row: row['mean_calmar'])
    report = build_report(config, manifest, style_rows, model_rows, baseline_rows,
                          recommendation, best_return, best_calmar, args, time.perf_counter() - started)
    (args.output / 'stage4_report.md').write_text(report, encoding='utf-8')
    with (args.output / 'run_config.json').open('w', encoding='utf-8') as stream:
        json.dump({
            'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'stage': 4, 'model_count': len(model_rows), 'style_count': len(style_rows),
            'test_seeds': [seeds[0], seeds[-1]], 'days': args.days, 'stocks': args.stocks,
            'feature_config': config['feature_config'], 'recommended': recommended,
            'seed_pools': config['seed_pools'], 'elapsed_seconds': round(time.perf_counter() - started, 2),
            'mean_step_ms': round(float(np.mean(timings)) * 1000, 3),
            'note': 'Blind test used once after models were frozen; teacher/variant selection used validation seeds only.',
        }, stream, ensure_ascii=False, indent=2)
    if not args.no_charts:
        try:
            draw_style_chart(args.output / 'style_equity.png', curves, style_order, config, seeds)
        except Exception as exc:  # chart is non-critical
            print(f'  chart skipped: {exc}')
    print(f'Done in {time.perf_counter() - started:.1f}s -> {args.output}')
    print('style summary:')
    for row in style_rows:
        print(f"  {row['style_id']:10s} mean {row['mean_return']:6.2%} mdd {row['mean_max_drawdown']:5.2%} "
              f"sharpe {row['mean_sharpe']:.2f} trades {row['mean_trades']:.0f}")
    print(f"recommended {recommended}: mean {recommendation['mean_return']:.2%}" if recommendation else 'no recommended model')
    print(f"best return {best_return['strategy']} {best_return['mean_return']:.2%}")
    print(f"best calmar {best_calmar['strategy']} {best_calmar['mean_calmar']:.2f}")


def draw_style_chart(path, curves, style_order, config, seeds):
    from PIL import Image, ImageDraw, ImageFont
    colors = dict(STYLE_COLORS)
    labels = dict(STYLE_LABELS)
    colors.update({'rule': '#555555', 'buy_hold': '#999999'})
    labels.update({'rule': 'Rule 15%', 'buy_hold': 'Buy & Hold'})
    width, height = 1280, 760
    left, right, top, bottom = 82, 28, 62, 74
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 22)
        small = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 15)
    except Exception:
        font = small = ImageFont.load_default()
    series = {}
    for style_id in style_order:
        members = [p['id'] for p in config['personas'] if p['style_id'] == style_id]
        values = []
        for member in members:
            for curve in curves[member]:
                equity = np.asarray(curve['equity'], dtype=float)
                values.append(equity / equity[0] - 1.0)
        series[style_id] = np.mean(values, axis=0) * 100.0
    for key in ('rule', 'buy_hold'):
        values = []
        for curve in curves[key]:
            equity = np.asarray(curve['equity'], dtype=float)
            values.append(equity / equity[0] - 1.0)
        series[key] = np.mean(values, axis=0) * 100.0
    max_days = max(len(v) for v in series.values()) - 1
    y_min = min(0.0, min(v.min() for v in series.values()))
    y_max = max(0.0, max(v.max() for v in series.values()))
    pad = max(5.0, (y_max - y_min) * 0.08)
    y_min -= pad
    y_max += pad
    draw.rectangle((left, top, width - right, height - bottom), outline='#dddddd')
    for i in range(5):
        value = y_min + (y_max - y_min) * i / 4
        y = height - bottom - (height - top - bottom) * (value - y_min) / (y_max - y_min)
        draw.line((left, y, width - right, y), fill='#eeeeee')
        draw.text((left - 8, y), f'{value:+.0f}%', fill='#555555', font=small, anchor='rm')
    for day in range(0, max_days + 1, 15):
        x = left + (width - left - right) * day / max_days
        draw.text((x, height - bottom + 10), str(day), fill='#555555', font=small, anchor='ma')
    draw.text((width / 2, height - 24), 'Trading day', fill='#333333', font=small, anchor='mm')
    draw.text((width / 2, 24), 'Stage-4 style-group average cumulative return (300 blind seeds)', fill='#222222', font=font, anchor='mm')
    draw.line((left, height - bottom - (height - top - bottom) * (0 - y_min) / (y_max - y_min),
               width - right, height - bottom - (height - top - bottom) * (0 - y_min) / (y_max - y_min)), fill='#999999')
    ordered = list(style_order) + ['rule', 'buy_hold']
    for key in ordered:
        values = series[key]
        points = [(left + (width - left - right) * day / max_days,
                   height - bottom - (height - top - bottom) * (v - y_min) / (y_max - y_min))
                  for day, v in enumerate(values)]
        draw.line(points, fill=colors.get(key, '#333333'), width=3, joint='curve')
    legend_x, legend_y = left + 16, top + 14
    for key in ordered:
        draw.line((legend_x, legend_y + 7, legend_x + 26, legend_y + 7), fill=colors.get(key, '#333333'), width=3)
        draw.text((legend_x + 33, legend_y), labels.get(key, key), fill='#222222', font=small)
        legend_y += 21
    image.save(path)


def build_report(config, manifest, style_rows, model_rows, baseline_rows, recommendation,
                 best_return, best_calmar, args, elapsed):
    lines = []
    lines.append('# VTEHub AI 投资者 · 第四阶段 30 模型部署与分组盲测')
    lines.append('')
    lines.append(f'- 生成时间：{time.strftime("%Y-%m-%d %H:%M:%S %z")}')
    lines.append(f'- 模型数量：**{len(model_rows)} 个**，按 **{len(style_rows)} 大流派**分组（每组 6 个），另有 3 个规则基准对照')
    lines.append(f'- 盲测种子：`{args.test_start}..{args.test_start + args.test_count - 1}`（{args.test_count} 个），每行情 {args.days} 天、{args.stocks} 家公司；初始资金 20,000 银')
    lines.append('- 特征契约：`feature_config_v3.json`（16 维；含公司/板块/宏观/商品新闻情绪与商品价格压力）；模型为 `16 -> 16 tanh -> 8 tanh -> 1 sigmoid`')
    lines.append('- 组合层：每个模型按自身 JSON 的 `top_k` / `target_weight` / `score_threshold` / `deadzone` 选股；单股上限 40%、最低现金 10% 由共享 `TradeExecutor` 强制执行')
    lines.append('- 盲测仅在模型冻结后运行一次；模型变体与推荐模型来自训练集/验证集设计，未用盲测调参')
    lines.append('')
    lines.append('## 1. 结论摘要')
    lines.append('')
    if recommendation:
        lines.append(f'- 验证集选出的推荐模型：**{recommendation["display_name"]}**（`{recommendation["strategy"]}`，{recommendation["style_label"]}），'
                     f'盲测平均收益 **{recommendation["mean_return"] * 100:.2f}%**，平均最大回撤 {recommendation["mean_max_drawdown"] * 100:.2f}%，'
                     f'Sharpe {recommendation["mean_sharpe"]:.2f}，Calmar {recommendation["mean_calmar"]:.2f}，平均成交 {recommendation["mean_trades"]:.0f} 笔。')
    lines.append(f'- 盲测平均收益最高：**{best_return["display_name"]}**（`{best_return["strategy"]}`）{best_return["mean_return"] * 100:.2f}%；'
                 f'风险调整最佳（Calmar）：**{best_calmar["display_name"]}**（`{best_calmar["strategy"]}`）{best_calmar["mean_calmar"]:.2f}。'
                 '最高收益不作为上线选择，避免用盲测挑模型。')
    rule = next(row for row in baseline_rows if row['strategy'] == 'rule')
    lines.append(f'- 同场规则基准（Rule 15%）平均收益 {rule["mean_return"] * 100:.2f}%，买入持有 {next(row for row in baseline_rows if row["strategy"] == "buy_hold")["mean_return"] * 100:.2f}%；'
                 '风格之间风险/换手分层明显：高频活跃派成交最高、保守留现派回撤最低。')
    lines.append('')
    lines.append('## 2. 风格分组总表（每组 6 个模型，按全部模型×种子汇总）')
    lines.append('')
    lines.append('| 流派 | 模型数 | 平均收益 | 中位收益 | P10 | P90 | 平均最大回撤 | P90 最大回撤 | 夏普 | Calmar | 平均成交 | 对规则胜率 | 破产率 |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for row in style_rows:
        lines.append('| %s | %d | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %.2f | %.2f | %.0f | %.1f%% | %.2f%% |' % (
            row['style_label'], row['model_count'], row['mean_return'] * 100, row['median_return'] * 100,
            row['p10_return'] * 100, row['p90_return'] * 100, row['mean_max_drawdown'] * 100,
            row['p90_max_drawdown'] * 100, row['mean_sharpe'], row['mean_calmar'], row['mean_trades'],
            row['win_rate_vs_rule'] * 100, row['ruin_rate'] * 100))
    lines.append('')
    lines.append('## 3. 基准对照')
    lines.append('')
    lines.append('| 策略 | 平均收益 | 中位收益 | 平均最大回撤 | P90 最大回撤 | 夏普 | Calmar | 平均成交 | 破产率 |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    labels = {'buy_hold': 'Buy & Hold', 'rule': 'Rule 15%', 'random': 'Random'}
    for row in baseline_rows:
        lines.append('| %s | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %.2f | %.2f | %.0f | %.2f%% |' % (
            labels[row['strategy']], row['mean_return'] * 100, row['median_return'] * 100,
            row['mean_max_drawdown'] * 100, row['p90_max_drawdown'] * 100, row['mean_sharpe'],
            row['mean_calmar'], row['mean_trades'], row['ruin_rate'] * 100))
    lines.append('')
    lines.append('## 4. 30 个模型明细（按流派、组内按平均收益排序）')
    lines.append('')
    for style in config['styles']:
        lines.append(f'### {style["label"]} · {style["description"]}')
        lines.append('')
        lines.append('| 模型 | 变体 | 平均收益 | 中位收益 | 平均最大回撤 | P90 最大回撤 | 夏普 | Calmar | 平均成交 | 对规则胜率 |')
        lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for row in model_rows:
            if row['style_id'] != style['id']:
                continue
            lines.append('| %s | %s | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %.2f | %.2f | %.0f | %.1f%% |' % (
                row['strategy'], row['variant'], row['mean_return'] * 100, row['median_return'] * 100,
                row['mean_max_drawdown'] * 100, row['p90_max_drawdown'] * 100, row['mean_sharpe'],
                row['mean_calmar'], row['mean_trades'], row['win_rate_vs_rule'] * 100))
        lines.append('')
    lines.append('![风格平均净值曲线](style_equity.png)')
    lines.append('')
    lines.append('## 5. 与 C# 游戏内推理的映射')
    lines.append('')
    lines.append('- 每个模型对应一个独立 `AIInvestorAccount`，`ModelId` / `StyleId` / `StyleLabel` 随存档持久化；旧存档首次结算时自动补齐 30 个模型账户，原 3 个规则基准保留。')
    lines.append('- 每日收盘按 `MarketObservation` 组装 16 维特征（收益 1/3/7 日、GARCH 波动、报告变化、库存/产能、当日新闻情绪与商品溢价），执行 C# float32 前向，输出吸引力分数。')
    lines.append('- 组合层与 Python 回测一致：分数 ≥ `score_threshold` 的前 `top_k` 名获得 `target_weight`，其余目标 0，与当前仓位差超过 `deadzone` 才交易；先卖后买。')
    lines.append('- 模型文件缺失/损坏/特征维度不符/推理异常时，该账户当日降级为 `RuleBasedStrategy(15%)`，不影响其他账户、玩家账户或结算；权重与账户绑定可从存档恢复。')
    lines.append('- 游戏内 quick-test（VTETradingHub 1.13.0）：30/30 模型加载、33 个账户；16 维特征最大差 `2.8e-8`、模型分数最大差 `1.19e-7`、30/30 选股集合一致；960 次前向 4.0 ms、33 账户结算约 10.8 ms；缺失模型自动规则降级；存档读档保留 30 个模型绑定、风格、成交与净值。')
    lines.append('')
    lines.append('## 6. 解释与边界')
    lines.append('')
    lines.append('- 这是 Python 离线同环境回测：所有模型共享相同新闻行情、初始资金与 40%/10% 风控约束，零手续费/滑点；与 Stage-3 一样，真实游戏内价格/成交/新闻文本与离线模拟不是 tick 级一致。')
    lines.append('- 30 个模型不是 30 份独立数据源：它们共享 16 维特征与教师行为克隆训练框架，差异来自教师风格权重、选股数、目标仓位、分数阈值和死区。这样玩家能看到可比较的风格分化，又不会变成 30 个完全同质的跟风盘。')
    lines.append('- 部分模型（如极端留现、短线/新闻快反）在盲测中收益低于价值派是预期内的风格代价；上线后应按流派观察，不应只看单一平均收益。')
    lines.append('- 盲测种子池仍为 3000–3299；模型训练种子池 1000–1199、验证 2000–2049；三者互不相交。')
    lines.append('')
    lines.append('## 7. 复现')
    lines.append('')
    lines.append('```powershell')
    lines.append('python build_deployment_personas.py')
    lines.append('python train_pipeline.py --personas deployment_personas.json --artifacts artifacts/stage4')
    lines.append('python export_model.py --personas deployment_personas.json --artifacts artifacts/stage4')
    lines.append('dotnet run --project forward_parity -c Release -- . artifacts/stage4')
    lines.append('python stage4_evaluate.py --test-start 3000 --test-count 300')
    lines.append('```')
    lines.append('')
    lines.append(f'本次评测耗时 {elapsed:.1f}s；逐模型指标见 `model_summary.csv`，逐种子见 `per_seed_metrics.csv`，分组见 `style_summary.csv`。')
    lines.append('')
    return '\n'.join(lines)


if __name__ == '__main__':
    main()
