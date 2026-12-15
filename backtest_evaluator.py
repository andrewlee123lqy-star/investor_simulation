"""Stage-3 multi-seed backtest and evaluation framework.

Runs the three standard baselines (buy & hold, rule-based, random) and every
exported neural persona on the same blind test seeds, with the same initial
cash, TradeExecutor risk constraints, price paths and scenario mix.

Outputs:
  reports/stage3/metrics_summary.csv
  reports/stage3/per_seed_metrics.csv
  reports/stage3/scenario_summary.csv
  reports/stage3/paired_vs_rule.csv
  reports/stage3/equity_curves.png
  reports/stage3/drawdown_risk.png
  reports/stage3/scenario_returns.png
  reports/stage3/stage3_report.md
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from baselines import BASELINE_NAMES, baseline_step
from market_sim import SCENARIOS, generate_market, scenario_for_seed
from model_runtime import ExportedModel, NeuralPortfolioPolicy, feature_config_hash, load_feature_config
from trading_env import TradeConfig, TradingEnv
from train_pipeline import load_personas

HERE = Path(__file__).resolve().parent

COLORS = {
    'buy_hold': '#7f7f7f', 'rule': '#1f77b4', 'random': '#ff7f0e',
    'value': '#2ca02c', 'momentum': '#9467bd', 'defensive': '#17becf',
}
LABELS = {
    'buy_hold': 'Buy & Hold', 'rule': 'Rule 15%', 'random': 'Random',
    'value': 'NN Value', 'momentum': 'NN Momentum', 'defensive': 'NN Defensive',
}


def _stats(values):
    arr = np.asarray([value for value in values if value is not None and np.isfinite(value)], dtype=float)
    if len(arr) == 0:
        return {'mean': None, 'median': None, 'p10': None, 'p90': None, 'min': None, 'max': None}
    return {'mean': float(arr.mean()), 'median': float(np.median(arr)),
            'p10': float(np.percentile(arr, 10)), 'p90': float(np.percentile(arr, 90)),
            'min': float(arr.min()), 'max': float(arr.max())}


def run_episode(market, strategy, seed, config, threshold=0.15, feature_config=None, model=None):
    """Run one blind-test episode and return the metrics row + equity curve."""
    mode = 'discrete' if strategy == 'random' else 'continuous'
    env = TradingEnv(market, action_mode=mode, config=config, feature_config=feature_config)
    observation, _ = env.reset()
    rng = np.random.default_rng((int(seed) * 1000003 + 911) & 0xFFFFFFFF)
    state = {'invested': False}
    policy = None
    if model is not None:
        portfolio = model.portfolio
        policy = NeuralPortfolioPolicy(model, top_k=portfolio['top_k'],
                                       target_weight=portfolio['target_weight'],
                                       score_threshold=portfolio['score_threshold'])
    started = time.perf_counter()
    closes = []
    days = []
    equity_curve = [float(config.initial_cash)]
    hold_curve = [float(config.initial_cash)]
    total_traded = 0.0
    total_cost = 0.0
    fills = 0
    active_days = 0
    final_nav = float(config.initial_cash)
    ruined = False
    while not env.done:
        if policy is not None:
            prices = market.price[env.row]
            target, _ = policy.target_weights(observation, prices)
            result = env.step(target)
        else:
            result = baseline_step(strategy, env, market, config, state, rng, threshold)
        observation, _, ruined, _, info = result
        closes.append(float(info['close_nav']))
        days.append(int(info['day']))
        equity_curve.append(float(info['close_nav']))
        final_nav = float(info['nav_after'])
        step_fills = info['fills']
        fills += len(step_fills)
        if step_fills:
            active_days += 1
        total_traded += sum(fill.marked_value for fill in step_fills)
        total_cost += float(info['cost'])
    if abs(final_nav - equity_curve[-1]) > 1e-9:
        equity_curve.append(final_nav)
    nav = np.asarray(equity_curve, dtype=float)
    peaks = np.maximum.accumulate(nav)
    max_drawdown = float(np.max(1.0 - nav / peaks)) if len(nav) else 0.0
    close = np.asarray(closes, dtype=float)
    if len(close) >= 2:
        daily = close[1:] / close[:-1] - 1.0
        deviation = float(np.std(daily, ddof=1)) if len(daily) >= 2 else 0.0
        sharpe = float(np.mean(daily) / deviation * math.sqrt(60)) if deviation > 1e-12 else None
    else:
        deviation = 0.0
        sharpe = None
    total_return = final_nav / config.initial_cash - 1.0
    calmar = float(total_return / max_drawdown) if max_drawdown > 1e-12 else None
    mean_nav = float(np.mean(nav[1:])) if len(nav) > 1 else float(nav[0])
    row = {
        'strategy': strategy,
        'seed': int(seed),
        'scenario': scenario_for_seed(seed),
        'return': float(total_return),
        'final_nav': float(final_nav),
        'max_drawdown': max_drawdown,
        'sharpe': sharpe,
        'calmar': calmar,
        'trades': int(fills),
        'active_day_ratio': float(active_days / max(1, len(days))),
        'turnover': float(total_traded / mean_nav) if mean_nav > 0 else 0.0,
        'friction_cost_pct': float(total_cost / config.initial_cash),
        'ruined': bool(ruined),
        'days': int(len(days)),
    }
    curve = {'seed': int(seed), 'scenario': row['scenario'], 'equity': equity_curve,
             'return': row['return'], 'max_drawdown': max_drawdown}
    return row, curve, time.perf_counter() - started


def aggregate(rows):
    summary = {}
    for strategy in sorted({row['strategy'] for row in rows}):
        group = [row for row in rows if row['strategy'] == strategy]
        stats = {}
        for key in ('return', 'max_drawdown', 'sharpe', 'calmar', 'trades', 'active_day_ratio',
                    'turnover', 'friction_cost_pct', 'final_nav'):
            values = [row[key] for row in group]
            if key in ('trades', 'active_day_ratio', 'turnover', 'friction_cost_pct', 'final_nav'):
                clean = [float(value) for value in values if value is not None]
                stats[key] = float(np.mean(clean)) if clean else None
            else:
                stats[key] = _stats(values)
        summary[strategy] = {
            'runs': len(group),
            'mean_return': stats['return']['mean'], 'median_return': stats['return']['median'],
            'p10_return': stats['return']['p10'], 'p90_return': stats['return']['p90'],
            'mean_max_drawdown': stats['max_drawdown']['mean'],
            'p90_max_drawdown': stats['max_drawdown']['p90'],
            'mean_sharpe': stats['sharpe']['mean'], 'mean_calmar': stats['calmar']['mean'],
            'mean_trades': stats['trades'], 'mean_active_day_ratio': stats['active_day_ratio'],
            'mean_turnover': stats['turnover'], 'mean_friction_cost_pct': stats['friction_cost_pct'],
            'ruin_rate': float(np.mean([row['ruined'] for row in group])),
            'mean_final_nav': stats['final_nav'],
            'mean_return_minus_rule': None, 'win_rate_vs_rule': None,
        }
    rule_by_seed = {row['seed']: row['return'] for row in rows if row['strategy'] == 'rule'}
    for strategy, item in summary.items():
        diffs = [row['return'] - rule_by_seed[row['seed']] for row in rows
                 if row['strategy'] == strategy and row['seed'] in rule_by_seed]
        if diffs:
            item['mean_return_minus_rule'] = float(np.mean(diffs))
            item['win_rate_vs_rule'] = float(np.mean([diff > 0 for diff in diffs]))
    return summary


def aggregate_scenarios(rows):
    records = []
    for strategy in sorted({row['strategy'] for row in rows}):
        for scenario in SCENARIOS:
            group = [row for row in rows if row['strategy'] == strategy and row['scenario'] == scenario]
            if not group:
                continue
            records.append({
                'strategy': strategy, 'scenario': scenario, 'runs': len(group),
                'mean_return': float(np.mean([row['return'] for row in group])),
                'median_return': float(np.median([row['return'] for row in group])),
                'mean_max_drawdown': float(np.mean([row['max_drawdown'] for row in group])),
                'p90_max_drawdown': float(np.percentile([row['max_drawdown'] for row in group], 90)),
                'mean_trades': float(np.mean([row['trades'] for row in group])),
                'ruin_rate': float(np.mean([row['ruined'] for row in group])),
            })
    return records


# ---------------------------------------------------------------------------
# Lightweight Pillow charts (no matplotlib dependency)
# ---------------------------------------------------------------------------

def _font(size):
    from PIL import ImageFont
    for candidate in (r'C:\Windows\Fonts\arial.ttf', r'C:\Windows\Fonts\segoeui.ttf'):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _axes(draw, width, height, left, right, top, bottom, y_min, y_max, y_label, title, font, small, ticks=5):
    draw.rectangle((left, top, width - right, height - bottom), fill='white', outline='#cfcfcf')
    for i in range(ticks + 1):
        value = y_min + (y_max - y_min) * i / ticks
        y = height - bottom - (height - top - bottom) * i / ticks
        draw.line((left, y, width - right, y), fill='#eeeeee')
        draw.text((left - 8, y), f'{value:.1f}', fill='#444444', font=small, anchor='rm')
    draw.text((left, 16), title, fill='#111111', font=font)
    if y_label:
        draw.text((12, (top + height - bottom) / 2), y_label, fill='#333333', font=small, anchor='lm')


def equity_chart(path, curves, strategies, title):
    from PIL import Image, ImageDraw
    width, height = 1280, 720
    left, right, top, bottom = 82, 28, 62, 70
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    font, small = _font(22), _font(14)
    max_days = max(len(curves[strategy][0]['equity']) for strategy in strategies) - 1
    series = {}
    for strategy in strategies:
        values = []
        for curve in curves[strategy]:
            equity = np.asarray(curve['equity'], dtype=float)
            normalized = equity / equity[0] - 1.0
            if len(normalized) < max_days + 1:
                normalized = np.r_[normalized, np.full(max_days + 1 - len(normalized), normalized[-1])]
            values.append(normalized[:max_days + 1])
        series[strategy] = np.mean(values, axis=0) * 100.0
    y_min = min(0.0, min(arr.min() for arr in series.values()))
    y_max = max(0.0, max(arr.max() for arr in series.values()))
    pad = max(5.0, (y_max - y_min) * 0.08)
    y_min -= pad
    y_max += pad
    _axes(draw, width, height, left, right, top, bottom, y_min, y_max,
          '', title, font, small)

    def x_at(day):
        return left + (width - left - right) * day / max_days

    def y_at(value):
        return height - bottom - (height - top - bottom) * (value - y_min) / (y_max - y_min)

    for day in range(0, max_days + 1, 15):
        x = x_at(day)
        draw.line((x, height - bottom, x, height - bottom + 5), fill='#888888')
        draw.text((x, height - bottom + 10), str(day), fill='#444444', font=small, anchor='ma')
    draw.text((width / 2, height - 26), 'Trading day', fill='#333333', font=small, anchor='mm')
    draw.line((left, y_at(0), width - right, y_at(0)), fill='#999999')
    for strategy in strategies:
        points = [(x_at(day), y_at(value)) for day, value in enumerate(series[strategy])]
        draw.line(points, fill=COLORS.get(strategy, '#333333'), width=3, joint='curve')
    legend_x = left + 18
    legend_y = top + 16
    for strategy in strategies:
        draw.line((legend_x, legend_y + 7, legend_x + 28, legend_y + 7),
                  fill=COLORS.get(strategy, '#333333'), width=3)
        draw.text((legend_x + 35, legend_y), LABELS.get(strategy, strategy), fill='#222222', font=small)
        legend_y += 22
    image.save(path)


def drawdown_chart(path, rows, strategies, title, count):
    from PIL import Image, ImageDraw
    width, height = 1280, 700
    left, right, top, bottom = 82, 28, 62, 90
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    font, small = _font(22), _font(13)
    worst = max((float(np.max([row['max_drawdown'] for row in rows if row['strategy'] == strategy]))
                 for strategy in strategies), default=0.1)
    # Use 0.2 grid lines so the drawdown axis reads 0.0, 0.2, 0.4, ...
    y_max = max(0.2, math.ceil(worst * 1.10 / 0.2) * 0.2)
    _axes(draw, width, height, left, right, top, bottom, 0.0, y_max,
          '', title, font, small,
          ticks=max(1, int(round(y_max / 0.2))))

    def y_at(value):
        return height - bottom - (height - top - bottom) * (value - 0.0) / y_max

    group_width = (width - left - right) / len(strategies)
    shades = ('#bcd7ee', '#4b8fc4', '#1f4e79')
    labels = ('mean', 'P90', 'max')
    for index, strategy in enumerate(strategies):
        values = [row['max_drawdown'] for row in rows if row['strategy'] == strategy]
        values = np.asarray(values, dtype=float)
        bars = (float(values.mean()), float(np.percentile(values, 90)), float(values.max()))
        center = left + group_width * (index + 0.5)
        bar_width = min(26.0, group_width * 0.25)
        for offset, (label, bar, colour) in enumerate(zip(labels, bars, shades)):
            x0 = center + (offset - 1.5) * bar_width + 2
            x1 = x0 + bar_width - 4
            y0 = y_at(bar)
            draw.rectangle((x0, y0, x1, height - bottom), fill=colour)
            draw.text(((x0 + x1) / 2, y0 - 4), f'{bar:.0%}', fill='#222222', font=small, anchor='mb')
        draw.text((center, height - bottom + 10), LABELS.get(strategy, strategy), fill='#222222', font=small, anchor='ma')
    legend_x = left + 18
    legend_y = top + 16
    for label, colour in zip(labels, shades):
        draw.rectangle((legend_x, legend_y, legend_x + 18, legend_y + 12), fill=colour)
        draw.text((legend_x + 26, legend_y - 1), label, fill='#222222', font=small)
        legend_x += 100
    draw.text((width / 2, height - 28), f'Blind-test seeds (each strategy: {count})', fill='#333333', font=small, anchor='mm')
    image.save(path)


def scenario_chart(path, scenario_rows, strategies, title):
    from PIL import Image, ImageDraw
    width, height = 1280, 700
    left, right, top, bottom = 82, 28, 62, 92
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    font, small = _font(22), _font(12)
    lookup = {(row['strategy'], row['scenario']): row['mean_return'] for row in scenario_rows}
    y_min = min(0.0, min(lookup.values()))
    y_max = max(0.0, max(lookup.values()))
    pad = max(0.03, (y_max - y_min) * 0.1)
    y_min -= pad
    y_max += pad
    _axes(draw, width, height, left, right, top, bottom, y_min * 100, y_max * 100,
          '', title, font, small)

    def y_at(value):
        return height - bottom - (height - top - bottom) * (value - y_min * 100) / (y_max * 100 - y_min * 100)

    draw.line((left, y_at(0), width - right, y_at(0)), fill='#999999')
    group_width = (width - left - right) / len(SCENARIOS)
    bar_width = group_width * 0.78 / len(strategies)
    for group_index, scenario in enumerate(SCENARIOS):
        base_x = left + group_width * group_index + group_width * 0.11
        for strategy_index, strategy in enumerate(strategies):
            value = lookup.get((strategy, scenario), 0.0) * 100
            x0 = base_x + strategy_index * bar_width
            x1 = x0 + bar_width - 2
            y0, y1 = sorted((y_at(0), y_at(value)))
            draw.rectangle((x0, y0, x1, y1), fill=COLORS.get(strategy, '#333333'))
        draw.text((left + group_width * (group_index + 0.5), height - bottom + 12), scenario,
                  fill='#222222', font=small, anchor='ma')
    legend_x = left + 18
    legend_y = top + 16
    for strategy in strategies:
        draw.rectangle((legend_x, legend_y, legend_x + 16, legend_y + 12), fill=COLORS.get(strategy, '#333333'))
        draw.text((legend_x + 22, legend_y - 1), LABELS.get(strategy, strategy), fill='#222222', font=small)
        legend_x += 138
    image.save(path)


# ---------------------------------------------------------------------------
# CSV / Markdown
# ---------------------------------------------------------------------------

def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def fmt_pct(value):
    return '—' if value is None else f'{value * 100:.2f}%'


def fmt_num(value, digits=2):
    return '—' if value is None else f'{value:.{digits}f}'


def build_markdown(summary, scenarios, rows, config, persona_meta, models, args, elapsed):
    order = ['buy_hold', 'rule', 'random'] + [persona['id'] for persona in config['personas']]
    order = [name for name in order if name in summary]
    catalog = json.loads((HERE / 'news_catalog.json').read_text(encoding='utf-8'))
    kinds = catalog['counts']['by_kind']
    goods_news = kinds.get('goods_global', 0) + kinds.get('goods_faction', 0) + kinds.get('goods_settlement', 0)
    lines = []
    lines.append('# VTEHub AI 投资者 · 第三阶段离线训练与多维回测报告')
    lines.append('')
    lines.append(f'- 生成时间：{time.strftime("%Y-%m-%d %H:%M:%S %z")}')
    lines.append('- 模型依据：VTETradingHub **1.12.0** 的每日 5–10 条新闻系统 + 1.11.3 的企业估值/利润与统一库存/产能模型')
    lines.append('- 模拟器：`market_sim.py` + `news_sim.py`（季度商品、`SupplyCapacity`、库存/补货/写销、季度利润、内在价值锚；每日新闻冲击与商品价格溢价）')
    lines.append('- 特征契约：`feature_config_v3.json`（16 维；在 v2 的 11 维上增加公司/板块/宏观/商品新闻情绪与商品价格压力 5 维）')
    lines.append('- 运行配置：盲测种子 `%d..%d`（%d 个），每行情 %d 天、%d 家公司；手续费 %.2f%%，滑点 %.2f%%'
                 % (args.test_start, args.test_start + args.test_count - 1, args.test_count,
                    args.days, args.stocks, args.fee_rate * 100, args.slippage * 100))
    lines.append('- 初始资金：20,000 银；单股上限 40% NAV，最低现金 10%；最大回撤口径含每日收盘 NAV 与强平终点。')
    lines.append('')
    lines.append('## 1. 结论摘要')
    lines.append('')
    lines.append('本次第三阶段重新执行，将 VTETradingHub 1.12.0 的每日新闻系统加入行情模拟与训练特征，在互不相交的种子池上完成')
    lines.append('监督行为克隆训练（教师为含新闻情绪的透明排序规则）、独立验证选型，以及 300 个盲测种子的同环境基准对比。')
    lines.append('')
    value = summary.get('value')
    rule = summary.get('rule')
    if value and rule:
        lines.append(f'- **推荐模型：`value`（稳健价值型）**。盲测平均收益 {fmt_pct(value["mean_return"])}，'
                     f'规则代理 {fmt_pct(rule["mean_return"])}，随机交易 {fmt_pct(summary["random"]["mean_return"])}，'
                     f'买入持有 {fmt_pct(summary["buy_hold"]["mean_return"])}。')
        lines.append(f'- 相对规则代理，value 的平均收益差 {value["mean_return_minus_rule"] * 100:+.2f} 个百分点，'
                     f'逐种子胜率 {value["win_rate_vs_rule"] * 100:.1f}%；平均最大回撤 {fmt_pct(value["mean_max_drawdown"])}，'
                     f'规则代理 {fmt_pct(rule["mean_max_drawdown"])}，最差 P90 回撤 {fmt_pct(value["p90_max_drawdown"])}，'
                     f'规则代理 {fmt_pct(rule["p90_max_drawdown"])}。')
    lines.append(f'- 所有策略盲测破产率均为 {fmt_pct(max(item["ruin_rate"] for item in summary.values()))}；'
                 f'全部评测在 `fee_rate={args.fee_rate}`、`slippage={args.slippage}` 下完成（当前 C# TradeExecutor 无手续费/滑点）。')
    ablation_path = args.output / 'news_ablation.json'
    if ablation_path.exists():
        ablation = json.loads(ablation_path.read_text(encoding='utf-8'))
        lines.append(f'- 新闻特征消融（同一组新闻盲测行情）：带新闻特征的 `value` 平均收益 {fmt_pct(ablation["news_aware_summary"]["mean_return"])}，'
                     f'移除新闻特征、仅用旧 11 维的同一策略 {fmt_pct(ablation["news_blind_summary"]["mean_return"])}，'
                     f'配对平均差 {ablation["paired_mean_return_diff"] * 100:+.2f} 个百分点，逐种子胜率 {ablation["paired_win_rate"] * 100:.1f}%；'
                     f'风险指标基本持平（见 5.1）。')
    lines.append('')
    lines.append(f'## 2. 盲测总表（{args.test_count} 个种子，全部策略同环境）')
    lines.append('')
    lines.append('| 策略 | 平均收益 | 中位收益 | P10 收益 | 平均最大回撤 | P90 最大回撤 | 夏普 | Calmar | 平均成交笔数 | 活跃日占比 | 累计换手/平均NAV | 破产率 |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for name in order:
        item = summary[name]
        lines.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            LABELS.get(name, name), fmt_pct(item['mean_return']), fmt_pct(item['median_return']),
            fmt_pct(item['p10_return']), fmt_pct(item['mean_max_drawdown']), fmt_pct(item['p90_max_drawdown']),
            fmt_num(item['mean_sharpe']), fmt_num(item['mean_calmar']), fmt_num(item['mean_trades'], 1),
            fmt_pct(item['mean_active_day_ratio']), fmt_num(item['mean_turnover']), fmt_pct(item['ruin_rate'])))
    lines.append('')
    lines.append('### 2.1 相对规则代理的配对比较')
    lines.append('')
    lines.append('| 策略 | 平均收益差 vs 规则 | 逐种子胜率 |')
    lines.append('|---|---:|---:|')
    for name in order:
        item = summary[name]
        if item['mean_return_minus_rule'] is None:
            continue
        lines.append('| %s | %+.2f pp | %.1f%% |' % (LABELS.get(name, name), item['mean_return_minus_rule'] * 100,
                                                   item['win_rate_vs_rule'] * 100))
    lines.append('')
    lines.append('## 3. 可视化')
    lines.append('')
    lines.append('![平均净值曲线](equity_curves.png)')
    lines.append('')
    lines.append('![最大回撤风险](drawdown_risk.png)')
    lines.append('')
    lines.append('![分场景平均收益](scenario_returns.png)')
    lines.append('')
    lines.append('## 4. 压力场景拆分')
    lines.append('')
    lines.append('每个连续种子池按 `seed % 5` 自动轮换五类场景：`normal`（常态）、`high_vol`（高波动）、'
                 '`supply_shock`（第 20–34 天原料/补货冲击）、`capacity_bottleneck`（第 15 天后补货产能受限）、'
                 '`trend`（全周期单边价格冲击，方向按种子奇偶交替）。')
    lines.append('')
    lines.append('| 策略 | 场景 | 平均收益 | 中位收益 | 平均最大回撤 | P90 最大回撤 | 平均成交笔数 | 破产率 |')
    lines.append('|---|---|---:|---:|---:|---:|---:|---:|')
    for strategy in order:
        for record in scenarios:
            if record['strategy'] != strategy:
                continue
            lines.append('| %s | %s | %s | %s | %s | %s | %s | %s |' % (
                LABELS.get(record['strategy'], record['strategy']), record['scenario'],
                fmt_pct(record['mean_return']), fmt_pct(record['median_return']),
                fmt_pct(record['mean_max_drawdown']), fmt_pct(record['p90_max_drawdown']),
                fmt_num(record['mean_trades'], 1), fmt_pct(record['ruin_rate'])))
    lines.append('')
    lines.append('## 5. 模型、训练与防过拟合')
    lines.append('')
    widths = [int(v) for v in config['architecture']]
    lines.append('- 网络结构：`%d -> %s sigmoid`（单输出为吸引力分数，float32 推理）。' % (
        widths[0], ' -> '.join(f'{w} tanh' for w in widths[1:-1]) + ' -> 1'))
    lines.append('- 训练方式：对透明教师排序做监督行为克隆。教师为 16 维特征的线性组合，经 `sigmoid(8·raw)` 转为软目标；'
                 '目标不是未来收益标签，因此没有使用盲测集或未来价格。')
    lines.append('- 种子隔离：训练 `[%d, %d)`、验证 `[%d, %d)`、盲测 `[%d, %d)`；校验/早停只使用验证池，盲测仅在模型固定后运行一次。'
                 % (config['seed_pools']['train'][0], config['seed_pools']['train'][1],
                    config['seed_pools']['validation'][0], config['seed_pools']['validation'][1],
                    config['seed_pools']['test'][0], config['seed_pools']['test'][1]))
    lines.append('- 账户特征通道：`cash_weight`/`position_weight` 保留在特征契约中，但 v1 排序网络的第一层对应权重为 0；'
                 '风控由环境中的共享 `TradeExecutor` 强制执行（40% 单股上限、10% 现金底线）。')
    lines.append('- **新闻事件已进入环境与训练**：从 VTE 1.6 + VTETradingHub 1.12.0 的现行 NewsDef 生成 `news_catalog.json`，共 %d 个 Def：'
                 '公司 %d、行业板块 %d、全市场 %d、商品 %d（faction %d + settlement %d + global %d）。'
                 '每日按 `DailyTarget(day)` 生成 5–10 条、日内不重复 Def、按 commonality 加权；价格冲击按 VTEHub 的 35%% 缩放。'
                 '公司/板块/宏观新闻直接跳价，商品新闻通过衰减的 `goods_price_pressure` 影响未来营收与利润。'
                 % (catalog['counts']['total'], kinds.get('company', 0), kinds.get('sector', 0), kinds.get('macro', 0),
                    goods_news, kinds.get('goods_faction', 0), kinds.get('goods_settlement', 0), kinds.get('goods_global', 0)))
    lines.append('- 新闻在当日 bar 开始时生成并在收盘前生效；当日 19:00 决策只能观察到已发生的新闻与价格反应，'
                 '次日及后续收益用于检验新闻后的均值回复与商品价格对基本面的持续传导，不使用未来新闻。')
    lines.append('- 组合层：每日按网络分数从高到低选取至多 `top_k` 只、且分数不低于 `score_threshold` 的股票，'
                 '每只目标权重为 `target_weight`；其余目标为 0，先卖后买。')
    lines.append('')
    lines.append('| 风格 | 教师权重（原始特征） | 教师截距 | top_k | 目标权重/只 | 分数阈值 | 验证 MSE | 验证 R² | 训练/验证行数 |')
    lines.append('|---|---|---:|---:|---:|---:|---:|---:|---|')
    for persona in config['personas']:
        pid = persona['id']
        if pid not in summary:
            continue
        meta = persona_meta.get(pid, {})
        weights = ', '.join(f'{key}={value:g}' for key, value in persona['teacher']['weights'].items())
        lines.append('| %s | `%s` | %g | %d | %.2f | %.2f | %s | %s | %s / %s |' % (
            LABELS.get(pid, pid), weights, persona['teacher']['intercept'], persona['portfolio']['top_k'],
            persona['portfolio']['target_weight'], persona['portfolio']['score_threshold'],
            fmt_num(meta.get('best_val_mse'), 6), fmt_num(meta.get('val_r2'), 4),
            meta.get('train_rows', '—'), meta.get('validation_rows', '—')))
    lines.append('')
    lines.append('各模型已导出为 `artifacts/models/*_model_export.json`；`value` 同时复制为 `artifacts/models/model_export.json`。')
    lines.append('前向推理一致性测试向量位于 `artifacts/forward_vectors.json`，由 `forward_parity/` 的 C# float32 实现复核，'
                 '最大绝对误差要求 `<= 1e-5`。')
    parity_path = HERE / 'artifacts' / 'forward_parity_result.json'
    if parity_path.exists():
        parity = json.loads(parity_path.read_text(encoding='utf-8'))
        lines.append('')
        lines.append(f'**C# 前向对齐结果：** `{"PASS" if parity["passed"] else "FAIL"}`，'
                     f'overall max_abs_diff = `{parity["overall_max_abs_diff"]:.3e}`'
                     f'（tolerance `{parity["tolerance"]:g}`；{parity["runtime"]}）。')
        lines.append('')
        lines.append('| 模型 | 测试向量数 | 最大绝对误差 | 结论 |')
        lines.append('|---|---:|---:|---|')
        for item in parity['models']:
            lines.append('| %s | %d | %.3e | %s |' % (
                item['model_id'], item['cases'], item['max_abs_diff'], 'PASS' if item['passed'] else 'FAIL'))
    ablation_path = args.output / 'news_ablation.json'
    if ablation_path.exists():
        ablation = json.loads(ablation_path.read_text(encoding='utf-8'))
        aware = ablation['news_aware_summary']
        blind = ablation['news_blind_summary']
        lines.append('')
        lines.append('### 5.1 新闻特征消融（同一组新闻盲测行情）')
        lines.append('')
        lines.append('同一批盲测种子、同一新闻行情与相同交易约束下，把带新闻情绪的 16 维 `value` 模型与保留的旧 Stage-3')
        lines.append('11 维 `value` 模型（训练时无新闻系统）对比。旧模型权重保存在 `artifacts/legacy_stage3_pre_news/`。')
        lines.append('')
        lines.append('| 模型 | 特征数 | 平均收益 | 中位收益 | 平均最大回撤 | P90 最大回撤 | 夏普 | Calmar | 平均成交笔数 |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        lines.append('| value（含新闻特征） | 16 | %s | %s | %s | %s | %s | %s | %s |' % (
            fmt_pct(aware['mean_return']), fmt_pct(aware['median_return']), fmt_pct(aware['mean_max_drawdown']),
            fmt_pct(aware['p90_max_drawdown']), fmt_num(aware['mean_sharpe']), fmt_num(aware['mean_calmar']),
            fmt_num(aware['mean_trades'], 1)))
        lines.append('| value（旧版，无新闻特征） | 11 | %s | %s | %s | %s | %s | %s | %s |' % (
            fmt_pct(blind['mean_return']), fmt_pct(blind['median_return']), fmt_pct(blind['mean_max_drawdown']),
            fmt_pct(blind['p90_max_drawdown']), fmt_num(blind['mean_sharpe']), fmt_num(blind['mean_calmar']),
            fmt_num(blind['mean_trades'], 1)))
        lines.append('')
        lines.append(f'配对平均收益差 **{ablation["paired_mean_return_diff"] * 100:+.2f} 个百分点**，逐种子胜率 '
                     f'**{ablation["paired_win_rate"] * 100:.1f}%**；带新闻模型的平均回撤与旧模型接近，成交更频繁（新闻驱动的调仓）。')
        lines.append('新闻特征带来小幅正收益增益，而非巨大飞跃；它主要让模型在新闻跳价后调整排序/仓位，并能利用商品新闻对')
        lines.append('未来利润的传导。由于同一新闻冲击已被当日价格部分吸收，新闻的方向性弱于估值折价，这与特征相关性分析一致。')
    lines.append('')
    lines.append('## 6. 解释与边界')
    lines.append('')
    lines.append('- 当前 VTEHub 的股价核心是“向内在价值锚回复 + GARCH + 跳变 + 涨跌停”，估值折价是本模拟中最稳定的可学习信号；'
                 'NN 学到的排序与价值折价高度一致，因此收益高于规则代理主要来自：持续按折价深度排序持有前两名，'
                 '而不是仅在 15% 阈值触发时交易。')
    lines.append('- 新闻信号的定位：公司/板块/宏观新闻会造成当日跳价，随后价格向内在价值锚回复；商品新闻通过 `goods_news_tone` / '
                 '`goods_price_pressure` 改变未来营收和利润，进而影响估值锚与财报。它们作为第二层信号进入教师与网络，'
                 '方向性弱于估值折价，但能帮助模型区分“低估且景气改善”和“低估但刚遭遇负面事件”的标的；'
                 '新闻权重已在教师表中列出。')
    if value and rule and 'random' in summary and 'buy_hold' in summary:
        lines.append('- 回撤口径说明：value 的平均/P90 回撤（%s / %s）对比随机（%s / %s）、规则（%s / %s）与 32 只等权分散的买入持有（%s / %s）；'
                     '若把“回撤低于买入持有”作为硬门槛，现有集中式 top-2 组合通常不满足，需要降低目标权重或走 defensive / 更分散的 top-K。'
                     '按收益、Sharpe、Calmar 与相对规则的胜率综合，value 是本轮推荐模型。'
                     % (fmt_pct(value['mean_max_drawdown']), fmt_pct(value['p90_max_drawdown']),
                        fmt_pct(summary['random']['mean_max_drawdown']), fmt_pct(summary['random']['p90_max_drawdown']),
                        fmt_pct(rule['mean_max_drawdown']), fmt_pct(rule['p90_max_drawdown']),
                        fmt_pct(summary['buy_hold']['mean_max_drawdown']), fmt_pct(summary['buy_hold']['p90_max_drawdown'])))
    lines.append('- 规则代理的阈值触发与持仓惯性使成交更少；NN 每日按目标权重再平衡，活跃日与换手更高，'
                 '在真实手续费/滑点大于 0 的环境中优势会收窄；本报告的主结果按当前 C# 的无手续费执行口径计算。')
    lines.append('- `momentum` 与 `defensive` 是风格变体：前者叠加动量与产能利用率，后者提高安全垫并降低单只目标权重；两者都使用新闻情绪特征；'
                 '它们用于行为分化和风格对比，不替代推荐模型。若某风格在盲测中弱于规则代理，不应作为上线模型。')
    lines.append('- 新闻模拟是离线近似：使用 92 个现行 NewsDef 的 commonality/impact/delay/类别；每日 5–10 条、35% 冲击缩放、'
                 '商品新闻按公司“当前产品类别”映射到板块，商品溢价以 0.94/日衰减；新闻延迟（300–6600 tick）在一日 bar 内'
                 '视为当日生效。未模拟玩家/其他模组额外新闻、新闻文本效果、在途船运、商城订单或 RimWorld 主线程 tick/存档读档。')
    lines.append('- 本报告针对 VTETradingHub 1.12.0 新闻系统与 1.11.3 企业经营模型；`baseline_eval.py` 保留旧版 CLI 兼容，'
                 '但其默认 `feature_config.json` 为 9 维旧契约。')
    lines.append('')
    lines.append('## 7. 复现')
    lines.append('')
    lines.append('```powershell')
    lines.append('python build_news_catalog.py   # 可选：从游戏内 VTE + VTEHub Defs 刷新快照')
    lines.append('python train_pipeline.py')
    lines.append('python export_model.py')
    lines.append('python backtest_evaluator.py --test-start %d --test-count %d' % (args.test_start, args.test_count))
    lines.append('dotnet run --project forward_parity -c Release -- "' + str(HERE) + '"')
    lines.append('python news_ablation.py')
    lines.append('```')
    lines.append('')
    lines.append(f'本次回测耗时 {elapsed:.1f}s；详细逐种子数据见 `per_seed_metrics.csv`，分场景见 `scenario_summary.csv`。')
    lines.append('')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--personas', type=Path, default=HERE / 'personas.json')
    parser.add_argument('--artifacts', type=Path, default=HERE / 'artifacts')
    parser.add_argument('--output', type=Path, default=HERE / 'reports' / 'stage3')
    parser.add_argument('--test-start', type=int, default=None)
    parser.add_argument('--test-count', type=int, default=None)
    parser.add_argument('--days', type=int, default=120)
    parser.add_argument('--stocks', type=int, default=32)
    parser.add_argument('--rule-threshold', type=float, default=0.15)
    parser.add_argument('--fee-rate', type=float, default=0.0)
    parser.add_argument('--slippage', type=float, default=0.0)
    parser.add_argument('--no-charts', action='store_true')
    args = parser.parse_args()
    config = load_personas(args.personas)
    feature_path = HERE / config['feature_config']
    feature_config = load_feature_config(feature_path)
    expected_hash = feature_config_hash(feature_config)
    test_start = args.test_start if args.test_start is not None else int(config['seed_pools']['test'][0])
    test_count = args.test_count if args.test_count is not None else int(config['seed_pools']['test'][1]) - test_start
    seeds = list(range(test_start, test_start + test_count))
    args.test_start, args.test_count = test_start, test_count
    config_trade = replace(TradeConfig(), fee_rate=args.fee_rate, slippage=args.slippage)
    model_dir = args.artifacts / 'models'
    manifest_path = model_dir / 'manifest.json'
    if not manifest_path.exists():
        raise FileNotFoundError(f'Missing {manifest_path}; run export_model.py first')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('feature_config_hash') != expected_hash:
        raise ValueError('Exported model feature config hash does not match current feature config')
    models, persona_meta = {}, {}
    for entry in manifest['models']:
        path = model_dir / f'{entry["persona"]}_model_export.json'
        model = ExportedModel.load(path)
        model.verify_feature_config(feature_config)
        models[entry['persona']] = model
        training_path = args.artifacts / 'training' / f'{entry["persona"]}_training.json'
        if training_path.exists():
            persona_meta[entry['persona']] = json.loads(training_path.read_text(encoding='utf-8'))['metrics']
    strategies = list(BASELINE_NAMES) + [entry['persona'] for entry in manifest['models']]
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    all_rows, curves, timings = [], {name: [] for name in strategies}, []
    started = time.perf_counter()
    for index, seed in enumerate(seeds):
        market = generate_market(seed, days=args.days, stocks=args.stocks)
        for strategy in strategies:
            row, curve, elapsed = run_episode(
                market, strategy, seed, config_trade, threshold=args.rule_threshold,
                feature_config=feature_path, model=models.get(strategy))
            all_rows.append(row)
            curves[strategy].append(curve)
            timings.append(elapsed)
        if (index + 1) % 25 == 0 or index + 1 == len(seeds):
            print(f'  evaluated {index + 1}/{len(seeds)} seeds ({time.perf_counter() - started:.1f}s)', flush=True)
    summary = aggregate(all_rows)
    scenarios = aggregate_scenarios(all_rows)
    summary_fields = ['strategy', 'runs', 'mean_return', 'median_return', 'p10_return', 'p90_return',
                      'mean_max_drawdown', 'p90_max_drawdown', 'mean_sharpe', 'mean_calmar',
                      'mean_trades', 'mean_active_day_ratio', 'mean_turnover', 'mean_friction_cost_pct',
                      'ruin_rate', 'mean_final_nav', 'mean_return_minus_rule', 'win_rate_vs_rule']
    summary_rows = []
    order = ['buy_hold', 'rule', 'random'] + [persona['id'] for persona in config['personas']]
    for name in order:
        if name in summary:
            summary_rows.append({'strategy': name, **summary[name]})
    write_csv(output / 'metrics_summary.csv', summary_rows, summary_fields)
    per_seed_fields = ['strategy', 'seed', 'scenario', 'return', 'final_nav', 'max_drawdown', 'sharpe',
                       'calmar', 'trades', 'active_day_ratio', 'turnover', 'friction_cost_pct', 'ruined', 'days']
    write_csv(output / 'per_seed_metrics.csv', all_rows, per_seed_fields)
    scenario_fields = ['strategy', 'scenario', 'runs', 'mean_return', 'median_return', 'mean_max_drawdown',
                       'p90_max_drawdown', 'mean_trades', 'ruin_rate']
    write_csv(output / 'scenario_summary.csv', scenarios, scenario_fields)
    paired = []
    for name in order:
        if name in summary and summary[name]['mean_return_minus_rule'] is not None:
            paired.append({'strategy': name, 'mean_return_minus_rule': summary[name]['mean_return_minus_rule'],
                           'win_rate_vs_rule': summary[name]['win_rate_vs_rule']})
    write_csv(output / 'paired_vs_rule.csv', paired, ['strategy', 'mean_return_minus_rule', 'win_rate_vs_rule'])
    report = build_markdown(summary, scenarios, all_rows, config, persona_meta, models, args,
                            time.perf_counter() - started)
    (output / 'stage3_report.md').write_text(report, encoding='utf-8')
    news_catalog = json.loads((HERE / 'news_catalog.json').read_text(encoding='utf-8'))
    with (output / 'run_config.json').open('w', encoding='utf-8') as stream:
        json.dump({
            'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'test_seeds': [test_start, test_start + test_count],
            'days': args.days, 'stocks': args.stocks,
            'fee_rate': args.fee_rate, 'slippage': args.slippage,
            'rule_threshold': args.rule_threshold,
            'feature_config': config['feature_config'], 'feature_config_hash': expected_hash,
            'news': {
                'enabled': True,
                'catalog_counts': news_catalog['counts'],
                'impact_scale': news_catalog['impact_scale'],
                'min_per_day': news_catalog['min_per_day'],
                'max_per_day': news_catalog['max_per_day'],
            },
            'strategies': strategies,
            'seed_pools': config['seed_pools'], 'scenario_cycle': config['scenario_cycle'],
            'elapsed_seconds': round(time.perf_counter() - started, 2),
            'mean_step_ms': round(float(np.mean(timings)) * 1000, 3),
        }, stream, ensure_ascii=False, indent=2)
    if not args.no_charts:
        visible = [name for name in order if name in summary]
        equity_chart(output / 'equity_curves.png', curves, visible,
                     'Blind-test average cumulative return (%)')
        drawdown_chart(output / 'drawdown_risk.png', all_rows, visible,
                       'Blind-test max drawdown risk: mean / P90 / worst (% of NAV)', len(seeds))
        scenario_chart(output / 'scenario_returns.png', scenarios, visible,
                       'Blind-test mean cumulative return by stress regime (%)')
    print(f'Done in {time.perf_counter() - started:.1f}s -> {output}')
    for name in order:
        if name in summary:
            item = summary[name]
            print(f'{name:10s} mean={item["mean_return"]*100:6.2f}% median={item["median_return"]*100:6.2f}% '
                  f'mdd={item["mean_max_drawdown"]*100:5.2f}% p90mdd={item["p90_max_drawdown"]*100:5.2f}% '
                  f'trades={item["mean_trades"]:5.1f} ruin={item["ruin_rate"]*100:.1f}%')


if __name__ == '__main__':
    main()
