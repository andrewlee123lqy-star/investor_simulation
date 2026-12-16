"""Build deployment_personas.json: 30 Stage-4 models in 5 style groups.

Each style group has six variants with different teacher weights, selection
thresholds, position counts and target weights. The variants are deliberately
differentiated in turnover/risk posture while sharing the 16-dim v3 features.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

STYLES = [
    {"id": "value", "label": "稳健价值派", "label_en": "Value", "description": "估值锚与盈利/景气，分批吸纳，换手中低。"},
    {"id": "momentum", "label": "趋势动量派", "label_en": "Momentum", "description": "近期涨跌与波动、产能和新闻景气，顺势进攻。"},
    {"id": "defensive", "label": "保守留现派", "label_en": "Defensive", "description": "高现金垫、低波动、规避负面公司事件。"},
    {"id": "active", "label": "高频活跃派", "label_en": "Active", "description": "对小信号和新闻快反，低阈值、多标的、高换手。"},
    {"id": "event", "label": "新闻事件派", "label_en": "Event", "description": "围绕公司/板块/宏观/商品事件与景气周期交易。"},
]

STYLE_BY_ID = {item['id']: item for item in STYLES}


def news(goods=0.15, company=0.05, sector=0.05, macro=0.12, pressure=0.0):
    result = {}
    for key, value in (('company_news_tone', company), ('sector_news_tone', sector),
                       ('macro_news_tone', macro), ('goods_news_tone', goods),
                       ('goods_price_pressure', pressure)):
        if value:
            result[key] = value
    return result


def make(style, number, variant, weights, intercept, top_k, target_weight, threshold, deadzone=0.05, description=''):
    style_info = STYLE_BY_ID[style]
    prefix = {'value': '价值', 'momentum': '动量', 'defensive': '保守', 'active': '活跃', 'event': '事件'}[style]
    return {
        'id': f'{style}-{number:02d}',
        'name': f'{prefix}{number:02d}·{variant}',
        'display_name': f'{prefix}{number:02d}·{variant}',
        'variant': variant,
        'style_id': style,
        'style_label': style_info['label'],
        'style_label_en': style_info['label_en'],
        'description': description or style_info['description'],
        'teacher': {'weights': weights, 'intercept': intercept},
        'portfolio': {'top_k': top_k, 'target_weight': target_weight,
                      'score_threshold': threshold, 'deadzone': deadzone},
    }


PERSONAS = [
    # ---- 稳健价值派 ----
    make('value', 1, '核心价值',
         {'valuation_gap': -1.0, 'capacity_utilization': 0.05, **news(0.20, 0.10, 0.10, 0.15, 0.03)}, -0.06, 2, 0.40, 0.50),
    make('value', 2, '深度折价',
         {'valuation_gap': -1.25, 'capacity_utilization': 0.04, **news(0.18, 0.08, 0.08, 0.12)}, -0.10, 2, 0.38, 0.50),
    make('value', 3, '质量价值',
         {'valuation_gap': -1.0, 'capacity_utilization': 0.15, 'inventory_days': -0.04,
          **news(0.18, 0.06, 0.08, 0.12)}, -0.06, 2, 0.40, 0.50),
    make('value', 4, '新闻价值',
         {'valuation_gap': -0.90, 'capacity_utilization': 0.04, **news(0.25, 0.18, 0.15, 0.18, 0.04)}, -0.06, 2, 0.40, 0.50),
    make('value', 5, '低换手价值',
         {'valuation_gap': -1.05, 'capacity_utilization': 0.06, **news(0.12, 0.05, 0.05, 0.10)}, -0.07, 2, 0.40, 0.58, 0.08,
         description='更严格的入选分数与更宽死区，减少无效调仓。'),
    make('value', 6, '商品周期价值',
         {'valuation_gap': -1.0, 'capacity_utilization': 0.06, **news(0.28, 0.05, 0.05, 0.15, 0.07)}, -0.06, 2, 0.40, 0.50),
    # ---- 趋势动量派 ----
    make('momentum', 1, '景气动量',
         {'valuation_gap': -0.95, 'capacity_utilization': 0.08, 'return_3d': 0.25, 'return_7d': 0.10,
          **news(0.20, 0.10, 0.10, 0.15)}, -0.06, 2, 0.40, 0.50),
    make('momentum', 2, '短线动量',
         {'valuation_gap': -0.75, 'capacity_utilization': 0.08, 'return_1d': 0.25, 'return_3d': 0.55, 'return_7d': 0.15,
          **news(0.15, 0.05, 0.05, 0.12)}, -0.04, 3, 0.28, 0.48),
    make('momentum', 3, '中长趋势',
         {'valuation_gap': -0.90, 'capacity_utilization': 0.10, 'return_3d': 0.15, 'return_7d': 0.45,
          **news(0.20, 0.05, 0.12, 0.15)}, -0.06, 2, 0.40, 0.50),
    make('momentum', 4, '突破动能',
         {'valuation_gap': -0.80, 'capacity_utilization': 0.15, 'inventory_days': -0.05,
          'return_3d': 0.35, 'return_7d': 0.20, **news(0.18, 0.05, 0.08, 0.12)}, -0.04, 3, 0.28, 0.48),
    make('momentum', 5, '波动动量',
         {'valuation_gap': -0.80, 'capacity_utilization': 0.08, 'return_3d': 0.30, 'return_7d': 0.15,
          'volatility': 0.15, **news(0.18, 0.08, 0.05, 0.10)}, -0.04, 3, 0.28, 0.48),
    make('momentum', 6, '新闻动量',
         {'valuation_gap': -0.80, 'return_3d': 0.20, 'return_7d': 0.10,
          **news(0.25, 0.18, 0.18, 0.18)}, -0.04, 3, 0.28, 0.48),
    # ---- 保守留现派 ----
    make('defensive', 1, '保守价值',
         {'valuation_gap': -1.0, 'capacity_utilization': 0.04, 'volatility': -0.5,
          **news(0.20, 0.05, 0.05, 0.20)}, -0.15, 2, 0.35, 0.50),
    make('defensive', 2, '高现金',
         {'valuation_gap': -1.0, 'capacity_utilization': 0.04, 'volatility': -0.5,
          **news(0.18, 0.05, 0.04, 0.18)}, -0.18, 2, 0.30, 0.50),
    make('defensive', 3, '低波动',
         {'valuation_gap': -1.0, 'capacity_utilization': 0.03, 'volatility': -0.80,
          **news(0.15, 0.08, 0.0, 0.20)}, -0.16, 2, 0.32, 0.50),
    make('defensive', 4, '新闻避险',
         {'valuation_gap': -1.0, 'capacity_utilization': 0.03, 'volatility': -0.40,
          **news(0.15, -0.15, -0.08, 0.25)}, -0.16, 2, 0.32, 0.50,
         description='负面公司/板块新闻直接降低评分，高宏观风险时进一步留现。'),
    make('defensive', 5, '深价值保守',
         {'valuation_gap': -1.30, 'capacity_utilization': 0.04, 'volatility': -0.30,
          **news(0.12, -0.05, 0.0, 0.15)}, -0.20, 2, 0.30, 0.50,
         description='只在极深折价且无负面新闻时出手。'),
    make('defensive', 6, '极端留现',
         {'valuation_gap': -1.10, 'capacity_utilization': 0.03, 'volatility': -0.60,
          **news(0.10, -0.10, 0.0, 0.25)}, -0.28, 1, 0.30, 0.50,
         description='单标的最多30%仓位，极高现金保留，熊市抗跌、牛市跑得慢。'),
    # ---- 高频活跃派 ----
    make('active', 1, '短线反转',
         {'valuation_gap': -0.60, 'return_1d': -0.30, 'return_3d': -0.25, 'return_7d': -0.10,
          **news(0.10, 0.10, 0.05, 0.05)}, -0.02, 4, 0.22, 0.46,
         description='小信号即调仓，偏好短期回落与价值修复，换手高。'),
    make('active', 2, '短线动量',
         {'valuation_gap': -0.70, 'return_1d': 0.30, 'return_3d': 0.40, 'return_7d': 0.10,
          **news(0.15, 0.10, 0.10, 0.10)}, -0.02, 3, 0.28, 0.47,
         description='短周期收益动量，3只分散，频繁轮动。'),
    make('active', 3, '新闻快反',
         {'valuation_gap': -0.50, 'capacity_utilization': 0.05, 'return_1d': -0.15,
          **news(0.25, 0.22, 0.20, 0.20, 0.03)}, -0.02, 3, 0.28, 0.46,
         description='当日新闻冲击后快速调仓，波动与换手最高之一。'),
    make('active', 4, '板块轮动',
         {'valuation_gap': -0.70, 'capacity_utilization': 0.08, 'return_3d': 0.15,
          **news(0.25, 0.05, 0.32, 0.20)}, -0.02, 4, 0.22, 0.46,
         description='围绕板块新闻与相对估值做4标的轮动。'),
    make('active', 5, '商品波段',
         {'valuation_gap': -0.70, 'capacity_utilization': 0.10,
          **news(0.35, 0.05, 0.10, 0.20, 0.05)}, -0.03, 4, 0.22, 0.46,
         description='商品新闻与库存周期驱动，4只、低单票仓位。'),
    make('active', 6, '宏观择时',
         {'valuation_gap': -0.60, 'return_3d': 0.10,
          **news(0.15, 0.05, 0.20, 0.38)}, -0.02, 3, 0.28, 0.46,
         description='宏观新闻决定风险开合，叠加板块与价值。'),
    # ---- 新闻事件派 ----
    make('event', 1, '事件驱动',
         {'valuation_gap': -0.70, **news(0.20, 0.30, 0.15, 0.15)}, -0.04, 3, 0.28, 0.48),
    make('event', 2, '商品景气',
         {'valuation_gap': -0.80, 'capacity_utilization': 0.12,
          **news(0.35, 0.05, 0.05, 0.15, 0.08)}, -0.04, 3, 0.28, 0.48),
    make('event', 3, '公司事件',
         {'valuation_gap': -0.70, **news(0.10, 0.35, 0.10, 0.10)}, -0.03, 3, 0.28, 0.47),
    make('event', 4, '板块轮动',
         {'valuation_gap': -0.70, 'capacity_utilization': 0.10,
          **news(0.15, 0.05, 0.35, 0.15)}, -0.04, 3, 0.28, 0.48),
    make('event', 5, '宏观风险',
         {'valuation_gap': -0.80, **news(0.10, -0.05, 0.15, 0.40)}, -0.03, 3, 0.28, 0.47),
    make('event', 6, '逆向新闻',
         {'valuation_gap': -0.90, **news(0.25, -0.20, -0.10, 0.15)}, -0.05, 2, 0.35, 0.50,
         description='对过热公司/板块新闻反向，商品景气正向。'),
]

CONFIG = {
    'schema_version': 1,
    'stage': 4,
    'recommended': 'value-03',
    'feature_config': 'feature_config_v3.json',
    'architecture': [16, 16, 8, 1],
    'hidden_activations': ['tanh', 'tanh'],
    'output_activation': 'sigmoid',
    'teacher_temperature': 8.0,
    'zero_channels': [7, 8],
    'zero_channel_reason': 'cash_weight/position_weight are kept in the feature contract but excluded from the per-stock attractiveness score; portfolio/risk limits are enforced by TradeExecutor.',
    'seed_pools': {
        'train': [1000, 1200],
        'validation': [2000, 2050],
        'test': [3000, 3300],
    },
    'scenario_cycle': ['normal', 'high_vol', 'supply_shock', 'capacity_bottleneck', 'trend'],
    'training': {
        'epochs': 40,
        'batch_size': 4096,
        'learning_rate': 0.002,
        'weight_decay': 0.0001,
        'patience': 7,
        'seed': 20261216,
    },
    'styles': STYLES,
    'personas': PERSONAS,
}


def main():
    if len(PERSONAS) != 30:
        raise SystemExit(f'expected 30 personas, got {len(PERSONAS)}')
    ids = [p['id'] for p in PERSONAS]
    if len(set(ids)) != len(ids):
        raise SystemExit('duplicate persona ids')
    for persona in PERSONAS:
        weights = persona['teacher']['weights']
        top_k = persona['portfolio']['top_k']
        target = persona['portfolio']['target_weight']
        if top_k * target > 0.90 + 1e-9:
            raise SystemExit(f'{persona["id"]}: top_k*target_weight > 0.90')
        if not 0 < persona['portfolio']['score_threshold'] <= 1:
            raise SystemExit(f'{persona["id"]}: bad threshold')
        for name in weights:
            if name not in {f['name'] for f in json.loads((HERE / 'feature_config_v3.json').read_text(encoding='utf-8'))['features']}:
                raise SystemExit(f'{persona["id"]}: unknown feature {name}')
    out = HERE / 'deployment_personas.json'
    out.write_text(json.dumps(CONFIG, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'wrote {out}: {len(PERSONAS)} personas across {len(STYLES)} styles')


if __name__ == '__main__':
    main()
