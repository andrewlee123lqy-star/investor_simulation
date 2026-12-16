# investor_simulation

VTETradingHub 的离线研究工具：复刻当前版游戏的企业经营 / 估值 / 价格生成模型，提供股票交易环境、基准策略、神经网络训练、跨端模型导出与多随机种子回测。

本仓库当前对应 **VTETradingHub 1.13.0**（RimWorld 1.7.5028）：第三阶段新闻感知训练（30 个模型的基础）与**第四阶段 30 模型 / 5 大流派部署**；旧的 Stage-2 v1 工具仍保留作参考。

## 当前阶段（Stage 3）交付

- `market_sim.py`：按当前 `StockDynamics.cs` / `WorldResourceLedger.cs` 重写的高保真行情模拟器。
  - 季度主营商品、`SupplyCapacity = round(clamp(1200/ReferencePrice,1,200))`
  - 期初库存 `2 × SupplyCapacity`、每日限量补货至 `5 × SupplyCapacity`
  - 需求抽签（0.35 / 0.8 / 1.4）、高于产能的库存才可出售、加权平均库存成本、固定成本
  - 季末余货写销、季度财报/惊喜度、平滑利润、内在价值锚、GARCH(1,1)、跳跃与涨跌停
  - 五类场景：`normal` / `high_vol` / `supply_shock` / `capacity_bottleneck` / `trend`（按 `seed % 5` 自动轮换）
  - 支持读取游戏导出的 investor CSV（schema v1/v2）；v2 的 `inventory_days`、`capacity_utilization` 可回放
- `news_sim.py` + `news_catalog.json`：按 VTETradingHub 1.12.0 的新闻调度与 92 个现行 NewsDef 生成每日 5–10 条事件（31 公司、6 板块、8 宏观、47 商品；按 commonality 加权、日内不重复、35% 冲击缩放）。
  - 公司/板块/宏观新闻直接跳价；商品新闻改写产品价格溢价（0.94/日衰减）并通过未来营收/利润传导到估值锚。
  - 当日 bar 开始时生成新闻，收盘前生效；特征只观察已发生事件，不使用未来新闻。
- `trading_env.py`：Gym 风格账户/风控/撮合环境；当前 v3 的 16 维特征管线（`feature_config_v3.json` = v2 的 11 维 + 5 个新闻/商品压力特征）。
- `baselines.py` + `baseline_eval.py`：买入持有、Rule 15%、随机交易基准。
- `train_pipeline.py`：三套风格的监督行为克隆 / 蒸馏训练（训练/验证种子隔离、早停、Adam、零账户通道处理）。
- `export_model.py`：导出 `artifacts/models/*_model_export.json`、`artifacts/forward_vectors.json`、manifest。
- `forward_parity/`：C# float32 独立前向实现与 Python 输出一致性校验（容差 `1e-5`）。
- `backtest_evaluator.py`：同行情、同风控、同资金的多随机种子盲测，输出总表、逐种子 CSV、分场景 CSV、配对比较和 Pillow 图表。
- `news_ablation.py`：在相同新闻盲测行情下，对比含新闻特征的 16 维新 `value` 模型与保留的旧 11 维无新闻 `value` 模型（`artifacts/legacy_stage3_pre_news/`）。
- `validate.py`：当前模型不变量、边界条件、1000 种子压力与吞吐验证。

### 盲测结果（300 个盲测种子，3000–3299，120 天，32 家公司）

| 策略 | 平均收益 | 中位收益 | 平均最大回撤 | P90 最大回撤 | 夏普 | Calmar | 平均成交笔数 | 破产率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Buy & Hold | -9.19% | -9.92% | 12.01% | 17.88% | -1.69 | -0.65 | 18.1 | 0% |
| Rule 15% | 17.34% | 9.33% | 18.79% | 40.13% | 0.41 | 1.55 | 18.6 | 0% |
| Random | -12.43% | -16.27% | 22.40% | 35.26% | -1.04 | -0.32 | 1317.3 | 0% |
| **NN Value（推荐）** | **34.36%** | **22.62%** | 17.35% | 34.36% | 0.86 | 2.93 | 136.5 | 0% |
| NN Momentum | 33.92% | 21.03% | 17.78% | 34.36% | 0.84 | 2.88 | 134.4 | 0% |
| NN Defensive | 22.67% | 14.01% | 11.58% | 27.43% | 0.84 | 3.07 | 79.8 | 0% |

- 推荐 `value`：平均收益比规则代理高 17.02 个百分点，逐种子胜率 74.3%；Sharpe/Calmar 均优于全部基准。
- **回撤限制**：`value` 的回撤低于随机与规则，但高于 32 只等权分散的 Buy & Hold；若把“回撤低于买入持有”作为硬门槛，需要降低目标仓位或采用更分散的 top-K。详见报告第 6 节。
- 三套模型验证 MSE 约 `1e-6–2e-6`、R²≈1（教师为透明排序规则）；盲测未参与训练、早停或选型。
- **新闻特征消融**（同一新闻盲测行情）：带新闻 `value` 34.36% vs 旧无新闻 `value` 32.94%，配对平均差 **+1.42 个百分点**，逐种子胜率 48.7%；回撤/夏普基本持平，成交从 99.9 增至 136.5。新闻特征带来小幅正增益而非巨大飞跃。
- C# 前向对齐：3 个模型 × 6 个测试向量，`overall max_abs_diff = 1.192e-07`，PASS。
- `validate.py --seeds 1000`：模型不变量 PASS；1000 个压力 episode / 120,000 步通过（含新闻生成与断言的 1,705 步/秒）；预计算行情基准 11,934 步/秒。
- 完整报告：[`reports/stage3/stage3_report.md`](reports/stage3/stage3_report.md)
- 图表：`reports/stage3/equity_curves.png`、`drawdown_risk.png`、`scenario_returns.png`

> 说明：当前 C# `TradeExecutor` 无手续费与滑点，主结果按 `fee_rate=0, slippage=0` 计算；若加入真实摩擦，高频再平衡的 NN 优势会收窄。`market_sim.py` 是按当前版 C# 规则重写的离线近似，**不是 C# tick 级数值对齐**；上线前仍需第四阶段实机验证。
>
> 本版 `value` 的账户特征 `cash_weight` / `position_weight` 保留在 16 维契约中，但第一层对应权重为 0；组合约束由环境/`TradeExecutor` 的 40% 单股上限与 10% 现金底线执行。网络输出为连续吸引力分数，组合层按 `top_k` 排序选股并设置目标权重；这是第四阶段 C# 推理需要对齐的映射。

## 第四阶段（Stage 4）：30 模型 / 5 大流派部署

按“生态与体验上限 10–50 个、按风格分组”的建议，在 Stage-3 的 16 维新闻感知特征上训练并部署 **30 个风格不同的模型**，每个模型独立 20,000 银账户，另有 3 个规则基准对照（合计 33 个 AI 投资者）。模型已复制到 VTETradingHub 的 `Models/` 并由 C# `NeuralNetStrategy` 在游戏内做前向与组合层调仓。

| 流派 | 模型数 | 代表变体 | 盲测平均收益 | 平均最大回撤 | 平均成交 | 对规则胜率 |
|---|---:|---|---:|---:|---:|---:|
| 稳健价值派 | 6 | 核心价值、深度折价、质量价值、新闻价值、低换手价值、商品周期价值 | **33.15%** | 17.15% | 135 | 71.1% |
| 趋势动量派 | 6 | 景气动量、短线动量、中长趋势、突破动能、波动动量、新闻动量 | 28.28% | 16.49% | 180 | 67.5% |
| 保守留现派 | 6 | 保守价值、高现金、低波动、新闻避险、深价值保守、极端留现 | 17.27% | **9.34%** | 60 | 47.7% |
| 高频活跃派 | 6 | 短线反转、短线动量、新闻快反、板块轮动、商品波段、宏观择时 | 24.05% | 15.26% | **284** | 62.0% |
| 新闻事件派 | 6 | 事件驱动、商品景气、公司事件、板块轮动、宏观风险、逆向新闻 | 27.83% | 15.22% | 213 | 66.9% |

- 盲测：300 个种子（3000–3299）、120 天、32 家公司、零手续费/滑点；同场 Rule 15% 为 17.34%、买入持有 -9.19%。30/30 模型平均收益为正，27/30 高于规则基准；保守派整体收益低于规则是风格代价，但回撤显著更低（9.34% vs 18.79%）。
- 验证集选出的推荐模型：**价值03·质量价值**（`value-03`）盲测平均收益 **33.76%**、平均回撤 18.05%、Sharpe 0.85、Calmar 2.71；盲测收益最高为 `value-01`（34.36%），风险调整最佳为 `defensive-02`（Calmar 3.25）。推荐模型未用盲测挑选。
- 风格差异来自教师权重、选股数 `top_k`、目标仓位、分数阈值与死区，而不是 30 份重复权重；全部模型共享 16 维特征与同一套风控/结算。
- 完整报告：[`reports/stage4/stage4_report.md`](reports/stage4/stage4_report.md)（30 模型明细、风格汇总、基准与风格平均净值图）；逐模型 CSV 在 `reports/stage4/model_summary.csv`。

### C# 游戏内验证（VTETradingHub 1.13.0）

- 游戏内加载 `loaded=30 valid=30 styles=5`；创建 **33 个账户**（30 模型 + 3 规则），每模型独立净值 20,000。
- C# 组装的 16 维特征与 Python 最大差 **2.8e-8**；30 个模型分数最大差 **1.19e-7**；30/30 模型选股集合与 Python 一致；独立 C# float32 前向对齐 `overall max_abs_diff = 1.192e-7`。
- 30 模型 × 32 只股票的 960 次前向共 **4.0 ms**；30 个模型 `PrepareDay` 4.1 ms；33 个账户完整 `SettleDay` 约 **10.8 ms**。
- 缺失/损坏模型自动降级规则策略（移除 `value-01` 文件时仍创建 30 个账户、有效 29 个并正常结算）；存档读档保留 33 个账户、30 个模型绑定/风格/成交/净值。
- 游戏内细节、部署文件与验证记录见 [VTETradingHub README](https://github.com/andrewlee123lqy-star/VTETradingHub) 的「第四阶段」与「1.13.0 验证记录」。

## 复现

Python 依赖：`numpy`、`Pillow`（`pip install -r requirements.txt`）。C# 前向校验需要 .NET 10 SDK。

```powershell
# 0) 可选：从游戏内 VTE + VTETradingHub 现行 NewsDef 重新生成新闻快照
python build_news_catalog.py

# 1) 模型与特征不变量 / 压力 / 吞吐验证
python validate.py --seeds 1000

# 2) 训练三套风格（训练 1000–1199，验证 2000–2049）
python train_pipeline.py

# 3) 导出 JSON 模型与 C# 前向测试向量
python export_model.py

# 4) 独立 C# float32 前向对齐
dotnet run --project forward_parity -c Release -- .

# 5) 盲测 3000–3299；产出报告、CSV 和图表
python backtest_evaluator.py --test-start 3000 --test-count 300

# 6) 同一盲测行情下的新闻特征消融（使用 artifacts/legacy_stage3_pre_news/）
python news_ablation.py

# 7) 第四阶段：生成/训练/导出 30 个模型，并在 300 盲测种子上分组评估
python build_deployment_personas.py
python train_pipeline.py --personas deployment_personas.json --artifacts artifacts/stage4
python export_model.py --personas deployment_personas.json --artifacts artifacts/stage4
dotnet run --project forward_parity -c Release -- . artifacts/stage4
python stage4_evaluate.py --test-start 3000 --test-count 300
```

## 文件结构

```text
market_sim.py            # 当前版企业经营/估值/价格模型 + CSV 回放
news_sim.py              # 每日 5–10 条新闻调度、四层事件与新闻特征
build_news_catalog.py    # 从 VTE/VTEHub NewsDef 生成 news_catalog.json
news_catalog.json        # 92 个现行新闻 Def 的轻量快照
news_ablation.py         # 新闻特征消融（同一新闻盲测行情）
deployment_personas.json # 30 个 Stage-4 模型的风格/权重/组合配置
build_deployment_personas.py # 生成 deployment_personas.json
stage4_evaluate.py       # 30 模型分组盲测与 Stage-4 报告/图表
trading_env.py           # 账户、撮合、风控、特征与奖励
feature_config.json      # Stage-2 v1 的 9 维旧契约
feature_config_v2.json   # 旧版 11 维契约（含库存天数与补货利用率）
feature_config_v3.json   # 当前 16 维契约（v2 + 5 个新闻/商品压力特征）
baselines.py             # 买持 / 规则 / 随机
baseline_eval.py         # 旧基准 CLI（仍可用）
personas.json            # 三套风格、种子池、教师权重、训练超参
train_pipeline.py        # 离线训练
export_model.py          # 模型 JSON 导出
model_runtime.py         # Python 推理与组合层
forward_parity/          # C# float32 前向对齐工程
backtest_evaluator.py    # 多维回测、报告与图表
validate.py              # 当前模型验证
artifacts/               # 训练检查点、导出模型、测试向量
artifacts/legacy_stage3_pre_news/  # 训练时无新闻系统的旧 value 模型（消融对照）
reports/stage3/          # 盲测报告、CSV、图表
artifacts/stage4/        # 30 个模型检查点、导出、manifest、前向测试向量
reports/stage4/          # 30 模型分组报告、CSV、风格平均净值图
legacy/                  # 旧 Stage-2 C# 公式校验历史文件
```

## 第二阶段兼容

- `baseline_eval.py --feature-config feature_config_v3.json` 可在更新后的模拟器上运行基准 CLI。
- `load_history()` 仍可读取游戏导出的 investor CSV v1/v2；历史 CSV 不包含 `inventory_baseline` / `reported_profit_change`，这两个特征在回放中会按缺失值处理（v2 的库存天数与利用率可用）。
- 旧的 `FormulaCheck.cs` 对应 1.10.0 的 `StockDynamics` 旧公式，已移至 `legacy/`；当前 1.11.3 的跨端检查是 `forward_parity/`。

## 已知边界

- 模拟器不是 VTE 游戏进程的逐 tick 复刻：新闻系统已进入模拟，但新闻模拟是离线近似（92 个现行 Def 的 commonality/impact/类别；产品类别映射到板块；商品溢价 0.94/日衰减；300–6600 tick 延迟视为当日生效）；未模拟玩家/其他模组额外新闻、玩家订单/商城对库存的冲击、船运在途与存档读写。
- 数据种子池每个场景各占约 1/5；压力场景由 `market_sim.py` 显式注入，用于鲁棒性比较，不等同于真实 DLC/事件序列。
- 当前训练是监督行为克隆（PRD 允许的“监督预训练”路径），没有做 PPO/策略梯度微调，也没有做多折交叉验证或超参搜索。
- 模型 JSON 为 Stage-3/4 产物（`action_mode=continuous`，输出吸引力分数 + top-K 组合层，输入 16 维含 5 个新闻/商品压力特征）；VTETradingHub 1.13.0 的 C# `NeuralNetStrategy` 已实现特征组装、排序/选股与目标仓位映射、存档及降级，并通过合成行情、快速存档读档与单次结算验证。
- 第四阶段游戏内验证使用合成行情、快速存档读档和单次结算；尚未做连续多个游戏日/多个存档的完整实机长跑。游戏内商品新闻按公司当前主营商品判定、商品溢价取 VTE 实时 `PriceFor/ReferencePrice-1`，与离线训练的产品类别近似存在映射差异；30 个模型共享特征与训练框架，不是 30 套独立数据源。
