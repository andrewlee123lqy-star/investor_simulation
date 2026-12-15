# investor_simulation

VTETradingHub 的离线研究工具：复刻当前版游戏的企业经营 / 估值 / 价格生成模型，提供股票交易环境、基准策略、神经网络训练、跨端模型导出与多随机种子回测。

本仓库当前对应 **VTETradingHub 1.12.0 每日 5–10 条新闻系统 + 1.11.3 企业经营/估值模型**（RimWorld 1.7.5028）和**第三阶段**交付；旧的 Stage-2 v1 工具仍保留作参考。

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
```

## 文件结构

```text
market_sim.py            # 当前版企业经营/估值/价格模型 + CSV 回放
news_sim.py              # 每日 5–10 条新闻调度、四层事件与新闻特征
build_news_catalog.py    # 从 VTE/VTEHub NewsDef 生成 news_catalog.json
news_catalog.json        # 92 个现行新闻 Def 的轻量快照
news_ablation.py         # 新闻特征消融（同一新闻盲测行情）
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
- 模型 JSON 为 Stage-3 产物（`action_mode=continuous`，输出吸引力分数 + top-K 组合层，输入 16 维含 5 个新闻/商品压力特征）；第四阶段 C# `NeuralNetStrategy` 需要先把新闻事件转成同样的 5 个特征，再按导出契约实现排序/选股与目标仓位映射，并重新做存档和实机校验。
