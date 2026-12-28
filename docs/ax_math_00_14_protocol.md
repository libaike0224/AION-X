# AX-MATH-00.14 协议 —— 自适应预算触发式审计：ABP-0.1（CTAA-0.3 = CTAA-0.2 + 干净父边认证的预算扩张）

状态：预注册（阈值与判据在跑 dev / holdout 种子之前冻结；设计探索只用了 canon 3 个种子 101/201/301，见 §6；dev 26 个与 holdout 12 个种子冻结前从未运行）
上游：`docs/ax_math_00_13_report.md`（00.13：RCS-0.1 B=2 装进流式闭环 → 干预 16→4、总步数 14800→12400、P1/P2 无损，但 **P3 新拓扑 G3 退化**：dev 均值 0.9648 / 完美 9/27、holdout 0.9578 / 4/13；根因是 RCS 覆盖项绑定「干净且列空白」先验，G3 的缺失父节点是链上内部列 3/4，且被动统计量不可识别）

## 1. 问题

00.13 的负结果：固定预算 B=2 的 RCS 选题在 H8 同拓扑（P1）够用，但在 G3 新拓扑（P3）上「探测沉默」（选中的源列审下去没有翻出混杂目标 T_high 的干净父边）时**不会加钱**。00.14 问：

> 让预算**按探测结果自适应**——门开后先按 00.13 花 2 条；若混杂目标仍没有「来自干净源列的已接受父边」（探测沉默）就扩张为补审剩余全部干净源列——能否在 G3 上恢复无损，同时 H8 仍只花 2 条、P2 仍 0 干预、总成本仍显著低于全审计？

## 2. 机制 ABP-0.1（`aionx/primitives/adaptive_budget.py::adapt_triggered_adaptive`）

1. 与 CTAA-0.1 / CTAA-0.2 完全相同的门与被动路径：暖启动 EBCE 在 16 条窗口拟合 → 残差自相关 `max_i ac_i ≥ 0.15` 才走干预；门关 → 追加 8 条被动回合拟合（不变，`stage="passive"`）；
2. 门开 → **第一轮**：用 RCS-0.1（`edge_margins` → `risk_coverage_scores` → `select_probes(score, B0=2)`）选 top-2 源列 `picks_round1`，只对这 2 列的干预回合 `audit_edges(threshold=10.0)`；
3. **停止判据（干净父边认证）**：`high_ac_clean_parents_ok(S1, ac, ac_tau=0.2, hi_threshold=0.15)`：对 `T_high = {i : ac_i ≥ 0.15}` 里**每个**目标 i，S1 中是否已有至少一条 `j ≠ i` 且 `ac_j < 0.2`（干净源列）的被接受交叉父边 `j→i`：
   - 是 → `stage="round1"`：判定混杂偏差已解除 → **停**（与 00.13 的 B=2 完全相同的 2 条干预，H8 保持便宜）；
   - 否 → `stage="expanded"`：把**剩余全部干净源列**（`ac_j < 0.2` 且不在 `picks_round1` 里的列）`picks_expanded` 补审，`S_final[:, :, j] = S2[:, :, j]`（两轮审计列取第二轮结果，其余列保留 S1）；
4. 用窗口被动数据 `refit_with_structure` 闭式重估权重；自环仍不动；`picks = picks_round1 + picks_expanded`，`n_intervention = len(picks)`，`used="intervention"`；
5. 常数：`B0=2`、`AC_TAU=0.2`、`COV_BONUS=2.0`、`TEMP=10.0`、`AUDIT_THRESHOLD=10.0`、`AC_THRESHOLD=0.15`、检测器 00.11 原样（`ALPHA=0.02`、`LOG_THRESHOLD=0.8`）；
6. 只吃被动窗口 + 学习器输出（S、边余量、残差自相关 ac），不接触真值 / 潜变量 / 环境参数。
7. 辅助函数（返回 dict 里公开，便于审计）：`high_ac_targets`、`high_ac_clean_parents_ok`、`count_high_ac_additions`（被审计 0→1 新增且目标 ∈ T_high 的交叉边数，仅诊断，不参与决策）、`stage`、`picks_round1`、`picks_expanded`、`certified_round1`。

## 3. 基准与数据划分（`experiments/ax_math_00_14_adaptive_budget.py`）

环境与 00.10–00.13 完全相同：`aionx/envs/switching_confounded.py`，D=8、lags=1、三阶段 P1（H8：6←5、7←5，ρ=0.7）→ P2（去混杂：6←4、7←4，ρ=0）→ P3（G3：6←3、7←4，ρ=0.7）；噪声 σ=0.1、回合长 200、窗口 16、追加 8、干预种子流式 `1500+100·pi+j`、边界臂 `500+100·pi+j`、检测器监测 16 条/阶段（`seed+3000+100·pi`）、流池 48 条/切换阶段。臂、常数、种子集全部与 00.13 相同的「流式/边界」结构。

- **三套种子**（显式生成，无 range 端点歧义）：`canon`（`(101, 201, 301)`，设计集）/ `dev`（`40001 + 100*i, i=0..25` → 26 个：40001, 40101, …, 42501）/ `holdout`（`50001 + 1000*i, i=0..11` → 12 个：50001, 51001, …, 61001，**协议冻结前从未运行**）。与 00.11–00.13 已用种子集（101..301、3001..14001、10001..12601、20001..32001）完全不重叠。
- **七条臂**（每种子跑全部七臂）：

| 臂 | 检测 | 门开后审计 | 预算 |
|---|---|---|---|
| `NO_ADAPT` | 无 | 无（结构停在 P1 适配结果） | 0 |
| `ORACLE_CTAA` | 边界已知 | 全节点 | 8 |
| `STREAM_CTAA` | OCD-0.1 流式 | 全节点（00.11 基准） | 8 |
| `ORACLE_RCS_B2` | 边界已知 | RCS-0.1 固定 | 2 |
| `STREAM_RCS_B2` | OCD-0.1 流式 | RCS-0.1 固定（00.13 主臂） | 2 |
| `ORACLE_ABP` | 边界已知 | ABP-0.1 自适应 | 2 起（扩张时 = 2 + 剩余干净列数） |
| `STREAM_ABP`（**主臂**） | OCD-0.1 流式 | ABP-0.1 自适应 | 2 起 |

- **诊断（预注册为非假设的探索指标）**：`stage_trace`：在 P1/P3 流式窗口上用 STREAM_ABP 同窗口/同暖启动结构独立复算第一轮（ac、picks_round1、第一轮前后 T_high 各目标的干净父边、`certified_round1`、`additions_high_ac`、`f1_after_round1`、`passive_f1`），用于解释「为什么停/为什么扩」。

## 4. 预注册假设（H14；只对 dev / holdout 判定，canon 仅作设计参考）

- **H14a（P1 保持便宜且与 00.13 的 B=2 逐位等价）**：
  1. 每种子 `STREAM_ABP` 的 P1 F1 与 `STREAM_RCS_B2` 的 P1 F1 逐位相等（`abs diff < 1e-12`）；且若 `stage=="round1"` 则 `n_intervention==2` 且 `picks==picks_round1`、`picks_expanded==[]`；
  2. P1 扩张率（`stage=="expanded"` 的种子占比）dev ≤ 0.20 且 holdout ≤ 0.20；P1 平均干预 ≤ 2.5。
- **H14b（P3 新拓扑 G3 恢复）**：`STREAM_ABP` 在 P3 上 F1=1.000 的种子数 dev ≥ 24/26 且 holdout ≥ 11/12；均值 F1 dev ≥ 0.995 且 holdout ≥ 0.995；dev/holdout 均值相对 `STREAM_RCS_B2` 提升 ≥ +0.02；P3 扩张率（`stage=="expanded"` 或门关但 P3 结构仍为 1.0 的种子不计）≥ 0.80（确实靠扩张恢复）。
- **H14c（成本）**：dev 与 holdout 上，`STREAM_ABP` 每种子干预回合数均值满足 `4 ≤ mean ≤ 10`（vs `STREAM_CTAA` 16 → 至少省 37.5%）；总步数均值满足 `12400 < mean ≤ 13800`（严格多于 00.13 的 B=2 的 12400，说明扩张确实多花了钱；且 ≤ 13800，比 `STREAM_CTAA` 14800 省 ≥ 6.7%）。
- **H14d（P2 保持）**：dev 与 holdout 上 P2 完美率 ≥ 24/26 与 ≥ 11/12；P2 门开率（`fired=True` 的种子占比）在 dev+holdout 合计 ≤ 0.05；且 `STREAM_ABP` 的 P2 逐种子 F1 与 `STREAM_RCS_B2` 的 P2 F1 完全一致（同机制、无额外扩张触发）。
- **H14e（与 00.11 存档对齐，次要）**：`STREAM_CTAA` 在 canon 3 种子上 P1/P2/P3 的 F1、总步数、干预回合数、P2/P3 检测步数与 `runs/ax_math_00_11_results.json` 逐位一致（每种子 10 项）。
- **H14 总体 = H14a ∧ H14b ∧ H14c ∧ H14d**（自适应预算触发式审计在三阶段都成立：P1/P2 便宜无损、P3 恢复无损、成本仍显著低于全审计）。H14e 为次要判据。
- **判读规则（预先写死）**：
  - 若 H14b 成立且 H14a/H14c/H14d 成立 → 「支持 H14：预算按探测沉默自适应扩张，在 G3 上以 ≤ 剩余干净列数恢复无损，H8 保持 2 条」；
  - 若 H14a 拒绝（P1 扩张率 >0.20）但 H14b 成立 → 「部分支持：机制在 G3 恢复，但停止判据在 H8 上过于保守（误扩张）」；
  - 若 H14b 拒绝 → 如实记为负结果（扩张后仍不能恢复 → 「被动不可识别」不是预算问题，需换机制如主动干预对比 RCS-0.2）。

## 5. 验收判据（C1–C7）

- **C1** 全量 pytest 0 failed（含新增 `tests/unit/test_adaptive_budget.py`、`tests/system/test_adaptive_budget_pipeline.py`）。
- **C2** 公平与预算：`hyper` 常数匹配（`budget=2`、`b0=2`、`ac_tau=0.2`、`cov_bonus=2.0`、`temp=10.0`、`ac_threshold=0.15`、`audit_threshold=10.0`、`dt_alpha=0.02`、`dt_threshold=0.8`、`noise=0.1`、`T_ep=200`、`n_window=16`、`n_extra=8`、`D=8`、`lags=[1]`、三套种子与两种干预基）；预算账本：
  - `NO_ADAPT` 每种子 0 干预；`STREAM_CTAA` 每种子 `total_steps==14800` 且 `intervention_episodes==16`；
  - `STREAM_RCS_B2` / `ORACLE_RCS_B2` 门开时 `n_intervention==2`，每种子合计 ≤ 6；
  - `STREAM_ABP` / `ORACLE_ABP`：`stage=="passive"` → `n_intervention==0`；`stage=="round1"` → `n_intervention==2` 且 `picks==picks_round1` 且 `picks_expanded==[]`；`stage=="expanded"` → `picks==picks_round1 + picks_expanded`、`picks_round1` 恰 2 个、`picks_expanded` 恰为「不在 picks_round1 里的干净列」且与第一轮无交集、`n_intervention==len(picks) ≤ 8`；
  - 检测流一致（按 00.13 教训改为「同一 P1 适配结构的臂之间一致」）：对每个种子每个切换阶段 P2/P3，`STREAM_CTAA` 与 `STREAM_RCS_B2` 的 `detections[p]["raw_steps"]` 必须一致；且若该种子 `STREAM_ABP` 的 P1 `stage=="round1"`（P1 结构与 `STREAM_RCS_B2` 逐位相同），则 `STREAM_ABP` 与 `STREAM_RCS_B2` 的 P2/P3 检测步也必须一致（记录不一致数，应为 0）。
- **C3** 机制真实：H14a、H14b、H14c、H14d、H14e 全部达到阈值（记录各项实测值；任何一项未达如实记 ❌ 并写原因，不改阈值）。
- **C4** 可重复：canon 种子 101 与 201 各重跑一次，`arms`、`streams`、`stage_trace` 逐位一致。
- **C5** 不泄漏：`adapt_triggered_adaptive` 签名不含 A1/S_true/truth/rho/u（pytest 签名测试）；停止判据只吃学习器输出（S、ac）。
- **C6** 数值健康：所有种子 `finite=True`，指标/监测 max|z| 全有限；`stage_trace` 数值全有限。
- **C7** 防伪：写盘 `runs/source_manifest_00_14.json` + 变异审计 M57–M62（针对 `adaptive_budget.py`）全捕获，且全 62 项 `all_caught`。

## 6. 设计校准记录（协议冻结前；只用了 canon 101/201/301）

1. **为什么不做 RCS-0.2（选题器改版）**：canon 的 G3 窗口上，对未接受边加边 ΔBIC 全为负（101: 7←4 = −4.9；201: −6.0/−6.5；301: 6←3 = −0.7、7←4 = −6.7）；被动残差 t 与噪声列重叠 → 被动统计量不能定位 G3 缺失父节点，所以不做「换选题器」，改做「预算自适应扩张」。
2. **停止判据的两次迭代（canon 上）**：
   - v0「`additions_high_ac ≥ 1` 才停」：canon P1 上种子 201/301 因被动已含 5↔6/7 的有效父边，第一轮新增为 0 → 误扩张（P1 花 6–7 条）→ 放弃；
   - v1（本协议）「T_high 每个目标都已有来自干净源列的被接受交叉父边才停」：canon P1 全 `round1`（2 条、F1 1.0）、P2 全 `passive`（0 干预、F1 1.0）、P3 全 `expanded`（7/6/7 条、F1 1.0 → G3 恢复）。
3. **canon 原型实测（冻结前，仅设计集）**：`STREAM_ABP` P1 picks [5,6]/[3,5]/[6,5] → round1，2 条；P2 门关；P3 `picks_round1` [6,5]/[5,0]/[5,6]，`certified_round1=False`、`additions_high_ac=0`、`f1_after_round1` = 0.9655 / 0.9286 / 0.8966（≈ 00.13 的 B=2 结果）→ 扩张后 F1 = 1.000；单种子总干预 9/8/9、总步数 13400/13200/13400（`STREAM_CTAA` 14800、`STREAM_RCS_B2` 12400）。
4. **预注册 H14 的阈值来源**：由 canon 设计值与 00.13 结果推导（H14a 用「与 STREAM_RCS_B2 的 P1 逐位等价」替代 00.13 的绝对完美率门槛——避免 00.13 教训里「B=2 穷举上界本身 <1」的种子误伤；H14b 允许 2/26、1/12 的偶发不完美；H14c 上界 13800 留出扩张条数浮动的余量）。**没有**在看到 dev/holdout 之前修改任何常数或阈值。

## 7. 运行命令

```bash
python -m pytest tests -q
python experiments/ax_math_00_14_adaptive_budget.py   # → runs/ax_math_00_14_results.json
python experiments/ax_math_00_14_acceptance.py        # → docs/ax_math_00_14_report.md + acceptance json
python experiments/audit_mutation_test.py             # 62 项变异（含 M57–M62）
```