# AX-MATH-00.15 协议 —— ABP-0.2 + EFP-0.1：停止判据收严 + 扩张补齐疑点列 + 证据地板剪枝（CTAA-0.4）

状态：预注册（阈值与判据在跑 dev / holdout 种子之前冻结；设计探索只用了 canon 3 个种子与 00.14 **已公开**的 dev/holdout 失败种子诊断，见 §6；00.15 的 dev 26 个与 holdout 12 个种子都是全新的、冻结前从未运行）
上游：`docs/ax_math_00_14_report.md`（00.14：ABP-0.1 把 P3 均值从 0.9604/0.9494 提到 0.9963/0.9845、FN 总数 24/12→0/0，但按预注册字面 H14 未全过：6 个 P3 失败种子全部 fn=0、只差 fp≥1；H14d 被 P2 被动路径的 20/26 拖累）

## 1. 问题（来自 00.14 的逐种子诊断）

00.14 的残余误差全部是**伪边（FP）**，且只有两类来源：
1. **round1 提前停**（6 个 P3 失败中的 4 个：dev 40101、42401；holdout 52001、53001）：ABP-0.1 认证只看「T_high 每个目标**存在**一条干净父边」，没排除未审计列上仍有的指向 T_high 的已接受伪边——例如 42401 的 6→7 伪边（源列 6 被混杂、passive 余量 20.82，很「自信」）、52001 的干净列 1 对 6、7 的伪边（余量小）。
2. **扩张只审干净列**（2 个：dev 40501、holdout 55001）：第一轮 picks [5,3] 的风险位没落到混杂列 6/7，而 6→7 伪边在列 6 上，扩张集合（只含干净列）不含列 6 → 伪边残留。
3. 另有 **P2 被动路径**（门关，16+8 暖启动）的 7 个失败种子（dev 6 个、holdout 1 个）：其 FP 的被动 BIC 余量只有 0.12–7.59（如 40401 的 3→0 = 1.55；42101 的 7→5 = 7.59），而同批种子真边余量 ≥ 704。

00.15 问：

> 把「停止判据」从「存在干净父边」改成「存在干净父边 **且** 没有源列未审计的指向 T_high 的已接受入边」，把「扩张集合」从「剩余干净列」补成「剩余干净列 ∪ 疑点列（带着此类入边的源列）」，再对未审计列加一道**证据地板剪枝 EFP-0.1**（被动余量 < δ=10 的交叉边迭代删除）——能否让 ABP 在 P1/P2/P3 三阶段都 100% 完美，同时成本仍显著低于全审计？

## 2. 机制

### 2.1 ABP-0.2（`aionx/primitives/adaptive_budget_v2.py::adapt_triggered_adaptive_v2`，`prune_delta=0` 即关闭 EFP）

1. 门与 ABP-0.1 完全一致：暖启动 EBCE 在 16 条窗口拟合 → `max_i ac_i ≥ 0.15` 才走干预；门关 → 追加 8 条被动回合拟合（`stage="passive"`，0 干预）；
2. 门开 → 第一轮：RCS-0.1 选 top-B0=2 源列 `picks_round1` → 只审这 2 列（`audit_edges` 阈值 10.0）→ 得 S1，已审计列集合 `audited = set(picks_round1)`；
3. **停止判据（条件 i ∧ 条件 ii）**：
   - (i) `T_high = {i : ac_i ≥ 0.15}` 里每个目标都有一条来自干净源列（`ac_j < 0.2`、`j≠i`）的已接受交叉父边；
   - (ii) **不存在**已接受交叉边 `j→i` 满足 `i ∈ T_high`、`j ∉ audited`、`j≠i`（`unverified_high_ac_edges` 为空）；
   - 两者都成立 → `stage="round1"`（停，2 条干预）；否则 → 扩张；
4. **扩张集合**：`picks_expanded = [j : j ∉ audited 且 (ac_j < 0.2 或 j ∈ doubt_cols)]`，其中 `doubt_cols = sorted({j : (i,j) ∈ unverified_high_ac_edges})`；对扩张列跑 `audit_edges` → 两轮审计列取第二轮结果、其余列保留第一轮（经 EFP 后）的 S1；`picks = picks_round1 + picks_expanded`、`n_intervention = len(picks)`；
5. `refit_with_structure` 在窗口被动数据上闭式重估权重；自环不动。

### 2.2 EFP-0.1（`prune_passive_columns`，`prune_delta=PRUNE_DELTA=10.0`）

- 对源列 `j ∉ protected_cols` 的已接受交叉边（`i≠j`）：在给定被动回合上迭代计算 BIC 余量 `margin = BIC(去掉该边) − BIC(当前结构)`，每次删掉余量最小且 `< δ` 的一条，重算余量，直至没有余量 `< δ` 的被动交叉边；
- 门开路径：`protected_cols = 已审计列集合`（第一轮 `audited`，扩张后 `audited ∪ picks_expanded`），在 S1 / S2 合并后各剪一次，剪完再进停止判据（条件判的是剪后的 S1）；
- 门关路径（passive）：`protected_cols = ∅`，剪 24 条被动拟合后的结构，再 `refit_with_structure`；
- 已审计列的边（干预证据）不剪、自环不剪；δ=10.0 与 `AUDIT_THRESHOLD` 同值（「被动边也要过与干预证据同样的证据地板」）。
- 常数：`B0=2`、`AC_TAU=0.2`、`COV_BONUS=2.0`、`TEMP=10.0`、`AUDIT_THRESHOLD=10.0`、`AC_THRESHOLD=0.15`、`PRUNE_DELTA=10.0`、检测器 00.11 原样（`0.02`/`0.8`）；只吃被动窗口与学习器输出，不接触真值/潜变量/环境参数。

## 3. 基准与数据划分（`experiments/ax_math_00_15_abp2_efp.py`）

环境/常数/三阶段（P1 H8 ρ=0.7 → P2 去混杂 ρ=0 → P3 G3 6←3、7←4 ρ=0.7）、检测器、流池、监测、干预种子基与 00.10–00.14 完全相同。

- **三套种子**（显式生成）：`canon` 101/201/301（设计集）；`dev` = `60001 + 100*i, i=0..25` → 60001..62501（26 个）；`holdout` = `70001 + 1000*i, i=0..11` → 70001..81001（12 个，**冻结前从未运行**）。与 00.11–00.14 用过的种子（101..301、10001..12601、20001..32001、3001..14001、40001..42501、50001..61001）完全不重叠。
- **七条臂**（每种子全跑）：

| 臂 | 检测 | 门开后审计 | 预算 |
|---|---|---|---|
| `NO_ADAPT` | 无 | 无（停在 P1 适配结果） | 0 |
| `STREAM_CTAA` | OCD-0.1 流式 | 全节点（00.11 基准） | 8 |
| `STREAM_RCS_B2` | OCD-0.1 流式 | RCS-0.1 固定 | 2 |
| `STREAM_ABP` | OCD-0.1 流式 | ABP-0.1（00.14 主臂） | 2 起 |
| `STREAM_ABP2` | OCD-0.1 流式 | ABP-0.2（δ=0，无 EFP，消融） | 2 起 |
| `STREAM_ABP2_EFP`（**主臂**） | OCD-0.1 流式 | ABP-0.2 + EFP-0.1（δ=10） | 2 起 |
| `ORACLE_ABP2_EFP` | 边界已知 | ABP-0.2 + EFP-0.1（分离检测成本） | 2 起 |

- 每条种子的每臂每阶段记录：f1/precision/recall/fp/fn、`stage`、`picks`、`picks_round1`、`picks_expanded`、`certified_round1`、`ac`、`unverified_round1`、`doubt_cols`、`n_pruned`、`n_intervention`；预算账本 `budget_episodes/steps`。

## 4. 预注册假设（H15；只对 dev / holdout 判定，canon 仅设计参考；主臂 = `STREAM_ABP2_EFP`）

- **H15a（P3 完美恢复）**：主臂 P3 完美率 dev ≥ 24/26 且 holdout ≥ 11/12；均值 F1 dev ≥ 0.995 且 holdout ≥ 0.995。
- **H15b（P1 便宜且无损，按 00.14 教训改成 ≥ 而非 =）**：主臂 P1 逐种子 F1 ≥ `STREAM_RCS_B2` 的 P1 F1（`abp − rcs ≥ −1e-12`，dev 与 holdout）；P1 扩张率（`stage=="expanded"` 占比）dev ≤ 0.30 且 holdout ≤ 0.30；P1 平均干预 dev ≤ 3.0 且 holdout ≤ 3.0。
- **H15c（P2 修好）**：主臂 P2 完美率 dev ≥ 24/26 且 holdout ≥ 11/12；主臂 P2 逐种子 F1 ≥ `STREAM_CTAA` 的 P2 F1（`main − ctaa ≥ −1e-12`）；P2 门开率（dev+holdout 合计）≤ 0.05（门关率 ≥ 0.95）。
- **H15d（成本）**：主臂每种子干预均值 ∈ [4, 11]（dev 与 holdout 都满足）；总步数均值 ≤ 14200 且 < `STREAM_CTAA` 均值（14800）（dev 与 holdout 都满足）。
- **H15e（次要：对齐与回归回放）**：
  - (1) `STREAM_CTAA` canon 3 种子与 `runs/ax_math_00_11_results.json` 逐位一致（每种子 10 项：STREAM/ORACLE 三阶段 F1、总步数、干预回合数、P2/P3 检测步数）；
  - (2) `STREAM_ABP` canon 3 种子与 `runs/ax_math_00_14_results.json → by_canon` 逐位一致（每种子 9 项：P1/P2/P3 的 F1、stage、picks）。
- **H15 总体 = H15a ∧ H15b ∧ H15c ∧ H15d**。
- **判读规则（预先写死）**：全过 → 「支持 H15：ABP-0.2 + EFP-0.1 在三阶段全 100% 完美、成本仍显著低于全审计」；若 H15a∧H15b∧H15d 过但 H15c 不过 → 「部分支持：G3 完美恢复，EFP 没修好 P2」；若 H15a 不过 → 如实记负结果。

## 5. 验收判据（C1–C7）

- **C1** 全量 pytest 0 failed（含新增 `tests/unit/test_adaptive_budget_v2.py`、`tests/system/test_adaptive_budget_v2_pipeline.py`）。
- **C2** 公平与预算：
  - `hyper` 常数匹配（`budget=2`、`b0=2`、`prune_delta=10.0`、`ac_tau=0.2`、`cov_bonus=2.0`、`temp=10.0`、`ac_threshold=0.15`、`audit_threshold=10.0`、`dt_alpha=0.02`、`dt_threshold=0.8`、`noise=0.1`、`T_ep=200`、`n_window=16`、`n_extra=8`、`D=8`、`lags=[1]`、三套种子（26/12 个）与两种干预基、`arms`）；
  - 预算账本：`NO_ADAPT` 0 干预；`STREAM_CTAA` 每种子 `total_steps==14800` 且 `intervention_episodes==16`；`STREAM_RCS_B2` 门开 `n_intervention==2` 且合计 ≤6；三条 V2 臂（ABP2/ABP2_EFP/ORACLE_ABP2_EFP）逐相位：`passive` → 0 干预且 picks 全空；`round1` → `n_intervention==2`、`picks==picks_round1`、`picks_expanded==[]`、`len(picks_round1)==2`；`expanded` → `picks==picks_round1+picks_expanded`、`len(picks_round1)==2`、两轮列集合不相交、`n_intervention==len(picks) ≤ 8`；且扩张集合**精确复算**：`picks_expanded == [j ∉ picks_round1 : ac_j<0.2 或 j ∈ doubt_cols]`（用臂记录里的 `ac` 与 `doubt_cols`）；`doubt_cols == sorted({j : (i,j) ∈ unverified_round1})`；`unverified_round1` 的每个 `(i,j)` 满足 `ac_i ≥ 0.15`、`j ∉ picks_round1`、`i≠j`；
  - 检测流一致（按 00.14 教训写死为「**同 P1 结构指纹的臂之间一致**」）：对 5 条流式臂的全部 C(5,2)=10 对 × 每种子：P1 指纹 `= (round(P1 f1, 12), tuple(sorted(P1 picks)))`；若两臂指纹相同，则它们在 P2/P3 的 `detections[p].raw_steps` 必须一致。要求违反数 == 0（并记录比较对数与跳过的对数）。
- **C3** 机制真实：H15a、H15b、H15c、H15d、H15e 全部达到阈值（逐项记录实测值；任何一项未达如实记 ❌，不改阈值）。
- **C4** 可重复：canon 种子 101 与 201 各重跑一次，`arms`、`streams` 逐位一致。
- **C5** 不泄漏：`adapt_triggered_adaptive_v2` 与 `prune_passive_columns` 签名不含 A1/S_true/truth/rho/u（pytest 签名测试）；停止判据与 EFP 只吃学习器输出（S、ac、被动 BIC 余量）。
- **C6** 数值健康：所有种子 `finite=True`，指标/监测 max|z| 全有限。
- **C7** 防伪：写盘 `runs/source_manifest_00_15.json` + 变异审计 M63–M68（针对 `adaptive_budget_v2.py`）全捕获，且全 68 项 `all_caught`。

## 6. 设计校准记录（协议冻结前；只用了 canon + 00.14 已公开结果）

1. **诊断（00.14 已公开的 dev/holdout 失败种子，只读复算）**：
   - P3 残余 FP 的来源：6→7 伪边（源列 6 被混杂）余量 10.86（40101）/ 20.82（42401）/ 25.07（40501）；干净列 1 的 1→6、1→7（52001）；干净列 2 的 2→7（53001）、3 的 3→6/3→7（41101 P1，余量 4.05/2.35）、1 的 1→6（40601 P1，1.84）等；
   - P1/P3 窗口被动结构里，真边余量 <10 的 55 条**全部**落在被混杂目标 6/7 的方程上（会被扩张审计重新确认），干净目标上的真边余量远大于 10 → EFP δ=10 不会误伤干净目标真边；
   - P2 被动路径 7 个失败种子的 FP 余量 0.12–7.59、真边余量 ≥704 → δ=10 分离极干净。
2. **原型（canon 3 种子，设计集）**：ABP-0.2（δ=0）与 ABP-0.2+EFP（δ=10）在 canon 上 P1/P2/P3 全 1.0000，stage 为 round1 / passive / expanded，干预 2/0/7、2/0/6、2/0/7（与 00.14 相同），总步数 13400/13200/13400。
3. **原型冒烟（00.14 已公开 dev 26 + holdout 12 种子，作设计校准并如实公开）**：ABP-0.2（δ=0）在 00.14 的 dev/holdout 上 P1 26/26、12/12，P3 26/26、12/12，P2 20/26、11/12；ABP-0.2+EFP（δ=10）三阶段 26/26、12/12 全完美；平均干预 9.19（dev）/ 9.42（holdout）。**00.15 的 dev/holdout 是全新种子（60001+/70001+），上述 00.14 种子只用于定 δ 与判据量级，不进入 00.15 的判定。**
4. **阈值来源（写死）**：完美率门槛沿用 00.13/00.14 的 24/26 与 11/12；P1 扩张率上限 0.30、P1 平均干预上限 3.0（给偶发 P1 扩张留余量，00.14 holdout 实测 0.083 / 2.42）；成本上限 14200 步 = 14800 − 600（全审计 − 4% 余量）；干预上限 11 = 设计值 9.2±2。**没有**在看到 00.15 dev/holdout 后修改任何阈值或常数。
5. **已知局限（预先声明）**：EFP 只在「门关 → 无混杂」这一前提成立时安全；如果门在真被混杂阶段误关，弱余量真边可能被剪掉（设计扫描中 H8 类窗口 seed 150 演示过：剪掉 6→5、7→5 两条弱真边，F1 0.9375→0.8966）。00.15 不在门关阶段加保护区，只在报告里如实写明这一边界条件；是否加「剪前用 ac 复核」留给后续里程碑决定。

## 7. 运行命令

```bash
python -m pytest tests -q
python experiments/ax_math_00_15_abp2_efp.py     # → runs/ax_math_00_15_results.json
python experiments/ax_math_00_15_acceptance.py   # → docs/ax_math_00_15_report.md + acceptance json
python experiments/audit_mutation_test.py        # 68 项变异（含 M63–M68）
```