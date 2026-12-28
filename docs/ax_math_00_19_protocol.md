# AX-MATH-00.19 预注册协议：审计器 v3（v2 + 自环深滞后通道）在拓扑压力族 C1/C2/C3 上的检验

冻结时间：2026-12-27（UTC+8），先于任何 dev / holdout 种子运行。
上游：AX-MATH-00.18（审计器 v2：d=1 保持全回归 ΔBIC，d≥2 换 2SLS |t|≥3.9；C3 pooled 三阶段均值 F1 从 0.9415 提到 0.9618；H18d 预注册剩余边界复现）。

## 1. 目标

00.18 把「混杂诱导的伪 lag2 交叉边 6←5、7←5」清掉了（dev+holdout 20/20 种子 0 次），但 C3 的边界还剩三条（00.18 报告 §7）：

1. **被动 lag2 自环 6←6、7←7 是 FP 主源**（dev P1 10/12 与 8/12，holdout 5/8 与 6/8）：真值里 C3 **没有任何 lag2 自环**（只有 lag1 自环 0.5 全节点）；被动拟合把潜变量 u(t) 的持续性吸收进 x6(t−2)、x7(t−2) 的系数。审计器 v2 的 do(x_j) 只审 j≠i 的源列（`if i == j: continue`），EFP 也跳过自环（`prune_passive_columns` 的 `i == j` 直接 continue）→ 自环从没有任何机制去质疑它。
2. **真 lag2 边漏检（FN）**：P1 的 7←4（dev 7/12、holdout 6/8）、P3 的 6←4（dev 10/12、holdout 6/8）—— 0.25 权重的第 2 滞后边在 200 步单回合 + 潜变量噪声下 2SLS 的 |t| 常在 3.0–3.9 之间（功率边界），且部分种子 round1 认证太早、审计列没覆盖到 4。
3. 个别第三节点自环/被动自环（低频）。

00.19 只做第 1 条：**自环深滞后通道（审计器 v3）**。第 2 条功率/覆盖问题不动，作为预注册负结果 H19d 继续跟踪。

## 2. 审计器 v3 定义（`aionx/primitives/adaptive_budget_v6.py`）

相对 v5 的唯一变化：

- **同一 2SLS 回归同时给出自身滞后系数的 t**：`_iv_lag_t_both(episodes, i, j, lags, z_lags, ctrl_cols)` 返回 `(t_s, t_own)`；`t_s` 与 v5 `_iv_lag_t` 逐位一致（单测 `test_iv_lag_t_both_ts_matches_v5`）；`t_own[k]` 是结构方程 `x_i(t) = Σ_d a_d x_i(t−d) + Σ_d w_d s_j(t−d) + Σ_{k∈C} c_k x_k(t−1) + b` 里 `a_d` 的 t（X、Z、控制集、工具集与 v5 完全相同：Z = s_j(t−1..t−3L) ∪ C ∪ 1；C = 被动结构 S[0,i,k]=1 且 s_k<ac_tau 的干净 lag1 父节点）。
  识别依据：do(x_j)（j≠i）不改写 x_i 的结构方程，s_j 的任意滞后与 u(t)、ε(t) 独立且只通过 lag 1..L 进入 x_i 方程 → 同一组工具下 `a_d` 一致估计；`a_d`（d≥2）在真值里为 0 → 用它做自环的可证伪检验「证实不了就拒绝」。
- **`audit_edges_v3`**：与 v2 逐位一致（lag1 ΔBIC 行 + lag≥2 的 s 列 2SLS 行，单测 `test_audit_edges_v3_cross_edges_equal_v2_and_has_own_evidence` 断言非自环行 S 与 log 全等），额外返回 `info["own_t"] = {(d_idx, i): (max_abs_t, signed_t, 取到最大 |t| 的 j)}`（对每个被审源列 j、每个目标 i≠j 收集；`n_own_tests`, `max_abs_own_t`）。
- **`adapt_triggered_adaptive_v6`**：与 v5 逐行相同（门 v2、条件 ii、疑点列扩张、EFP-0.1 δ=10、按源列选探针、预算 B0=2、审批阈值 10、lag1 ΔBIC、lag≥2 的 s 列 2SLS），只是审计函数换成 `audit_edges_v3`，并在**两轮审计合并 + EFP 剪枝之后**做自环判决：
  - 对每个有证据的 `(d_idx ≥ 1, i)`：`S_final[d_idx, i, i] = ( max_j |t_own^{(j)}_{d_idx, i}| ≥ audit_t = AUDIT_T = 3.9 )`；
  - 证据取两轮（round1 的 picks_r1 与 expanded 的 picks_exp）并集，按 |t| 取最大；
  - 无证据（如 L=1 时深滞后块不执行）→ 保持原样；
  - 记录 `n_self_removed / n_self_added / max_abs_own_t / n_self_tests / self_loop_decisions`。
- **L=1 路径不动**：`z_lags=()` → 深滞后块不执行 → own_t 为空 → v6 与 v5 逐字段一致（单测 `test_adapt_v6_equals_v5_on_l1_c2_p1`；系统测试 `test_c1_canon101_l1_arms_identical`）。

只吃学习器输出（S、s、被动窗口）与干预回合；不接触真值图、潜变量或环境参数。

## 3. 环境、五臂、种子

- 环境 `aionx/envs/stress_confounded.py` 原样不变（C1 D=12 四阶段 / C2 D=8 四阶段 / C3 L=2 D=8 三阶段；C3 真值 lag1 自环 0.5 全节点 + lag1 交叉 0.40 + lag2 交叉 0.25，**无 lag2 自环**）。
- 五臂：`NO_ADAPT` / `STREAM_CTAA` / `STREAM_ABP2_EFP_GATE2`（00.17 主臂）/ `STREAM_ABP2_EFP_GATE2_AUD2`（00.18 主臂，本里程碑对照）/ `STREAM_ABP2_EFP_GATE2_AUD3`（门 v2 + 审计器 v3，**本里程碑主臂**）。
- 常数与 00.18 完全一致（NOISE=0.1, T_EP=200, N_WINDOW=16, N_EXTRA=8, PHASE_OFFSET=1000, MONITOR_OFFSET=3000, N_MONITOR=16, STREAM_INTER_BASE=1500, STREAM_POOL=48, α=0.02, log_threshold=0.8, B0=2, PRUNE_DELTA=10, AC_THRESHOLD=0.15, CC_THRESHOLD=0.15, AC_TAU=0.2, COV_BONUS=2, TEMP=10, AUDIT_THRESHOLD=10, **AUDIT_T=3.9**）。
- 种子（全新，与 00.15–00.18 不重叠）：canon 101/201/301（设计集）；dev = 150001 + 100·i，i=0..11（150001..151101，12 个）；holdout = 160001 + 1000·i，i=0..7（160001..167001，8 个，协议冻结前从未运行）。

## 4. 假设与预注册判据

**H19a（L=1 逐位不退化）**：C1、C2 上 dev（12）+ holdout（8）所有种子所有阶段：主臂（AUD3）与 00.18 主臂（AUD2）的逐阶段记录字典完全相等，且全阶段 F1=1.0、perfect=分母；两臂总步数与干预回合相等。

**H19b（C3 自环 lag2 FP 清除）**：C3 上 dev（12）+ holdout（8）：
- P1（混杂相）20 个种子中，≥ 18 个种子的主臂最终结构 `S[1,i,i] = False` 对所有 i（不含任何 lag2 自环）；
- 全阶段（20 种子 × 3 阶段 = 60 个种子-阶段）中，主臂最终结构无任何 lag2 自环（`S[1].diagonal()` 全 False）的种子-阶段数 ≥ 54（≥ 90%）。

**H19c（C3 整体优于 00.18 主臂）**：C3 pooled（dev+holdout 组均值口径）：主臂三阶段平均 F1 > 00.18 主臂；主臂平均总步数 ≤ 14800。

**H19d（剩余边界：真 lag2 交叉边功率/覆盖，负结果预注册）**：审计器 v3 仍不能把 C3 修完美 —— C3 主臂 dev 与 holdout 上均存在阶段 `mean F1 < 0.99` 且该阶段 perfect 计数 < 分母；且 FN 只可能来自 d=2 交叉边（P1 的 7←4 / P3 的 6←4 型），不含自环。

判据（全部通过则 `all_passed=true`）：

| 判据 | 内容 |
|---|---|
| C1 | 全量 pytest 通过（0 failed） |
| C2 | H19a 成立 |
| C3 | H19b 成立 |
| C4 | H19c 成立 |
| C5 | H19d 成立（剩余边界复现，且记录的 FN 边全部为 lag2 交叉边） |
| C6 | 变异审计：mutations_total = 全量项数（97 + 00.19 新增），all_caught = true，新增项全部 caught |
| C7 | 可重复（C2 canon 101/201 现场重跑逐位一致）+ acceptance all_passed=true + 报告含剩余边界/负结果 |

## 5. 预注册不做的事

不改 AC_THRESHOLD / CC_THRESHOLD / AUDIT_T / AC_TAU / B0 / PRUNE_DELTA / AUDIT_THRESHOLD；不改自环判决规则（max_j |t_own| ≥ 3.9 接受、否则拒绝；两轮证据取并集最大；EFP 之后应用）；不修功率/覆盖（P1 7←4、P3 6←4 漏检留在 H19d）；不加多回合干预、不改环境；不在看到 dev/holdout 后加机制；不删种子；C1–C7 失败如实记失败。

## 6. 设计探索披露（诚实记录：仅用 canon 101/201/301，dev/holdout 从未运行）

1. **自环 t 分布（canon 101 C3 P1，逐 j 单回合 2SLS 的 own-lag2 |t|，ctrl=[]）**：目标 6：j=5 → 0.23、j=4 → 1.54、j=7 → 0.75、j=0 → 1.29、j=1 → 0.57、j=2 → 0.04、j=3 → 0.98；目标 7：j=5 → 0.15、j=4 → 1.97、j=6 → 0.26、j=0 → 0.95、j=1 → 1.44、j=2 → 0.44、j=3 → 0.90；目标 4：最大 1.92；目标 3：最大 1.03。**全部 < AUDIT_T=3.9** → 自环规则在 canon 上全部拒绝。
2. **canon 端到端（AUD3 vs AUD2，C3）**：
   - 101 P1：AUD3 **1.0000（fp=0 fn=0）**，AUD2 0.9500（fp=2 自环）；`n_self_removed=2, n_self_added=0, max_abs_own_t=3.39`（6←6 由 j=5 的 |t|=3.39、7←7 由 j=5 的 3.31 取到，均 <3.9）；P3：AUD3 0.9730（fp=0, fn=(1,6,4)），AUD2 0.9231；max_abs_own_t=1.77。
   - 201 P1：AUD3 0.9730（fp=0, fn=(1,7,4)；picks=[7,5] round1 认证），AUD2 0.9231；P3：AUD3 0.9730，AUD2 0.9231。
   - 301 P1：AUD3 **1.0000**，AUD2 0.9744；P3：AUD3 0.9730，AUD2 0.9474。
   - P2（被动相）：三种子 1.0（两臂相同）。
   - C1/C2 canon：AUD3 与 AUD2 全阶段 1.0 且逐字段相同（`n_self_removed=0, max_abs_own_t=0.0`）。
3. **风险提示（如实登记，预注册不回避）**：canon 上 max |t_own| = 3.39（距 3.9 不算远）；若某些 dev/holdout 种子的 max |t_own| ≥ 3.9，该自环会被「接受」而留下 FP（或对被动 S 中不存在的自环新增 FP）→ 正是 H19b 用 90% / ≥18-of-20 容差而非「全部」的原因；这一概率与处置完全按预注册判据判定，不回改。