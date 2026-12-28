# AX-MATH-00.20 预注册协议：审计器 v4（v3 + 深滞后全覆盖）在压力族 C1/C2/C3 上的检验

冻结时间：2026-12-27（UTC+8），先于任何 dev / holdout 种子运行。
上游：AX-MATH-00.19（审计器 v3 = v2 + 自环深滞后通道；C3 pooled 三阶段均值 F1 0.9876（dev 0.9887 / holdout 0.9865），L=1 零退化；H19d 预注册剩余边界 = 真 lag2 交叉边漏检：P1 7←4（dev 5/12、holdout 6/8）、P3 6←4（dev 10/12、holdout 5/8））。

## 1. 目标：00.19 的残余边界拆成两种机制，00.20 只修「覆盖」

00.19 报告 §7 把 C3 剩余 FN 归因于「2SLS 功率边界 + round1 审计列覆盖」。canon 诊断（仅 101/201/301，见 §6）把它拆成两条独立机制：

1. **覆盖失效**：ABP-0.2L_g2 的 round1 只审预算 `B0=2` 列；若「干净父节点且无未认证高疑点边」两条件成立就**提前认证并停止**（stage="round1"，2 个干预回合）。这对 L=1 成立，但对 **L=2 的深滞后（d≥2）行不成立**：认证条件只约束「当前结构里的高疑点边」，对**尚未被发现的 lag2 真边**没有任何覆盖保证。00.19 的 C3 里，holdout P1 有 6/8 种子、dev P1 有 1/12 种子在 round1 认证后停在 `picks=[7,5]` / `[6,5]`，真边 7←4 的源列 4 **从未被 do(x4) 审过** → 7←4 全部漏检。
2. **功率不足**：列 4 被审到时，0.25 权重的 lag2 边 2SLS |t| 仍可能在阈值 3.9 之下（canon 201 P1 强制审到列 4 后 |t(1,7,4)| = 2.34）。根因见 §6 弱工具诊断。

00.20 只做第 1 条：**审计器 v4 = v3 + 深滞后全覆盖（L≥2 时 round1 认证不再允许提前停止审计）**。第 2 条功率问题不动，作为预注册负结果 H20d 继续跟踪。

## 2. 审计器 v4 定义（`aionx/primitives/adaptive_budget_v7.py`）

相对 v6（审计器 v3）的唯一改动在**控制流**：

- `audit_edges_v4 = adaptive_budget_v6.audit_edges_v3`（直接复用、逐位相同，不复制实现；边打分逻辑零改动）。
- `adapt_triggered_adaptive_v7` 与 `adapt_triggered_adaptive_v6` 逐行相同，只在 round1 认证判定处插入覆盖规则：
  - `certified = clean_parents_ok_v3(...) and not unverified_high_ac_edges_v3(...)` 不变；
  - `if certified and L >= 2: coverage_forced = True`；
  - `if certified and not coverage_forced: stage="round1"`（与 v3 相同）`else: stage="expanded"`：第二轮 picks 的规则与 v3「未认证」分支**逐字一致**（`picks_exp = [j∉picks_round1 且 (s_j < ac_tau 或 j ∈ doubt_cols)]`），S 合并规则、EFP-0.1、自环通道（v3 的 own-lag 2SLS 判决，两轮证据取 |t| 最大）全部原样保留、在覆盖审计之后统一执行。
- 新增返回字段 `coverage_forced: bool`（本轮是否因「L≥2 且 round1 本可认证」而强制覆盖补审）。
- **L=1 路径完全不动**：`L=1` 时 `coverage_forced` 恒 False，v7 与 v6 逐字段一致（单测 `test_v7_l1_c2_matches_v6` / `test_v7_l1_c1_matches_v6`；系统测试 `test_c1_canon101_l1_arms_identical`）。
- 机制上不是「加大预算」：它花的是 v3「未认证时本来就要花的那一轮」；只有当 v3 会提前停（L≥2 且 certified）时才多花 `(D − |picks_round1|) = 6`（C3 D=8、B0=2）个回合，且只审干净列（s_j < ac_tau）。

只吃学习器输出（S、s、被动窗口）与干预回合；不接触真值图、潜变量或环境参数。

## 3. 环境、六臂、种子

- 环境 `aionx/envs/stress_confounded.py` 原样不变（C1 D=12 四阶段 / C2 D=8 四阶段 / C3 L=2 D=8 三阶段；C3 真值：lag1 自环 0.5 全节点 + lag1 交叉 0.40 + lag2 交叉 0.25，无 lag2 自环）。
- 六臂：`NO_ADAPT` / `STREAM_CTAA` / `STREAM_ABP2_EFP_GATE2`（00.17 主臂）/ `STREAM_ABP2_EFP_GATE2_AUD2`（00.18 主臂）/ `STREAM_ABP2_EFP_GATE2_AUD3`（00.19 主臂，本里程碑对照）/ `STREAM_ABP2_EFP_GATE2_AUD4`（门 v2 + 审计器 v4，**本里程碑主臂**）。
- 常数与 00.19 完全一致：NOISE=0.1, T_EP=200, N_WINDOW=16, N_EXTRA=8, PHASE_OFFSET=1000, MONITOR_OFFSET=3000, N_MONITOR=16, STREAM_INTER_BASE=1500, STREAM_POOL=48, α=0.02, log_threshold=0.8, B0=2, PRUNE_DELTA=10, AC_THRESHOLD=0.15, CC_THRESHOLD=0.15, AC_TAU=0.2, COV_BONUS=2, TEMP=10, AUDIT_THRESHOLD=10, AUDIT_T=3.9。
- 种子（全新，与 00.15–00.19 不重叠）：canon 101/201/301（设计集）；dev = 152001 + 100·i，i=0..11（152001..153101，12 个）；holdout = 170001 + 1000·i，i=0..7（170001..177001，8 个，协议冻结前从未运行）。

## 4. 假设与预注册判据

**H20a（L=1 逐位不退化）**：C1、C2 上 dev（12）+ holdout（8）所有种子所有阶段：主臂（AUD4）与 00.19 主臂（AUD3）的逐阶段记录字典完全相等，且全阶段 F1=1.0、perfect=分母；两臂总步数与干预回合相等。

**H20b（覆盖强制生效）**：C3 上，凡 00.19 主臂在该种子-阶段 `stage == "round1"` 的情形（dev+holdout 全部）：
`AUD4 stage == "expanded"` 且 `coverage_forced == True` 且 `certified_round1 == True` 且 `picks_round1` 与 AUD3 的 picks 相同 且 `picks_expanded == [j ∉ picks_round1 : s_j < ac_tau]`（含列 4）且 `n_intervention == |picks_round1| + |picks_expanded|`；并且 C3 上不存在 `stage == "round1"` 且 L=2 的主臂情形。

**H20c（覆盖带来可测收益，且不超成本）**：C3 pooled（dev+holdout 组均值口径）：主臂三阶段平均 F1 > 00.19 主臂；主臂平均总步数 pooled ≤ 14800（沿用 00.19 预注册成本上限，**不改口径、不因结果调整**）。

**H20d（剩余边界：功率不足，负结果预注册）**：C3 主臂 dev 与 holdout 上均存在阶段 `mean F1 < 0.99` 且该阶段 perfect 计数 < 分母；且主臂全部 FN 边只来自 d=2 交叉边（P1 的 7←4 / P3 的 6←4 型），不含自环；报告还须给出「列 4 已被审但 7←4 / 6←4 仍漏检」的种子-阶段清单及各自主臂审计 |t|（来自 `audit_log`）。

判据（全部通过则 `all_passed=true`）：

| 判据 | 内容 |
|---|---|
| C1 | 全量 pytest 通过（0 failed） |
| C2 | H20a 成立 |
| C3 | H20b 成立 |
| C4 | H20c 成立 |
| C5 | H20d 成立（剩余边界复现，全部 FN 为 lag2 交叉边，且清单可核对） |
| C6 | 变异审计：mutations_total = 全量项数（107 + 00.20 新增），all_caught = true，新增项全部 caught |
| C7 | 可重复（C2 canon 101/201 现场重跑逐位一致）+ acceptance all_passed=true + 报告含剩余边界/负结果 |

## 5. 预注册不做的事

不改 AC_THRESHOLD / CC_THRESHOLD / AUDIT_T / AC_TAU / B0 / PRUNE_DELTA / AUDIT_THRESHOLD；不改自环判决规则；不处理功率（不做多回合池化 do、不改 2SLS 工具集/控制集、不改 L≥2 的 2SLS 判据）；不改环境；不改成本上限 14800；不在看到 dev/holdout 后加机制；不删种子；C1–C7 失败如实记失败。

## 6. 设计探索披露（诚实记录：仅用 canon 101/201/301，dev/holdout 从未运行）

1. **覆盖失效的直接证据（来自 00.19 结果 json，仅 dev/holdout 聚合口径）**：C3 P1 中 00.19 主臂 `stage == "round1"` 的种子 = dev 1/12（150501，picks=[6,5]）+ holdout 6/8（picks=[7,5]/[5,7]/[5,6]/[6,5]），这些种子全部 FN 7←4；dev 另 4 个 FN 7←4 的种子为 expanded（列 4 已审）→ 覆盖与功率两种机制并存。
2. **canon 端到端（AUD4 vs AUD3，C3）**：
   - 101 P1：两臂逐字段相同（未认证 → 本就 expanded，coverage_forced=False），F1=1.0，`n_self_removed=2`；P3 = 0.9730（fn=(1,6,4)）；P2 = 1.0。
   - 201 P1：AUD3 stage=round1、picks=[7,5]、n_intervention=2、F1=0.9730（fn=(1,7,4)）；AUD4 stage=expanded、coverage_forced=True、picks_round1=[7,5]、picks_expanded=[0,1,2,3,4]、n_intervention=7、**F1 仍 0.9730（fn=(1,7,4) 仍在，|t(1,7,4)| = 2.344 < 3.9）**，无新增 FP，自环清 2 条。
   - 301 P1：两臂逐字段相同（未认证），F1=1.0；P3：AUD4 = AUD3 = 0.9730（fn=(1,6,4)）。
   - 201 流水线总步数：AUD3 13400 → AUD4 14400（+5 回合 × 200 步）。
   - C1 canon 101：AUD4 与 AUD3 全阶段 1.0 且逐字段相同（coverage_forced 全 False）。
3. **弱工具诊断（canon 201 P1，C3）**：lag≥2 的 2SLS 里被当成内生处理的自回归项 `x_i(t−1), x_i(t−2)` 对工具集 `Z = s_j(t−1..t−6) ∪ C ∪ 1` 的第一阶段 R² = **0.059**（sd(x_i(t−1))=2.48 → sd(投影)=0.60）；残差 sd = 0.93（潜变量 u(t) 主导）。池化额外 do 回合（同源不同种子）并不稳定提升 t：canon 201 P1 的 7←4 × 池化 1/2/3/4 回合 → |t| = 2.34 / 0.36 / 3.20 / 0.71；单回合 |t| 在 canon 种子间为 101: 7.48、201: 2.34、301: 7.48 → **种子间波动大、弱工具是功率瓶颈根因**。这解释了为什么 00.20 只做覆盖：覆盖是可精确验证的机制修补（H20b），功率需要 00.21 单独立项（强工具/更稳估计量），本协议如实登记风险。
4. **风险提示（预注册不回避）**：canon 201 P1 已显示「覆盖到列 4 仍 |t|=2.34<3.9」；若 dev/holdout 的 round1 种子里多数 7←4 的 |t| 也低于 3.9，覆盖后的 F1 收益会很小甚至为 0 → **H20c 可能不成立**（C4 失败），按判据如实记，不回改判据、不改阈值、不在看到 dev/holdout 后补机制。