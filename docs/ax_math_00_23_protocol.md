# AX-MATH-00.23 预注册协议：审计器 v6（对差分通道泛化到 m≥2 共因子组）+ 新压力族 C4

冻结时间：2026-12-28（UTC+8），先于任何 dev / holdout 种子运行。
上游：AX-MATH-00.22（审计器 v5：C3 canon 9/9、dev 12/12、holdout 8/8 全完美；L=1 逐位不退化；137/137 变异捕获）。
00.22 报告写明的局限：v5 的对差分通道**只在恰 2 个高可疑节点时启用**（`len(susp) != 2 → return`），
若共因子组有 3 个及以上节点共享同一潜变量，通道不启用 → 退回 v4 的 2SLS → 深滞后边被混杂压制。

## 1. 目标：把对差分通道从「一对」泛化到「一组」（m ≥ 2）

新压力族 **C4**（`aionx/envs/stress_confounded.py` 新增，不进 `SPEC_NAMES`，另设 `SPEC_NAMES_23` 以保持 00.20–00.22 的 `sc.SPEC_NAMES` 口径不变）：

- D = 8，lags = (1, 2)，3 阶段；共因子组 `pairs = ((4, 5, 6, 7),)` —— 节点 {4,5,6,7} **同载荷 0.7 加载同一潜变量 u(t)**（AR(1) ρ=0.8）；干净节点 {0,1,2,3}。
- lag1：自环 0.5 全节点；交叉边 0.40：`[(1,0),(2,1),(3,2),(4,3),(5,3),(6,2),(7,3)]`（三阶段相同）。
- lag2 交叉边 0.25（无 lag2 自环）：
  - P1（ρ=0.7，混杂开）：`[(4,1),(6,0),(7,2)]`（节点 5 无 lag2 边）
  - P2（ρ=0.0，混杂关）：`[(4,1),(5,2),(6,0),(7,2)]`
  - P3（ρ=0.7，混杂开）：`[(4,1),(5,2),(6,1),(7,2)]`
- 设计原则：每个源列 j 最多有 2 个成员带 lag2 边（不存在「组内 4 个成员对同一源同系数」的不可识别格），
  故 C4 真值里所有 lag2 边**原则上可被对差分识别**；识别极限另以构造性 probe 验证（H23d）。
- `_loadings(D, pairs, rho)` 泛化为「每个 tuple 组加载一个独立潜变量」；对 2-tuple 与旧实现逐位相同。

## 2. 审计器 v6 定义（`aionx/primitives/adaptive_budget_v9.py`）

- `pair_diff_lag_t` 沿用 v8（不变）。
- `audit_edges_v6(learner, inter_by_node, threshold, s, ac_tau, t_threshold, passive_eps=None)`：
  1. 先原样调用 `audit_edges_v3`（lag1 ΔBIC、lag≥2 2SLS、own-lag 自环证据全部保留）。
  2. 仅在 `L == 2`、`lags == (1,2)`、`s` 存在且 `susp = sorted({k : s_k ≥ ac_tau})` 满足 `m = len(susp) ≥ 2` 时启用对差分通道
     （**m == 1 不启用**，仍退回 v3/v4；`m < 2` 或 L≠2 时 `n_pair_tests=0, pair_nodes=[]` 原样返回）。
  3. 对每个干净源列 j（`s_j < ac_tau`，j 在本次 `inter_by_node` 内）：
     - `ctrl_nodes = {k : s_k < ac_tau, k ≠ j}`；数据池 = `passive_eps`（学习器拟合窗口）∪ `inter_by_node[j]`；
     - 对 susp 的每个**无序对** (a<b)（共 m(m−1)/2 个）做一次 `pair_diff_lag_t(pool, a, b, j, ctrl_nodes, lags)`，
       得 β_ab 与 t_ab（β_ab = A2[a,j] − A2[b,j]）；
     - 成员 i 的带方向证据 `e_i = max_{b∈susp, b≠i} t_{i,b}`，其中 `t_{a,b} = t_ab`、`t_{b,a} = −t_ab`（正=支持 i←j）；
     - 判决：`S_new[1, i, j] = (e_i ≥ t_threshold)`；日志：`log[(1,i,j)] = e_i`。
  4. 其余（i 为干净节点、j ∈ susp、lag1 行、自环通道）一律沿用 v3/v4 原判，一支不改。
  5. `iv_info` 追加 `n_pair_tests`（= 实际完成的 (j, 无序对) 回归数）、`max_abs_pair_t`、`pair_nodes = susp`。
- `adapt_triggered_adaptive_v9`：与 v8 逐行相同，仅把两轮 `audit_edges_v5` 换成 `audit_edges_v6`（仍传 `passive_eps=plist`）。
- 阈值/常数一个不改：AC_THRESHOLD 0.15、CC_THRESHOLD 0.15、AUDIT_THRESHOLD 10、AUDIT_T 3.9、AC_TAU 0.2、B0 2、PRUNE_DELTA 10、TEMP 10、COV_BONUS 2。
- 只吃学习器输出（S、s、被动窗口）与干预回合；不接触真值图、潜变量、环境参数。

## 3. 五臂、种子、结果文件

- 臂：`NO_ADAPT` / `STREAM_CTAA` / `..._AUD4`（00.20）/ `..._AUD5`（00.22 主臂，本里程碑对照）/ `..._AUD6`（**本里程碑主臂**）。
- 环境：C1 / C2 / C3（回归不变性）+ C4（新压力族）。
- 种子（全新，与 00.15–00.22 不重叠）：canon 101/201/301（设计集）；dev = 156001 + 100·i，i=0..11（156001..157101，12 个）；
  holdout = 188001 + 1000·i，i=0..7（188001..195001，8 个，协议冻结前从未运行）。
- 其余常数与 00.22 逐项相同（NOISE 0.1、T_EP 200、N_WINDOW 16、N_EXTRA 8、PHASE_OFFSET 1000、MONITOR_OFFSET 3000、N_MONITOR 16、STREAM_INTER_BASE 1500、STREAM_POOL 48、α 0.02、log_threshold 0.8、B0 2）。
- 结果文件：`runs/ax_math_00_23_results.json`（`experiments/ax_math_00_23_group.py`）。

## 4. 假设与预注册判据

**H23a（C1/C2/C3 判决级逐位不变）**：C1/C2/C3 × canon/dev/holdout × 全种子 × 全阶段：
AUD6 与 AUD5 的逐阶段记录字典在**除 `audit_log` 之外的全部字段**上完全相等
（含 f1/fp/fn/fp_edges/fn_edges、picks、picks_round1、picks_expanded、stage、n_intervention、n_pair_tests、max_abs_pair_t、pair_nodes、n_pruned、n_self_removed、n_self_added、audit、used、max_s、s、cc）；
两臂 streams 的 total_steps 与 intervention_episodes 相等。
（`audit_log` 排除原因：v6 把证据记录为带方向的 signed t（e_i），v5 的 `ev` 约定在 β<0 时符号相反；S 判决不受影响，且 S 相等已被覆盖。）

**H23b（C4 主结果：组级对差分把广化做对）**：
- C4 canon 101/201/301 × P1/P2/P3（9 例）：AUD6 全部 F1=1.0（FP=0、FN=0）；
- C4 dev（12）+ holdout（8）上，AUD6 每个阶段（P1/P2/P3）mean F1 ≥ 0.999；
- C4 dev+holdout 的 P1/P3 门开种子-阶段中，`pair_nodes == [4,5,6,7]` 且 `n_pair_tests > 0` 的比例 ≥ 90%；
- C4 dev+holdout 主臂 FP 合计 ≤ AUD5 FP 合计。

**H23c（AUD5 在 C4 上确有失效 → v6 的收益是真实修复）**：
- C4 dev+holdout 上 AUD5 的 pooled3（三阶段 mean F1 的均值）= 1.0 不成立（即 pooled3 < 1 − 1e-9），而 AUD6 pooled3 > AUD5 pooled3；
- 报告须给出 AUD5 在 C4 dev/holdout 的 FN 边清单（按 (d,i,j) 计数）与按阶段 mean F1 对比。

**H23d（识别极限如实记录，预注册负结果）**：
- 构造性 probe（单元测试固定种子，合成 m=3 共因子组、三成员对同一源 j 的 lag2 系数完全相同 =0.25）：
  `audit_edges_v6` 对三个成员都不报边（e_i 均 < 3.9）→ 报告须写明「组内全等系数不可识别（对差分对比恒为 0）」；
- m == 1（单节点高可疑）时通道不启用：`pair_nodes == []`、`n_pair_tests == 0`（单元测试断言）。

**H23e（无混杂阶段不滥用 + 有混杂阶段门控正常）**：
- C4 canon P2（ρ=0）：3/3 `audit=False`、`stage=="passive"`、`n_intervention==0`、`n_pair_tests==0`、`pair_nodes==[]`、F1=1.0；
- C4 dev/holdout P2：报告 `main_gate_open_by_phase` 与 `main_stage_counts`，且该阶段 mean F1 ≥ 0.999；
- C4 dev/holdout P1/P3：主臂门开率（audit=True 的种子-阶段数 / 20）≥ 90%。

判据（全部通过则 `all_passed=true`）：

| 判据 | 内容 |
|---|---|
| C1 | 全量 pytest 通过（0 failed），含 00.23 新增单元/系统测试（含 H23d 的识别极限 probe） |
| C2 | H23a 成立（C1/C2/C3 上 AUD6 与 AUD5 判决级逐位不变） |
| C3 | H23b 前两条：C4 canon 9/9 完美 + dev/holdout 每阶段 mean F1 ≥ 0.999 + P1/P3 pair 启用率 ≥ 90% |
| C4 | H23c 成立（C4 dev/holdout pooled3 主臂 > AUD5 对照，AUD5 pooled3 < 1；且主臂 FP ≤ AUD5 FP） |
| C5 | H23d 与 H23e 成立（识别极限 probe 通过；m==1 不启用；P2 canon 3/3 被动；P1/P3 门开率 ≥ 90%） |
| C6 | 变异审计：mutations_total = 137 + 00.23 新增（M138 起），all_caught = true，新增项全部 caught |
| C7 | 可重复（验收时现场重跑全量实验，除 seconds 外与磁盘结果逐位一致）+ acceptance all_passed=true + 报告含边界与负结果 |

## 5. 预注册不做的事

不改任何阈值/常数；不改 lag1 ΔBIC 规则、不改自环通道、不改覆盖规则、不改门 v2；不改 C1/C2/C3 的生成器行为（`_loadings` 对 2-tuple 逐位等价，`SPEC_NAMES` 不变）；不在看到 dev/holdout 后加机制、调阈值或删种子；C1–C7 失败如实记失败。

## 6. 设计探索披露（诚实记录：仅用 canon 101/201/301，dev/holdout 从未运行）

1. **C4 结构设计**：先按「每个源列最多 2 个成员带 lag2 边、无 lag2 自环、lag1 边对三阶段相同、P1/P3 混杂开、P2 混杂关」定下 C4；
   谱半径三阶段均为 0.5（<1，稳定）。
2. **canon 端到端检查（`adapt_triggered_adaptive_v9` vs `v8`，C4 101/201/301 × P1/P2/P3，stream 口径）**：
   - 4 个组节点残差可疑度 s ≈ 0.97–0.98（干净节点 ≤ 0.06）→ 门控把 M={4,5,6,7} 全部标为高可疑；
   - AUD4 / AUD5（对照）在 C4：P1 三个种子 F1=0.9412（FP=0、FN=2）；P3 seed 101/201 F1=0.9444（FN=2）、seed 301 F1=1.0（2SLS 偶然命中）；P2（被动相位）F1=1.0；
   - AUD6（主臂）：canon 9/9 全部 F1=1.0（FP=0、FN=0）；P1/P3 `pair_nodes=[4,5,6,7]`、`n_pair_tests=24`（4 干净源列 × 6 无序对）、
     `max_abs_pair_t` = 20.18（101 P1）/ 20.94（201 P1）/ 21.67（301 P1）/ 20.72（101 P3）/ 20.57（201 P3）/ 20.20（301 P3）；P2 不启用（n_pair_tests=0）。
3. **等价性依据**：m==2 时 e_a = t_ab、e_b = −t_ab，判决与 v5 的「β>0 且 |t|≥τ → a；β<0 且 |t|≥τ → b」逐位等价；
   `n_pair_tests` 同为「(j, 无序对)」计数（m=2 时 = 干净源列数 × 1）。
4. 该检查在 dev/holdout 之前完成；协议冻结后不再改 v9 代码的任何数值逻辑。