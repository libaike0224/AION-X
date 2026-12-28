# AX-MATH-00.22 预注册协议：审计器 v5（v4 + 共因子对差分通道）在压力族 C1/C2/C3 上的检验

冻结时间：2026-12-28（UTC+8），先于任何 dev / holdout 种子运行。
上游：AX-MATH-00.21（canon 弱工具诊断，负结果：8 路候选无一通过 canon 接受规则）与 AX-MATH-00.20（审计器 v4：C3 dev/holdout pooled 三阶段均值 F1 = 0.985 / 0.990，残余 FN 全是真 lag2 交叉边：P1 7←4、P3 6←4）。

## 1. 目标：修 00.20/00.21 定位的「共因子混杂 → lag2 交叉边漏检」

00.21 canon 诊断的结论：C3 的 P1/P3 里两个高可疑度节点（残差可疑度 s ≥ ac_tau=0.2，canon 为 6 与 7）共享同一潜变量 u(t)（载荷 0.7，AR(1) ρ=0.8），水平/2SLS 回归里 u(t) 消不掉 → lag2 真边 6←4 的 2SLS |t| 只有 1.61–3.64（< 3.9），而「同载荷」这件事恰好给了**无模型**的消法：对差分 d(t) = x_a(t) − x_b(t) 里 u(t) 同刻抵消。

00.22 把这条通道做成审计器 v5 的新原语（`aionx/primitives/adaptive_budget_v8.py`），在 C1/C2/C3 全流式闭环上预注册检验。

## 2. 审计器 v5 定义（`aionx/primitives/adaptive_budget_v8.py`）

- `pair_diff_lag_t(episodes, a, b, j, ctrl_nodes, lags=(1,2))`：
  构造 d(t) = x_a(t) − x_b(t)，OLS 回归
  `d(t) = β0·d(t−1) + Σ_{d∈lags} β_j,d·x_j(t−d) + Σ_{k∈ctrl_nodes} Σ_{d∈lags} β_k,d·x_k(t−d) + c + e(t)`，
  返回 `x_j(t−2)` 的系数 β 与 t 值；行数不足（< 参数数+8）或奇异 → None。
- `audit_edges_v5(learner, inter_by_node, threshold, s, ac_tau, t_threshold, passive_eps=None)`：
  先原样调用 `audit_edges_v3`（得到 v3/v4 的全部判决与日志：lag1 ΔBIC、lag≥2 的 2SLS、own-lag 自环证据），然后**仅在**
  `L == 2`、`lags == (1,2)`、`s` 存在、且 `susp = {k : s_k ≥ ac_tau}` 恰为 2 个节点 (a, b) 时启用对差分通道：
  - 对每个**干净源列** j（`s_j < ac_tau`，j ∉ {a,b}，且 j 在本次 `inter_by_node` 内）：
    `ctrl_nodes = {k : s_k < ac_tau, k ≠ j}`（即所有其他干净节点）；
    数据池 = `passive_eps`（学习器拟合用的被动窗口）∪ `inter_by_node[j]`（do(j) 回合）；
  - 判决：`S_new[1, a, j] = (β > 0 且 |t| ≥ t_threshold)`，`S_new[1, b, j] = (β < 0 且 |t| ≥ t_threshold)`；
  - 日志：`log[(1,a,j)] = +|t|·sign(β)`（带方向证据，正=支持 a←j），`log[(1,b,j)] = −log[(1,a,j)]`；
  - 其余入口（i 为干净节点、j ∈ {a,b}、L≠2、|susp|≠2）一律不动（v3 原判）；lag1 行与自环通道完全不动。
  - 返回的 `iv_info` 追加 `n_pair_tests / max_abs_pair_t / pair_nodes`，并把 `max_abs_t` 更新为含 pair 的最大 |t|。
- `adapt_triggered_adaptive_v8`：与 `adapt_triggered_adaptive_v7` 逐行相同（覆盖规则、EFP-0.1、自环通道、门 v2 全原样），仅把两轮的 `audit_edges_v3` 换成 `audit_edges_v5` 并传入 `passive_eps=plist`；返回字段同 v7，另加 `n_pair_tests / max_abs_pair_t / pair_nodes`。
- 只吃学习器输出（S、s、被动窗口）与干预回合；不接触真值图、潜变量或环境参数；不改任何阈值（AC_THRESHOLD 0.15、CC_THRESHOLD 0.15、AUDIT_THRESHOLD 10、AUDIT_T 3.9、AC_TAU 0.2、B0 2、PRUNE_DELTA 10）。

## 3. 环境、七臂、种子

- 环境 `aionx/envs/stress_confounded.py` 原样不变（C1 D=12 L=1 四阶段 / C2 D=8 L=1 四阶段 / C3 D=8 L=2 三阶段；C3 真值：lag1 自环 0.5 全节点 + lag1 交叉 0.40 + lag2 交叉 0.25，无 lag2 自环）。
- 七臂：`NO_ADAPT` / `STREAM_CTAA` / `STREAM_ABP2_EFP_GATE2` / `..._AUD2` / `..._AUD3` / `..._AUD4`（00.20 主臂，本里程碑对照）/ `STREAM_ABP2_EFP_GATE2_AUD5`（门 v2 + 审计器 v5，**本里程碑主臂**）。
- 常数与 00.20 完全一致：NOISE=0.1, T_EP=200, N_WINDOW=16, N_EXTRA=8, PHASE_OFFSET=1000, MONITOR_OFFSET=3000, N_MONITOR=16, STREAM_INTER_BASE=1500, STREAM_POOL=48, α=0.02, log_threshold=0.8, B0=2, PRUNE_DELTA=10, AC_THRESHOLD=0.15, CC_THRESHOLD=0.15, AC_TAU=0.2, COV_BONUS=2, TEMP=10, AUDIT_THRESHOLD=10, AUDIT_T=3.9。
- 种子（全新，与 00.15–00.20 不重叠）：canon 101/201/301（设计集）；dev = 154001 + 100·i，i=0..11（154001..155101，12 个）；holdout = 180001 + 1000·i，i=0..7（180001..187001，8 个，协议冻结前从未运行）。
- 结果文件：`runs/ax_math_00_22_results.json`（`experiments/ax_math_00_22_cofactor.py`）。

## 4. 假设与预注册判据

**H22a（L=1 逐位不退化）**：C1、C2 上 dev（12）+ holdout（8）所有种子所有阶段：主臂（AUD5）与 00.20 主臂（AUD4）的逐阶段记录字典（`arms[phase]` 全部字段）完全相等；全阶段 F1=1.0 且 perfect=分母；两臂总步数、干预回合相等；且主臂 `n_pair_tests == 0`、`pair_nodes == []`（L=1 下对差分通道不启用）。

**H22b（canon 复现 + 通道启用记录）**：C3 canon 101/201/301 × P1/P2/P3（9 例）：主臂全部 F1=1.0（perfect 9/9）、FP 合计=0；其中 P1/P3 的 6 例 `pair_nodes == [6,7]`、`n_pair_tests > 0`、`max_abs_pair_t ≥ 3.9`；P2（被动相位、门不开）3 例 `n_pair_tests == 0`。

**H22c（dev/holdout 收益且不退化）**：
- pooled3 = C3 三阶段 mean F1 的均值（dev+holdout 合并口径）：主臂 > 00.20 主臂；
- dev、holdout 各自 pooled3：主臂 ≥ 00.20 主臂；
- C3 dev+holdout 主臂 FP 总数 ≤ 00.20 主臂 FP 总数；
- 主臂 C3 在 dev 与 holdout 上，每个阶段 mean F1 ≥ 0.999。

**H22d（剩余边界如实记录）**：
- 报告须列出主臂 C3 dev/holdout 的全部剩余误差清单 `(split, seed, phase, d, i, j)` 及对应 `audit_log` 的 |t|（为空则明确声明「零误差」）；
- 报告须给出 pair 通道在 dev/holdout 上的启用率（C3 P1 与 P3 中 `pair_nodes == [6,7]` 且 `n_pair_tests > 0` 的 seed-阶段计数 / 分母），以及 `max_abs_pair_t` 的最小/中位/最大值；
- 若 dev/holdout 存在任何 seed-阶段 `|susp| ≠ 2`（通道未启用），报告须列出并说明其 F1。

判据（全部通过则 `all_passed=true`）：

| 判据 | 内容 |
|---|---|
| C1 | 全量 pytest 通过（0 failed），含 00.22 新增单元/系统测试 |
| C2 | H22a 成立（L=1 逐位不退化 + pair 不启用） |
| C3 | H22b 成立（canon 9/9 完美 + pair 通道启用记录） |
| C4 | H22c 成立（C3 dev/holdout 收益、无退化、无新增 FP、每阶段 mean F1 ≥ 0.999） |
| C5 | H22d 成立（剩余误差清单 / pair 启用率 / |susp|≠2 清单在报告中可核对） |
| C6 | 变异审计：mutations_total = 137（127 + 00.22 新增 M128–M137），all_caught = true，新增 10 项全部 caught |
| C7 | 可重复（验收时现场重跑全量实验，除 seconds 外与磁盘结果逐位一致）+ acceptance all_passed=true + 报告含边界与负结果 |

## 5. 预注册不做的事

不改 AC_THRESHOLD / CC_THRESHOLD / AUDIT_T / AC_TAU / AUDIT_THRESHOLD / B0 / PRUNE_DELTA / TEMP / COV_BONUS；不改 lag1 ΔBIC 规则、不改自环通道、不改覆盖规则、不改门 v2；不改环境；不在看到 dev/holdout 后加机制、调阈值或删种子；C1–C7 失败如实记失败。

## 6. 设计探索披露（诚实记录：仅用 canon 101/201/301 与 00.21 诊断结果，dev/holdout 从未运行）

1. **00.21 诊断口径（420 案例，canon 101/201/301）里的候选筛选**（canon 设计探索，非正式实验）：
   - E0 基线 2SLS（D0）：TP=32 / FP=0 / FN=4；
   - E1 共因子对差分（符号定向）+ 全干净 lag1–2 控制（**只用 do 回合**）：TP=33 / FP=0 / FN=3（FN = P3 6←4，三 seed 均 |t|=1.61）→ 满足 00.21 规则（FP=0、FN<4、TP≥32）；
   - 消融：lag1-only 控制 36/3/0（FP：P3 6←1 |t|=4.04）；lag2-only 36/6/0；无其他干净控制 36/6/0 → 控制集取「所有干净节点 lag1+lag2」。
2. **为什么只靠 do 回合还是不行（t 塌缩）**：P3 中 d(t−1) 与 x4(t−2) 样本相关系数 −0.90（lag1 边 7←4 的 0.4 权重让 x7(t−1) 含 0.4·x4(t−2)）→ 近共线，do 回合仅约 197 行 → t 从总体约 5 塌到 1.61。
3. **被动池合并（设计探索中的修正）**：对差分方程里 u(t) 恒等抵消（与是否干预无关），因此把学习器拟合的被动窗口并入 OLS。canon 单算（同口径）：
   - 被动窗口单算：P3 j=4 的 t = 14.05（seed101）/ 11.43（seed201）；P1 j=4 的 t = −9.58（101）/ −12.75（201）；
   - 被动+do 合并：P3 j=4 的 t = 18.96（101）/ 17.73（201）；P1 j=4 的 t = −19.92（101）/ −21.56（201）。
4. **端到端 canon 检查（stream 口径：`adapt_triggered_adaptive_v8` vs `v7`，C3 101/201/301 × P1/P2/P3）**：
   - 仅 do 回合版本：P1 canon 3/3 完美（201 的 7←4 修复，pair t=6.31）；P3 仍 3/3 漏 (1,6,4)（|t|=1.61）；
   - 被动合并版本：canon 9/9 全部 F1=1.0（19/0/0，FP=0），`pair_nodes=[6,7]`，`n_pair_tests=6`，`max_abs_pair_t` = 17.19（101 P1）/ 17.19（101 P3）/ 18.98（201 P1）/ 15.29（201 P3）/ 20.15（301 P1）/ 13.96（301 P3）；P2 三例为被动相位（`n_pair_tests=0`）；
   - 该检查在 dev/holdout 之前完成；协议冻结后不再改 v8 代码的任何数值逻辑。
5. **风险提示**：dev/holdout 上 s 未必恰有 2 个高可疑节点；若 |susp|≠2 则通道不启用（退化为 v4，如实计入 H22d 清单）；若 s 把干净节点误标成高可疑，可能触发误启用（如实报告）。H22c 失败按 C4 如实记，不回改判据。