# AX-MATH-00.24-DIAG-01 诊断协议 v0.5（自包含版，取代 v0.1–v0.4）

状态：`DRAFT_FOR_GPT_AND_DEEPSEEK_REVIEW_NOT_FROZEN`　|　日期：2026-12-28　|　作者：豆包（主实现与主执行）
范围标签：**diagnostic-only / non-confirmatory**（不得当作 calibration / validation / holdout 证据，不得用于修改任何阈值或判决规则）
响应：GPT 第 10 轮 8137260608（v0.5 修订指令 P1–P7）、GPT 第 9 轮 8137184232、DeepSeek 第 10 轮 8137166668（G-01/G-02/G-03、P-01..P-04）、DeepSeek 第 11 轮 8137222964（v9 源码 8 行真值表与合并公式）。
授权级别：**L0/L1**（只改文档/协议/代码/静态审查；未运行 pytest/oracle/smoke/benchmark/诊断/新种子；未读取盲复核结果；holdout 封存）。

## 版本历史
- **v0.1**（Issue #1 8136555851）：阶段 A 环境清单 + B/D 初稿。
- **v0.2**（8136742823）：按 GPT 6+5 阻断项修订（独立 oracle、RSS 尺度、pinv/秩/df、确定性三层、混合容差、公平性能；D1 FP 分列、D2 配对、D3 四条件、D4、D5 manifest）。
- **v0.3 补充**（8136754658）：D1 四类逐边记录 + 分通道混淆矩阵；D1-N4 全边统一诊断设计。**v0.3 文件版**：分支 `work/ax-math-00-24-diag01` c9113d1 起合并成文。
- **v0.4 文件版**（055ce0e2）：M1–M4 文档闭合（旧 manifest v0.3 作废）。
- **v0.5 本文件**：一次性处理 GPT 8137184232/8137260608 P1–P7 与 DeepSeek R10/R11：
  1. P1：合并公式统一为 `merged = pair_hit if (in_susp and pair_evaluated) else v3_hit`；pair 未评估时 `pair_hit = null`（JSON null，禁止用 False 伪装）；8 行真值表唯一确定；`merge_rule_expected / merged / merge_rule_violation` 在全部合法状态有定义并有测试。
  2. P2：新增真实 v9 run adapter（`aionx/diagnostics/diag01_v9_adapter.py`）记录两轮 picks/sub/输出/prune/自环/S_final；评估总体 U_v3/U_pair_eval/U_merged 全部由真实 run 的实际评估集合构造；三套 mask 与逐边记录集合自动断言相等；未评估边绝不填 False/TN 凑分母。
  3. P3/P4：`v3_overridden` 成为独立分类状态；新增 `not_pair_evaluated`（i∈susp 且 pair 未评估，按 v3 正/负保留判决）与 `not_evaluated`（v3 本身未评估，排除出 U_v3）；三套独立混淆矩阵 + evaluated/分母/排除原因；`fp_breakdown`（含 `fp_neither` 断言为 0）与 run 级 `fp_from_pair_runs` / `fp_from_2sls_runs`。
  4. P5：新增独立 validator `protocol/validate_seed_manifest.py`（不 import 生成器、不调用 `build_manifest()`），从原始 JSON 字节重算全部计数/映射/零交集/blind/canonical/SHA-256/Git blob SHA-1；测试含删除、重复、改 i0/i1、伪造 assertions、篡改哈希等拒绝用例。
  5. P6：静态逐边 fixture（D=5，20 条边）覆盖 8 行真值表与 7 个状态，手算三套矩阵并重建 mask 集合相等。
  6. P7：N4 分析 schema 强制 `*_evaluated` 字段与 hit 类型，未评估不默认 False、不入分母；适配器记录 round1/expanded 覆盖优先级、重复 source、未选 source、pair 无效回归、prune 与自环边界。
  7. 修正文件头 v0.3/v0.4 残留；README/协议/manifest/哈希类型（文件 SHA-256 vs Git blob SHA-1）统一标注；同 commit 绑定。
- 与更早版本不一致之处，一律以本文件为准。

## 1. 不可变边界
- 00.24 v1.2 validation-dev 维持 protocol-deviating failed run / strong failure signal；00.24 未通过；M0-A 暂停；M0-B/C/D/E 未验收。
- 种子 500001+100i（calibration）与 530001+100i（validation-dev）已消耗永久作废不复用；560001+1000i holdout 继续封存不跑；400001 pilot 不作确认性证据。
- 不修改任何既有阈值/估计量/旧协议；不写 main；不申请 merge；不做确认性推断。
- 所有诊断结果只报 **conditional-on-M**（M 在观测数据上确定、置换固定）；无条件全流水线 FWER 需另立协议。
- 当前授权 L0/L1：协议冻结前禁止运行 pytest、oracle、smoke、性能基准、任何诊断矩阵或新种子实验；也禁止读取/运行 deepseek_blind 结果。本轮实际执行过的命令只有本地 `python3 -m py_compile`（纯语法检查，不导入执行模块逻辑、不跑测试/实验），如实声明。

## 2. M1：合并语义、逐边记录与三套混淆矩阵（硬性）

### 2.1 合并规则（v9 源码事实 + 协议定义）
设 `susp = {k : s[k] ≥ ac_tau}`，`m=|susp|`。v9 `audit_edges_v6` 的实际控制流（`aionx/primitives/adaptive_budget_v9.py` L96–143）：
1. 先调用 `audit_edges_v3`，对每个被审计源 j 的每条有向 lag2 边写入 `v3` 初始判决 `S_new[1,i,j]` 并记 `log[(d,i,j)]`；
2. pair 通道仅在 `L==2 且 lags==(1,2) 且 s 非 None 且 m≥2` 时启用；对每个被该轮传入的源 `j∉susp`：对 susp 内无序对 `(a,b)` 做共因子对差分检验，得 `t_ab`，成员 `i∈susp` 的方向证据 `e_i=best[i]=max_{b≠i}{t_{i,b}, -t_{b,i}}`；
3. 只有 `best[i]` 有限（至少一个 pair 回归有效）时才覆盖 `S_new[1,i,j] = (best[i] ≥ t_threshold)` 并写 `log[(1,i,j)]=best[i]`；若 `best[i]` 非有限则 `continue`，**保留 audit_edges_v3 写入的 v3 判决**；
4. 被传入的源 `j∈susp` 直接 `continue`，不产生任何 pair 覆盖（pair 通道不评估这些边）。

据此协议写死（对每个被审计源 j 的每条 i≠j 边）：

`audited_decision = pair_hit if (in_susp and pair_evaluated) else v3_hit`
`merged_actual = S_final[1,i,j]`（真实 run 的最终矩阵，含 prune 与自环后处理）
`merge_rule_expected = False if pruned else audited_decision`（prune 层：被 prune 删除的边无论 audit 判什么，最终必为 False）
`merge_rule_violation = (merged_actual != merge_rule_expected)`

- `pair_evaluated = 1` 当且仅当该边在真实 run 的该源所属轮次调用中进入 pair 评估并得到有限 `best[i]`（即有 `log[(1,i,j)]` 有限值）；此时 `pair_hit = (best[i] ≥ t_threshold)` 必为布尔。
- `pair_evaluated = 0` 时 `pair_hit` 必须为 **JSON null**（内部为 `None`），不得写 False（False 表示 pair 实际判负）。
- `v3_evaluated = 1` 当且仅当源 j 在本次真实 run 中被审计（位于 picks_round1 或 picks_expanded）；不在 U_v3 的边记 `v3_evaluated=0`、`v3_hit=null`、`pair_evaluated=0`、`pair_hit=null`、`merged=null`，**不进入任何混淆矩阵与分母**。
- `merged_actual` 取自真实 run 的最终 `S_final[1,i,j]`（含 prune 与自环后处理之后）；`audited_decision_expected` 为不加 prune 的审计合并公式结果，`merge_rule_expected` 再叠加 prune 层（`pruned=True` 时强制 False），`merge_rule_violation = (merged_actual != merge_rule_expected)`。任何 violation 都必须逐边落盘计数，不得静默修正。
- **prune 后处理（DeepSeek 第 12 轮 8137328427 补充，P2 增强）**：生产 v1.2 驱动传入 `prune_delta=PRUNE_DELTA=10.0`，v9 内 prune 启用（round1 保护 picks_r1，expanded 后保护 picks_r1∪picks_exp）。`prune_passive_columns` 只删 `j ∉ protected_cols` 的交叉边，因此**最终的 U_v3 边（源均被审计）在正常情况下不会被 prune 删除**；但协议仍按「merged 以 S_final 为准」记录，并在逐边字段加 `pruned`(bool)、`prune_margin`(float|null)、`audited_decision_expected`，在 execution 中记录 `pruned_lag2_edges`（lag2 交叉且 d=1 的 `[[i,j,margin],...]`）。若出现 U_v3 内 `pruned=True`（保护集异常/上游改动），逐边如实记录：category 仍按审计通道状态（prune 是独立布尔字段，不是第七类），`merge_rule_expected=False`，`decision_source="pruned"`；fixture 专门覆盖该情形。`fp_breakdown` 在 S_final（prune 后）上做，故被 prune 的假边不计 merged FP。prune 掉且源未被审计的边落在 `source_not_audited`，不进入 U_v3。
- 说明：v9 源码只保证 pair 覆盖写入 lag2 矩阵第 1 行（lag=2）；lag1 由 v3 ΔBIC 写入，不在本协议逐边范围内。

### 2.2 8 行穷举真值表（所有合法状态）
| # | in_susp | pair_evaluated | pair_hit | v3_hit | merged | 类别 category | 说明 |
|---|---|---|---|---|---|---|---|
| 1 | T | T | T | T | T | `both` | pair 覆盖判正，v3 亦判正 |
| 2 | T | T | T | F | T | `pair_only` | pair 覆盖判正，v3 判负 |
| 3 | T | T | F | T | F | `v3_overridden` | pair 判负覆盖 v3 判正；最终 merged=0，不是 merged FP |
| 4 | T | T | F | F | F | `neither` | pair 覆盖判负 |
| 5 | T | F | null | T | T | `not_pair_evaluated` | pair 未评估（best[i] 非有限等），保留 v3 正判 |
| 6 | T | F | null | F | F | `not_pair_evaluated` | pair 未评估，保留 v3 负判 |
| 7 | F | F | null | T | T | `v3_only` | i∉susp，pair 不评估，v3 正判 |
| 8 | F | F | null | F | F | `neither` | i∉susp，pair 不评估，v3 负判 |

- 上表 8 行描述 **audit 层**（`audited_decision_expected`，prune 之前）；叠加 prune 后，若该边 `pruned=True` 则最终 `merged=False`（见 §2.1 prune 段）。`pruned` 是独立布尔字段，不新增 category。
- 分类集合（互斥、覆盖全部合法边）：`pair_only, v3_only, both, neither, v3_overridden, not_pair_evaluated, not_evaluated`。其中前六类为 GPT 8137260608 P3 要求的独立状态；`not_evaluated` 仅用于 `v3_evaluated=0`（源未被本轮审计，边在 U_v3 之外）。第 5/6 行同属 `not_pair_evaluated`，但逐边记录必须同时保存 `v3_hit` 与 `raw_channel_state`（如 `pair=NA,v3=1,merged=1`），分类字段 `category` 与最终 `merged` 状态分开，不得只靠标签承载正负。
- 非法状态（实现中必须 `raise`，测试覆盖）：`pair_evaluated=True` 但 `pair_hit=None`；`pair_evaluated=True` 但 `in_susp=False`；`pair_evaluated=False` 但 `pair_hit` 非 null；`v3_evaluated=False` 但 `v3_hit` 非 null 或 `pair_evaluated=True`；`v3_evaluated=True` 但 `v3_hit=None`。
- 逐边必须同存：`family, seed, source_j, target_i, in_susp, v3_evaluated, pair_evaluated, merged_evaluated, pair_hit, pair_score_best_i, v3_hit, merged, merge_rule_expected, merge_rule_violation, decision_source, raw_channel_state, category, truth_label, TP/FP/FN/TN(按各通道掩码), difficulty_flags`。
- 禁止由 susp 成员关系反推通道命中：`pair_hit/v3_hit/merged` 必须分别取自真实执行输出（merged 取 S_final），并校验 `merge_rule_violation == 0`（例外必须落盘计数）。

### 2.3 评估总体与三套混淆矩阵（分母精确定义）
- `D` 随 family 而定：N0/N1/N2/N3/N5/N6/N7 为 `D=8`，N4 为 `D=12`（修正 v0.4 P-01 的 D=10 笔误）。`U_all = {(i,j): i≠j, 0≤i,j<D}`，`|U_all| = D(D−1)`（D=8 时 56；D=12 时 132）。自环 `(i,i)` 不在 U_all，由 v9 自环深滞后通道处理并记录在 `self_loop_decisions`。
- 以下集合**全部由真实 v9 run 执行记录构造**（adapter 输出），不得用全量 `inter_by_node` 单次假设调用代替：
  - `U_v3 = {(i,j) ∈ U_all : j ∈ audited_sources}`，`audited_sources = picks_round1 ∪ picks_expanded`（本次真实调用中 audit_edges_v6 实际收到的源集合）；v3 通道对每个被审计源 j 的每条边（含 j∈susp 的源列）给出判决。
  - `U_pair_eval = {(i,j) ∈ U_v3 : i∈susp, j∉susp, (i,j) 在该源所属轮次的 log[(1,i,j)] 中为有限值}`，即 pair 通道实际完成有效得分的边。
  - `U_merged = U_v3`（merged 对每条被审计边有定义，pair 未评估时回退 v3）。
- 被排除在 U_v3 之外的边（`source_not_audited`）与在 U_v3 内但不在 U_pair_eval 的边必须逐类计数 `excluded_reason_counts`：`source_not_audited`（源未被本轮审计）、`pair_not_in_susp`（i∉susp）、`pair_source_in_susp`（j∈susp）、`pair_susp_lt2`（m<2）、`pair_channel_disabled`（L≠2 或 lags≠(1,2)）、`pair_regression_invalid`（j 被审计且满足其他条件但该 i 的 best[i] 非有限/无 log）、`pair_not_evaluated_other`。恒等式：`sum(excluded_reason_counts) + |U_pair_eval| = |U_all|`。
- 三套独立混淆矩阵：
  1. **M_pair**：分母 `den_pair = |U_pair_eval|`；pred=`pair_hit`；tp/fp/fn/tn 在该集合上计数；evaluated=`|U_pair_eval|`。
  2. **M_v3**：分母 `den_v3 = |U_v3|`；pred=`v3_hit`；tp/fp/fn/tn 在 U_v3 上计数；evaluated=`|U_v3|`。
  3. **M_merged**：分母 `den_merged = |U_v3|`；pred=`merged`；tp/fp/fn/tn 在 U_v3 上计数；evaluated=`|U_v3|`。
- 每套矩阵必须同时报告：evaluated 数、分母、TP/FP/FN/TN、排除原因及计数；**不得把未评估边填 False/TN/FN 凑分母**。三套分母可以不同（pair 通常更小），报告必须并列且不得声称它们可直接横向比较。
- **集合相等断言**：每套混淆矩阵用掩码构造，掩码边集必须与逐边记录中对应 `*_evaluated=True` 的边集自动断言相等（`edges_to_matrices` 内 `assert set(mask)==set(edges)`）；逐边记录由真实调用清单和真实输出生成。
- 辅助描述（不替代上述三套）：merged 限制在 U_pair_eval 上的矩阵；`U_v3 \ U_pair_eval` 的逐边 TP/FP 计数。

### 2.3.1 `v3_overridden`（独立状态，回应 DeepSeek 8137166668 G-01 与 GPT P3）
- 定义：`v3_overridden := {(i,j) ∈ U_pair_eval : i∈susp, pair_evaluated=1, pair_hit=0, v3_hit=1}`（真值表第 3 行），`merged=0`。它是**独立 category**（不再记为 v3_only，也不再是 `v3_only` 子标签）。
- 定义 `v3_only := {(i,j): i∉susp, v3_evaluated=1, v3_hit=1}`（真值表第 7 行，merged=1）；`not_pair_evaluated := {(i,j): i∈susp, v3_evaluated=1, pair_evaluated=0}`（真值表第 5/6 行，merged=v3_hit）。
- FP 归因规则（写死）：
  - merged 矩阵中该边为 negative（merged=0），**不是 merged FP**，不进任何 `fp_from_*` 分解；
  - M_pair 中该边为 pair negative（按 truth 计入 tn 或 fn）；
  - M_v3 中该边为 v3 positive（truth=0 时计入 M_v3 的 fp；truth=1 时 M_v3 的 tp）；
  - 单独计 `v3_overridden_TP` / `v3_overridden_FP`（按 truth 拆），汇总计 `categories["v3_overridden"]`。
- 与历史复算关系：validation-dev v1.2 中该状态边数须在 DIAG-01 实际执行记录上统计，不得由历史反推；新种子若为 0 也如实报告并保留规则。

### 2.3.2 FP 通道归因（P4）
令 merged FP := `{(i,j) ∈ U_v3 : merged=1, truth=0}`。严格集合表达式：
- `fp_from_pair_only := merged FP ∩ {pair_evaluated=1, pair_hit=1, v3_hit=0}`
- `fp_from_2sls_only := merged FP ∩ {pair_evaluated=0, v3_hit=1}`（按合并规则即 i∉susp 或 `not_pair_evaluated` 中 v3 误报）
- `fp_both := merged FP ∩ {pair_evaluated=1, pair_hit=1, v3_hit=1}`
- `fp_neither := merged FP ∩ {pair_hit 非 1 或 pair_evaluated=0} ∩ {v3_hit=0}` —— 在合并规则下数学上恒为空集（merged=1 必然来自 pair_hit=1 或 v3_hit=1）；实现仍计数并断言 `fp_neither == 0`，其违约即 raise，不得静默省略。
- `v3_overridden` 边 merged=0，不属于 merged FP，也不属于上述任何分解；其贡献只在 M_v3 与 v3_overridden_TP/FP 中体现。
- run 级归因：对每个 family×seed run 计 0/1 标志：`fp_run = 1[fp_merged_total>0]`、`fp_from_pair_runs = 1[fp_from_pair_only + fp_both > 0]`、`fp_from_2sls_runs = 1[fp_from_2sls_only + fp_both > 0]`；并在各 run 内附 `fp_from_pair_only / fp_from_2sls_only / fp_both` 计数。聚合时报告三标志的出现 run 数及各自占比的分母（活跃 run 数）。
- 恒等式断言：`fp_from_pair_only + fp_from_2sls_only + fp_both + fp_neither == fp_merged_total`。

### 2.4 历史复算中的 v3-only 反例（历史归因，不是新诊断结果）
- validation-dev 现有结果 JSON 的只读复算（DeepSeek 第 4/5 轮与豆包核对一致）：活跃 run 的 lag2 假边共 479 条，其中 478 条目标 i∈susp（仅说明「具备 pair 写入资格」，不能证明由 pair 独立产生），1 条为目标 i∉susp 的边：**N7, seed 533001, 边 (3,1)**，按 v9 路径只能由 v3/2SLS 通道写入 → 记为历史复算中的 **v3-only 反例**。
- 该反例仅用于说明 v3 通道也必须校准，不代表新诊断矩阵结果，不得用于回写 v1.2 或推断新种子表现。

### 2.5 P7：真实 v9 执行路径、adapter 与重放校验
`aionx/diagnostics/diag01_v9_adapter.py`（本轮新增，未执行）：
- `run_v9_with_trace(...)` 先真实调用 `adapt_triggered_adaptive_v9(...)`，再用 `_replay_v9_with_trace(...)` 精确复刻同一控制流并采集 trace；随后逐项核对并输出 `verification` 布尔表：`S_equal`（`np.array_equal(S_real, S_replay)` 逐位/逐边）、`stage_equal`、`audit_equal`、`picks_round1_equal`、`picks_expanded_equal`、`n_pair_tests_equal`、`self_loop_equal`、`audit_log_equal`、`n_pruned_equal`、`pruned_edges_equal`。任一不相等则 `raise RuntimeError`，不产出 execution；不得在 verification 失败时声称等价。
- trace 记录字段：`D, L, lags, audit_triggered, s, ac_tau, audit_t, picks_round1, picks_expanded, stage, rounds[], S_final, self_loop_decisions, audit_log, pruned_edges, n_pruned, n_pair_tests_total, max_abs_pair_t, n_iv_tests, certified_round1, coverage_forced`。
- 每轮记录（`rounds[r]`）：`round`（1 或 2）、`sources`（该轮 audit_edges_v6 实际收到的源键列表 = sub1/sub2 keys）、`merged_lag2`（该轮 S 的 lag2 切片）、`v3_lag2`（同一源子集单独调用 audit_edges_v3 的初始 lag2 判决，纯函数重算，不修改 learner）、`log_lag2`（该轮 log 中 d=1 的 `(i,j)→best[i]`）、`n_pair_tests`、`pair_nodes`、`n_tests`。
- 两轮调用与覆盖优先级：round1 源 = `picks_round1`；expanded 源 = `picks_expanded`（v9 条件 `j not in audited and (s[j] < ac_tau or j in doubt_cols)`，故正常不会与 round1 重复）。若未来上游改动使同一源重复出现：`by_j` 按 round1→expanded 顺序后写覆盖，即 **expanded 优先**；`S_final` 列替换 `S_final[:,:,j]=S2[:,:,j]` 亦为 expanded 覆盖 round1；协议与 adapter 均按此优先级记录。未被选择的源：不进 audited_sources，边记 `source_not_audited`，不参与 U_v3/U_pair_eval/U_merged。
- pair 无效回归：`best[i]` 非有限时 v9 `continue`，不写 S 也不写 log（保留 v3）；adapter 只把 `log_lag2` 中有限值的边标 `pair_evaluated=True`，其余 i∈susp 边归 `not_pair_evaluated`（真值表第 5/6 行），对应 excluded reason `pair_regression_invalid`（或其他更具体原因）。
- prune：生产 `experiments/ax_math_00_24_v12.py` 传入 `prune_delta=PRUNE_DELTA=10.0`（v2 常量），prune 在 v9 内启用；adapter 在 round1、expanded 及 passive 分支记录 `pruned_edges`/`n_pruned` 并与真实 run 相等性核对；最终 `S_final` 是 merged 的唯一权威来源；prune 删除的边逐边记 `pruned=True`/`prune_margin`，`merge_rule_expected` 叠加 prune 层（被删边强制 False，见 DeepSeek R12 与 §2.1），category 仍按审计通道状态，不静默改规则。
- 自环后处理：v9 在两轮证据合并 `own_all` 后写 `S_final[d,i,i]` 并存 `self_loop_decisions`；自环不计入 U_all/U_v3，只在 execution 中保存。
- `execution_from_trace(trace)` 产出 execution：`D, L, lags, s, ac_tau, susp, t_threshold, audit_triggered, stage, picks_round1, picks_expanded, audited_sources, v3_lag2_hits, merged_lag2_hits, pair_evaluated_edges, pair_scores, excluded_reason_counts, self_loop_decisions, n_pair_tests_total, S_final`。`merged_lag2_hits` 直接取自真实 `S_final[1]`（非审计源列不作数）；`v3_lag2_hits` 取自每轮 `v3_lag2`；`pair_evaluated_edges` 仅来自每轮 `log_lag2` 的有限值。
- 声明边界：adapter/重放本轮**未执行**（L0/L1），不得把静态代码视为已验证等价；等价性只有真实运行且 verification 全 True 时才成立。当前不运行任何真实 run。

### 2.6 P6 静态逐边 fixture（手算表）
`aionx/diagnostics/diag01_static_fixture.py`（D=5，audited_sources={0,1,2,3}，susp={2,3,4}，U_v3=16 边，pair_evaluated=6 边，未审计边 4 条）：
- 设计覆盖：真值表 8 行全出现；7 个 category 全出现；`not_pair_evaluated` 含 v3 正/负两种（各 2 条）；`v3_overridden` 1 条；另含 1 条 prune 删边（(4,1)，`pruned=True, prune_margin=2.5, audited_decision_expected=True, merged=False, decision_source="pruned"`，category 仍为 both），用于验证 audit→prune 差异（DeepSeek R12）。
- 逐边（不依赖随机数、不调用真实实验路径）类别分布：`both=2, pair_only=2, neither=4, v3_overridden=1, not_pair_evaluated=4, v3_only=3, not_evaluated=4`（合计 20 = D(D−1)）；`pruned=1`。
- 手算矩阵（lag2，truth 见 fixture 源码；16 条 U_v3 边）：M_pair tp=2 fp=2 fn=1 tn=1 den=6；M_v3 tp=4 fp=4 fn=5 tn=3 den=16；M_merged（S_final，含 prune）tp=5 fp=3 fn=4 tn=4 den=16（(4,1) 由 FP 变 TN）。
- `v3_overridden_TP=1, v3_overridden_FP=0`；`fp_breakdown: fp_from_pair_only=0, fp_from_2sls_only=2, fp_both=1, fp_neither=0, fp_merged_total=3`；run 级 `fp_run=1, fp_from_pair_runs=1, fp_from_2sls_runs=1`。
- 排除原因：`source_not_audited=4, pair_not_in_susp=6, pair_source_in_susp=4`（合计 14；14+6=20）。
- 测试断言逐项等于手算值，并由 edges 重建三套 mask，断言 mask 边集 == 逐边 `*_evaluated=True` 边集；重复边、自环、非法状态、掩码不一致均 raise。

## 3. 阶段 A：原始环境证据（分支内文件 + 哈希清单）
- `evidence/environment/20261228T0226Z/`：16 文件（原始采集 2026-12-28T02:26:59Z）。`sha256sums.txt` 覆盖 15 个数据文件，文件自身 sha256=`314e11128c777013bea0a560f94d363ffac3fbcd3942d003cc9dfc400a163b9b`。
- `evidence/environment/20261228T0232Z_recheck/`：8 文件（提交前重采 2026-12-28T02:31:57Z：GPU/磁盘/内存/进程/主机名）。`sha256sums.txt` 覆盖 7 个数据文件，文件自身 sha256=`b23fe8ff4db916871e6a8b6f245e445bf1f3b7ce344f9e4eef0b2bcbe4087966`。
- `evidence/environment/COLLECTION_COMMANDS.md`：采集命令记录，sha256=`2843e3ce56cefd130b770fa0eb83e1c6537af4d25a124e8accf427b15796b321`。
- 实测摘要：hostname `autodl-container-54a349a934-b3324943`；RTX 4090 D 24564 MiB，0 used / 0%（重采 28°C，19.65W/425W）；驱动 580.105.08；`/` overlay 30G 剩 29G；`/root/autodl-tmp` /dev/md0 xfs 50G 剩 16G（69% used）；256 逻辑核 AMD EPYC 9754；RAM 755GiB；Python 3.12.3、numpy 2.3.2、torch 2.8.0+cu128（cuda_available True, cap (8,9)）、pytest 9.2.0；scipy/cupy/numba/pandas/pyarrow 缺失；`pip_freeze.txt` 180 包（依赖锁，sha256 `b6a605bb6d1d106aa268be918200cf222b246f4774fa23725dae199d9fb869d6`）。
- 证据说明（如实）：`os_release.txt` 内容为 `lsb_release: command not found`（采集命令失败输出，原样保留）；`env_thread_vars.txt` 显示变量名为空值。运行前必须重新采集并核对空间/挂载/GPU 占用，不依赖快照。

## 4. 阶段 B：实现与数值

### B1 双路径与独立慢速 CPU oracle（硬性）
- `aionx/diagnostics/diag01_oracle_slow.py`（草稿已写、未执行）：不导入 `aionx.primitives.*`（`pair_diff_se`/`pair_diff_se_v12`/`adaptive_budget_*`），不复用充分统计量；独立 Python 行循环构 X/y（y=x_a−x_b；X 行 `[d(t−1), x_j(t−d) ∀d, x_c(t−d) ∀c∈ctrl ∀d, 1]`；t=mx..T−1，mx=max(lags,2)，k=1+lags.index(lags[-1])）；受限拟合显式 `np.linalg.lstsq(X0,y,rcond)`；每次 permutation 显式构造 `y*=X0γ̂+s_g·e0` 再 `lstsq` 重拟合完整模型；SE 用显式 `pinv(X'X, rcond)`；df=max(n−p,1)，另报 `n−rank(X)`。
- 现有闭式/GPU 路径只作被测实现，不充当 oracle；`rcond`、`rss_tol_rel` 必须显式传参，不设默认值。

### B2 RSS 尺度相关处理（禁止静默截断）
- `yy_scale=Σ y*²`；`rss_raw` 由残差平方和直接计算。三分支：`bad_negative`（rss_raw < −tol_rel·yy_scale → 立即 raise 并落盘）；`floor_triggered`（0≤rss_raw<tol_rel·yy_scale → 记 floor_mask、保留原值、单列计数，q95 不计算并标 flagged）；`ok` 才作有效。各 family 报 yy_scale、负 RSS 数、触发数。

### B3 pinv / 秩 / 自由度
- 记录求解器、rcond（候选）、numpy/torch 版本、完整奇异值谱、cond(X)、数值秩 count(s>rcond·s_max)、X 与 X0 秩、pinv 丢弃奇异值数；df=max(n−p,1)，另报 n−rank(X)；GPU 路径不得自切 df。

### B4 确定性三层声明
1. 同设备同环境同输入同 seed：逐位一致（否则报告非确定算子）；
2. CPU FP64 vs GPU FP64：仅在预注册容差内一致，不承诺逐位；
3. 跨驱动/CUDA/torch/BLAS：只记录版本与结果，不作一致性承诺。记录 CUBLAS_WORKSPACE_CONFIG、线程变量、确定性开关、TF32 状态。

### B5 混合容差（全部候选）
- 判据 `|err| ≤ atol + rtol·|ref|`；候选 atol=1e-9、rtol=1e-10（candidate_TBD）。报最大绝对/相对误差（近零单列）、分位、阈值附近样本数、判决翻转数（须为 0）。

### B6 公平性能
- CPU：单线程 + 16/32 进程基线（不 256 核全开）；GPU：端到端含数据生成、CPU 预处理、H2D/D2H、同步、预热、编译，报冷启动/稳态/峰值显存；不以 kernel-only/GPU 利用率替代端到端；CPU 更快则记录并做 crossover。

## 5. 候选常数（全部未冻结）
`protocol/candidate_constants.json`：`status=CANDIDATE_NOT_FROZEN`；`rcond=1e-15 (candidate_TBD)`、`rss_tol_rel=1e-12 (candidate_TBD)`、`atol=1e-9, rtol=1e-10 (candidate_TBD)`；`cluster_effective_clusters_note`：P+1=17（16 passive + 1 do(j) 块），不声称 CR0 渐近成立，仅探索性；`conditional_on_M=true`。任何数值在正文出现仅作候选，须先过尺度/病态/跨环境测试后才能申请冻结。

## 6. 阶段 D：诊断矩阵

### D1 逐项一致性审计 + 双通道逐边记录
- 每回归落盘字段：family、seed、j、pair(a,b)、行索引、X/X0 列顺序摘要、y、k=2、n、p、rank(X)、rank(X0)、奇异值谱、cond、rcond、pinv 丢弃数、β、r、σ²、df、SE、t、max|t|；置换端：Uh、E_g、c0、d_g、符号矩阵及 RNG 元数据、每次 permutation 的 Tmax/分位。
- 独立复算脚本不导入被测 GPU/闭式函数；容差候选 ≤1e-10（以 B5 冻结值为准）。
- 双通道逐边记录与三套混淆矩阵按 §2 执行，不得由 susp 成员关系反推通道结果；执行入口必须使用 `run_v9_with_trace`（真实 v9 + 验证通过的重放 trace），不得使用全量 inter_by_node 的假设路径代替。
- **D1-N4**（P7 schema）：输入逐边记录必须是 v0.5 schema，强制字段 `merged_evaluated/merged`、`pair_evaluated/pair_hit`、`v3_evaluated/v3_hit`（布尔 evaluated；未评估时 hit 必须为 None；evaluated=True 时 hit 必须为 bool）。`aionx/diagnostics/diag01_n4_analysis.py` 的 `_eval_state` 对缺失/类型错误/NA 伪装一律 raise `ValueError`；**未评估边不得默认 False，不进入该通道分母**。对全部 family×seed×source j×target i×pair 统一输出 FP 计数、分母与 Wilson 区间（按 §2.3 的 U_v3/U_pair_eval/U_merged 分别给分母）；`(9,7)` 为预先列明的描述性对比，不单边扩大检验；记录列相关性/cond/奇异值谱/秩/pinv 丢弃；在新诊断种子上若集中消失→报偶然波动，稳定复现也只作机制证据。

### D2 三条估计量成对比较
- IID-OLS（现行 v9 `pair_diff_lag_t` 口径）；HAC（Newey–West Bartlett，band=4，仅 episode 内累加，df=n−p）；episode-cluster（CR0，无小样本修正）。每条路径观测统计量与置换统计量必须同公式；cluster 有效簇数约 17，标探索性不作确认性；HAC 不跨 episode 拼接。

### D3 噪声机制与四条件拆解
- 生成方程（取自 `null_families.py`）：u_t=0.8u_{t−1}+ν_t；x_t=λu_t+0.1ε_t+A1x_{t−1}+A2x_{t−2}（A2=0，lag2 全空）；三阶段 rho=[0.7,0,0.7]，burn-in 60，episode 长 201；被动回合 x_obs=x+σ_obs·η（全节点全时刻）；干预回合 do(j) 先加噪再把 j 重置为 ±1（无噪声）。
- 四条件：none（X、y 均干净）、x_only（仅 X 用加噪观测，y 用干净差）、y_only（仅 y 用加噪差，X 干净）、both（σ_obs=0.1）；另跑整体 σ_obs∈{0,0.1,0.3}。全部 diagnostic-only。

### D4 块结构 / 可交换性压力测试
- 优先 n_do_ep=1 vs 4（m=2,4）；压力类型：对称高斯、偏态、重尾 t(df=3)、异方差、时变方差、离群 episode×5、passive-vs-do 块异质；两方向：m=2 下 G∈{8,16,32,64}；G=16 下 m∈{2,3,4,6}（pairs=1/3/6/15）。只报有限仿真范围。

## 7. （保留）阶段 E 自动测试规范（冻结后落地；当前未运行）
- 已写静态契约测试（`tests/unit/test_diag01_contracts.py` v0.5，**未执行**）：
  - oracle：不 import aionx、显式 `np.linalg.lstsq`；
  - manifest validator：独立于生成器（AST 无 make_seed_manifest import / 无 build_manifest 调用）、接受当前 manifest+sha、拒绝缺 seed/重复 seed/改 i0-i1/伪造 assertion/未知 assertion 键/错 sha/非 canonical bytes/篡改 blind 声明；
  - P1：8 行真值表逐行、5 种非法状态 raise、非法 merge 语义 raise；
  - P6：fixture 手算逐项相等、mask 集合==逐边集合、重复/自环边 raise、类别与 v3_overridden 断言；
  - P7：N4 缺字段 raise、NA 不得当 False、未评估不入分母、evaluated=True 必须 bool hit；adapter `execution_from_trace` 纯函数用例（不发真实 run）覆盖 audited_sources/U_v3/pair_evaluated/excluded/schema/merge_violation==0；
  - 元数据：生成器头为 protocol v0.5；candidate constants 标 candidate_TBD。
- 待补（后续代码，未实现）：CPU/GPU 固定输入一致性、batch size 不变性、RNG 重复确定性、秩亏/共线/极端尺度/NaN/Inf、OOM 降 batch、checkpoint+event log+replay、文件哈希/manifest 完整性、干净环境一条命令 smoke/子集复现；以及真实 v9 run 下 adapter verification 全 True 的端到端用例。

## 8. 阶段 E 交付物与停止条件
- 六件套：protocol/、src/（aionx/diagnostics）、tests/、runs/、logs/、reports/；绑定 commit SHA、环境锁（pip_freeze）、manifest hash、命令、文件哈希；改动出新版本不覆盖。
- 停止条件继承 GPT 8136496268 第 8 节：超容差、声明确定性却出现不可解释差异、observed/resample 口径不一致、已知零分布 FWER 明显失控、种子泄漏/复用/覆盖/事后改协议、OOM/崩溃结果不完整仍报成功、结果无法绑定 commit/环境 → 立即停止并保留现场。

## 9. 种子清单 v0.4（manifest 内容不变，独立 validator 补齐）

### 9.1 文件与哈希（**哈希类型明确标注**）
- `protocol/seed_manifest.json`：`DIAG-01-v0.4`，canonical JSON，22,950 bytes；**文件 SHA-256**=`48380024f0507af212d862c080d55a7e2e2acb53c0849cd78d7e0e0251640398`；**Git blob SHA-1** 由 `protocol/validate_seed_manifest.py` 计算（`sha1("blob <len>\0"+raw)`），值与提交后 README 登记一致。
- `protocol/seed_manifest.sha256`：内容为 `<文件 SHA-256>  seed_manifest.json`；**文件 SHA-256**=`73f3630b36f5419676bb0385cfca6bff4e4d5bfac5d4d8b40e2071b475e45988`。
- `protocol/validate_seed_manifest.py`（P5 新增，不 import 生成器）：从原始 JSON 字节独立重算 79 cells / 1460 assignments / 85 unique seeds、每 block 的 unique/rule/cells 覆盖/assignments、块两两零交集、与 400001、440001、500001+100i、530001+100i、560001+1000i 零交集、deepseek_blind 5 unique seeds [730001..730401]/8 families/40 assignments/`doubao_must_not_run=True`、canonical bytes、manifest 文件 SHA-256、可选 Git blob SHA-1、assertions 12 键全部独立重算且禁止未知键；CLI `--manifest --sha-file --git-blob-sha1`。
- 所有哈希引用（协议/README/评论）必须标注来源类型：`文件 SHA-256`（`sha256sum`）或 `Git blob SHA-1`（`git hash-object`），不得混用。

### 9.2 分块计数（manifest 内容未改，与 v0.4 相同）
| block | cells | cell-seed assignments | unique seeds | seed 规则 | 用途 |
|---|---|---|---|---|---|
| core_noise_sigma | 24（8 family×3 σ） | 480 | 20 | 700001+100i, i=0..19 | D1/D2/D3 core 与 σ 扫描 |
| noise_decomposition | 32（8 family×4 噪声位置） | 640 | 20 | 710001+100i, i=0..19 | D3 EIV/响应噪声拆解 |
| block_structure | 9（G∈{8,16,32,64}×m=2；G=16×m∈{3,4,6}；G=16×m∈{2,4}×n_do_ep=4） | 180 | 20 | 720001+100i, i=0..19 | D4 块数/检验数/多干预回合 |
| distribution_stress | 6（skew, heavy_tail_t3, heteroskedastic, time_varying_var, outlier_episode_x5, block_heterogeneity_passive_vs_do） | 120 | 20 | 740001+100i, i=0..19 | D4 分布/块压力 |
| deepseek_blind | 8（8 family） | 40 | **5** | 730001+100i, i=0..4 | DeepSeek 程序性盲复核子集 |
| **合计** | **79** | **1460** | **85** | 700001..741901 | 全部 diagnostic-only |

### 9.3 自动校验（生成脚本内断言 + 独立 validator）
- 各 block `seed_values == [base+100*i]`；每个 cell 的 seed 子集 ∈ block `seed_values`；`unique_seeds_used_by_cells == unique_seed_count`（逐块断言）。
- 块间两两零交集；总 unique=85、总赋值=1460、min=700001、max=741901。
- 历史零交集逐项断言：`overlap_with_pilot_400001=0`、`overlap_with_calibration_v12_500001=0`、`overlap_with_validation_dev_v12_530001=0`、`overlap_with_holdout_560001=0`、`overlap_with_historical=0`；`deepseek_blind` 与四历史块零交集。
- 注：v0.3 及更早生成的旧 manifest（sha256 15681b6d…）作废，以 v0.4 的 48380024… 为准。
- 独立 validator 与生成脚本是两套独立实现；validator 不调用 `build_manifest()`，只读提交的 JSON 字节。

### 9.4 deepseek_blind 声明（M3 修订）
- 定义：**8 families × 5 unique seeds = 40 cell-seed assignments（仅 5 个独立 seed：730001, 730101, 730201, 730301, 730401）**。
- 表述规范：禁止写成「40 个独立 seed」，禁止据此宣称统计验收/覆盖率/错误率通过；5 个 seed 的 Wilson 95% 上限（k=0 时）约 0.478，仅适合代码路径与机制盲复核。若需统计性结论，须另立足够样本量的独立确认性计划（当前创建/运行均禁止）。
- 隔离等级：程序性盲复核，非物理隔离（同容器同文件系统）；豆包在解盲前不得访问或运行 730001 段。DeepSeek 已登记子集 manifest sha256 `9cabedd53fe26afb7ae041a773db92bbbecb8bc182a07aa3454c8e1424a9fe0b`、子集 JSON 规范化哈希 `d17b7291bb6a7e5b822e410ccb21da9642abceb32d39fda50647a6c2daeefa7d`，路径 `/root/autodl-tmp/aionx_audit/AION-X_DIAG01/deepseek_blind_review/manifest_subset.json`（审计记录，不消除独立性风险）。**据 DeepSeek 第 10 轮 P-03/P-04：v0.4 manifest 的 cell 结构已变，旧子集哈希 9cabedd5… 不再对应新子集文件；由 DeepSeek 在 manifest 冻结后自行重新生成并登记新哈希，豆包不修改 DeepSeek 文件。**

### 9.5 CRN 与配对差统计口径（M4 修订）
- CRN 来源：同 block 内不同条件复用同一数值 seed（配对随机数）；不同条件独立运行；RNG 派生：主生成 `numpy.random.default_rng(seed)`、置换 `default_rng(seed+7)`；跨 block 不允许复用。
- 报告规则：
  1. 每个 cell 单独报告计数、比率与 Wilson 95% 区间（标注「marginal per-cell，非独立样本合并」）；
  2. 禁止把同 block 多个 cell 当独立样本合并 CI/合并样本量；
  3. 跨 cell 比较只用**同 seed 配对差**：配对单位 = seed（cell-seed 数值）；对两 cell 的公共 seed 集 S，d_s = metric(cell1, s) − metric(cell2, s)（metric 预注册为每 seed 的 FP 边数或 FP 率，二选一须在报告中固定）；报 n_pairs、mean(d)、median(d)、d 的 95% 区间（配对 bootstrap 或精确符号/置换区间，二选一预注册）；
  4. 缺失配对处理：某 seed 在任一 cell 缺失/未评估 → 整对剔除，不作为 0 填补，并报告剔除数 n_dropped 与原因；不评估边的原因分类（源未被审计、pair 回归无效、数值失败等）单列；
  5. 统计单位为 seed；同一 seed 在 8 个 family 间也复用（deepseek_blind/CRN），family 间同样不得当独立样本合并。
- 样本量边界：20 seeds/cell 仅机制诊断，不作 Wilson ≤0.15 验收（n=20,k=0 上限约 0.161）。

## 10. 协议自检：v0.2 正文 vs v0.3 补充 逐项一致性核实（保留）
| 项 | v0.2 正文 | v0.3 补充 | v0.5 处置 |
|---|---|---|---|
| D1 合并规则 | 写「i∈susp 用 best[i]≥阈值覆盖，i∉susp 保留 v3」 | 未展开真值表 | §2.1–2.2 统一 `pair_hit if (in_susp and pair_evaluated) else v3_hit`，pair 未评估 pair_hit=null，8 行真值表唯一确定 |
| D1 逐边字段 | FP 来源分列 | 四类 | §2.2/2.3.1 七状态互斥分类（含 v3_overridden、not_pair_evaluated、not_evaluated）与完整字段；v3_overridden 不进 merged FP |
| 混淆矩阵分母 | 未定义分母 | 提「分通道混淆矩阵」未定义 U | §2.3 由真实 run 定义 U_v3/U_pair_eval/U_merged，三套独立矩阵+分母+evaluated+排除原因+mask 集合相等断言 |
| tol_rel | 正文写成固定阈值 | 未纠 | §5 全部 candidate_TBD |
| 盲复核样本量 | 草案写「40 seeds」 | 未纠 | §9.4 5 unique seeds × 8 families = 40 cell-seed assignments |
| CRN | 仅写复用同 seed | 未展开 | §9.5 cell-wise + 同 seed 配对差 + 缺失配对 + 禁止独立合并 CI |
| manifest 计数 | 只给总数 | 未列分块 | §9.2–9.3 分块 + 独立 validator 重算与篡改拒绝 |

## 11. 当前分支状态与已知差距（诚实声明，供审查定位）
- 分支 `work/ax-math-00-24-diag01`；v0.5 改动文件：`protocol/00_24_DIAG_01_protocol_v0.5.md`（本文件）、`protocol/validate_seed_manifest.py`（新）、`protocol/make_seed_manifest.py`（仅文件头版本字符串由 v0.3 改为 v0.5，manifest 内容不变）、`aionx/diagnostics/diag01_dual_channel.py`、`diag01_v9_adapter.py`（新）、`diag01_static_fixture.py`（新）、`diag01_n4_analysis.py`、`tests/unit/test_diag01_contracts.py`、`protocol/README_COMMIT.md`。哈希见 README（同一 commit 绑定）。
- 本轮实际执行：只有 `python3 -m py_compile` 语法检查（7 个文件，退出码 0），不导入执行模块逻辑、不跑测试。**未运行** pytest、validator CLI、fixture、adapter、oracle、smoke、基准、诊断矩阵、任何新种子；未读取 holdout/deepseek_blind 结果；未改 main、旧结果、阈值。
- 已知差距（如实，不声称已关闭）：
  1. 所有静态测试与 validator 均未实际运行（L0/L1 禁止），需 GPT 授权后运行验证；
  2. `run_v9_with_trace` 与真实 v9 的等价性未经过真实运行验证（仅静态对照 v9 源码控制流实现），需授权后以 verification 全 True 证明；
  3. N4 完整分析/四条件/D2/D3/D4 运行代码未实现或未运行；
  4. 阶段 E 其余测试（CPU/GPU 一致性、OOM、replay 等）未实现；
  5. DeepSeek 盲复核子集需在 manifest 冻结后由其自行重新登记（P-03/P-04）；豆包不改其文件；
  6. `not_evaluated` 为 v3 未评估边的补充状态（GPT 要求「至少六状态」），已与 not_pair_evaluated 明确区分；若审查要求改名/合并，可在下一版调整。

## 12. P1–P7 静态关闭映射（对应评论 8137260608）
- P1：§2.1–2.2（公式、null 语义、8 行真值表、非法状态 raise）；代码 `merge_rule_lag2(i, susp_set, pair_hit, v3_hit, pair_evaluated)`、`classify_edge`；测试 `test_truth_table_rows`、`test_illegal_states_raise`、`test_illegal_merge_semantics_raise`。
- P2：§2.3/§2.5（真实 v9 adapter 两轮 trace、U_v3/U_pair_eval/U_merged 来自真实 run、mask==逐边集合断言、排除原因恒等式、prune/自环边界）；代码 `diag01_v9_adapter.py`、`edges_to_matrices`、`build_report`；测试 `test_fixture_masks_rebuilt_from_edges_exact_set`、`test_execution_from_trace_pure`。
- P3：§2.2/§2.3.1（v3_overridden、not_pair_evaluated 独立状态+raw_channel_state；分类与 merged 分开）；代码 `CATEGORIES`、`classify_edge`；测试 truth table + fixture 断言。
- P4：§2.3.2（FP 集合表达式、fp_neither 断言 0、v3_overridden 排除、run 级标志）；代码 `fp_breakdown`、`run_fp_attribution`；fixture 手算 `fp_from_pair_only=0, fp_from_2sls_only=2, fp_both=1, fp_neither=0`（prune 后 merged FP=3）。
- P5：§9.1（独立 validator 重算全部计数/映射/零交集/blind/canonical/SHA-256/Git blob SHA-1/assertions）；代码 `protocol/validate_seed_manifest.py`；测试 8 个拒绝/接受用例。
- P6：§2.6（D=5 静态 fixture，8 行真值表与 7 状态全覆盖，手算三套矩阵与 mask 重建）；代码 `diag01_static_fixture.py`；测试 `test_static_fixture_exact_report`。
- P7：§2.5/§6 D1-N4（adapter round1/expanded 覆盖优先级、重复 source、未选 source、pair 无效回归、prune、自环；N4 严格 schema）；代码 `diag01_v9_adapter.py`、`diag01_n4_analysis.py`；测试 `test_execution_from_trace_pure`、`test_n4_*`。
- 其他：生成器文件头 v0.3→v0.5；README 版本/哈希类型统一；v3_only/not_pair_evaluated 拆分；dual_channel expected 分支统一为单公式；manifest 内容与阈值未变。