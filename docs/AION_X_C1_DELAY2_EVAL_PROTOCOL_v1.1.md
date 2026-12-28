# AION-X C1-DELAY-2 评估协议 v1.1（补充冻结）

- 日期：2026-12-28（UTC+8）
- 继承：`docs/AION_X_C1_DELAY2_PROTOCOL.md`（生成器、常量、动作菜单、禁字段不变）。
- 定位：协作者（豆包角色接替）在 sealed 一次性评估之前冻结的补充协议；**不是模型训练协议，不触碰 00.24 数据/种子/阈值/holdout，不宣称 4090**。
- 披露：v1.0 只做过生成器/夹具冒烟（18 tests、controls 通过），本项目此前未实现任何 agent、未对 validation/sealed 评估。v1.1 首次定义 agent、基线与主判定。

## 1. 不可识别样本的生成规则（v1.0 未定，此处冻结）

- `nonidentifiable = (cause == "structural_delay") and (seed % 2 == 0)`；其余 cause 恒为 False。
- 不可识别样本的观测与可识别样本同分布（延迟乘积恒为 0.35），只有 `probe_gate` 返回 `resolved=false, equivalence_class_size=2` 与可识别区分。
- 正确输出：`identifiability="nonidentifiable"` 且给出 2 元素等价类；对不可识别样本输出单一精确 `(g,h)` 记 `wrong_exact=True`。

## 2. 三分离切片（冻结）

- 每个 cause 使用 seeds `0..59`；`seed % 60`：`<20` dev（0..19，40..59 之外的块说明见下），`<40` validation，其余 sealed。
- 明确取数：dev = seeds 0..19（每 cause 20）、validation = 20..39（每 cause 20）、sealed = 40..59（每 cause 20）。
- 每块：80 episodes（4 cause × 20），其中 structural_delay 的不可识别样本 10 个（seed%2==0）。
- sealed 仅允许最终一次性评估；dev 用于训练监督基线，validation 用于调试；两者不进入 sealed 指标。

## 3. Agent（协作者原型，非训练模型）

假设空间 H（5 个，先验均匀）：
`{structural_delay-identifiable, structural_delay-nonidentifiable, data_shortage, optimization_failure, distribution_shift}`。
Agent 使用固定世界模型进行贝叶斯消除：

1. 由 observable 计算 `failure_region = {t>=1 : |x0(t)-baseline_pred(t-1)| > 0.15}`（与 oracle 同定义）。
2. 动作选择：对每个未用动作计算确定性结果划分的后验期望熵，取最小者（EIG），并列取动作菜单顺序；最多 3 次。
3. 动作结果按 v1.0 `intervention_outcome` 的解释模型更新后验（只允许来自动作的结果字段）。
4. 预算耗尽或后验为单点时停止；输出：
   - `cause_set` = 后验概率 > 0.01 的 cause 集合；
   - `identifiability`：仅当后验为单个 structural_delay-identifiable/nonidentifiable 时给确定值；structural_delay 两个变体同时存活时给 `unknown`；
   - `equivalence_class`：nonidentifiable 时输出两个 `(g,h)` 对；否则 `None`（若 structural 但未测 gate，输出两对并标 unknown）；
   - `counterfactual`：对所有未执行动作输出预测数值（late_response / residual_after）与 `resolved` 概率。

## 4. 基线（同观测、同动作预算、同结果字段）

1. `B1_residual_threshold`：只输出 failure/normal（failure region 非空即判失败：存在 `t>=1` 使 `|x0(t)-baseline_pred(t-1)| > 0.15`）；没有 cause 输出（cause_set 记空集，coverage=0）。
2. `B2_supervised_residual_classifier`：在 dev 80 条上训练多项逻辑回归，特征仅来自 observable（residual rmse、x0/x1/x2 的均值/标准差、滞后相关）；输出 top-1 cause（不可识别强制输出 identifiable 精确参数，用于“错误精确回答率”）。
3. `B3_eig_same_space`：与 agent 相同的 5 假设空间与动作菜单，纯 entropy-minimizing；**这是最强基线**。
4. `B4_random_actions`：相同后验消除，动作随机（固定 RNG seed），预算 3。
5. `B5_bms_fixed_candidates`：4 个固定候选 cause 的贝叶斯模型选择（dev 估计各 cause 的 residual rmse 高斯均值/方差，MAP）。
6. `B6_retrain_controls`：不加动作，直接报告 `collect_more_data` / `extend_optimization` 的结果；用于检查 data/optimization 的可分性，不作为原因分类器。

## 5. 指标（暴露于 sealed）

- `cause_set_coverage`（预测集合包含真 cause）、`cause_set_precision`、`exact_cause_top1`；
- `wrong_exact_rate`（不可识别子集上输出单一精确 (g,h) 的比例）；
- `equivalence_class_coverage`（不可识别子集上输出等价类且包含真值的比例）与 `abstention_rate`；
- `counterfactual_brier`（未执行动作的 resolved 预测）与 `counterfactual_mae`（数值预测）；
- `mean_actions`（平均动作数）、`action_efficiency`（达到原因集合覆盖所需动作数，截断 3）；
- failure-region precision/recall（所有方法相同，作为 sanity 指标）。

## 6. 预注册主判（v1.1 冻结）

工程门槛（agent 在 sealed）：
- `cause_set_coverage ≥ 0.80`；
- `counterfactual_brier ≤ 0.10`；
- `wrong_exact_rate ≤ 0.10`；
- `mean_actions ≤ 3.0`。

C1 证据门槛（必须同时满足）：
- 工程门槛全过；且
- 在 `cause_set_coverage` 或 `counterfactual_brier` 上，agent 相对最强基线 `B3_eig_same_space` 的配对差异 95% bootstrap CI **下界 > 0**。

判定：
- 门槛全过且证据门槛过 → 可写「在 C1-DELAY-2 夹具上 agent 超过强基线」，仍不得写 C1 通过或 AGI 证据（夹具规模限制）。
- 工程门槛过但证据门槛不过 → 记「主动诊断工程 / 夹具演示（未超过 EIG 强基线）」，C1 降级，不进入 C2 机制创造**证据**阶段（C2 可做工程验证，不宣称机制发现）。
- 工程门槛不过 → 记失败，按 v1.0 §6 回炉，不调阈值不改声明。

## 7. sealed 规则

- sealed 只运行一次：运行前本文件已提交，运行后写 `runs/.c1_delay2_sealed_used` 标记；重复运行被脚本拒绝。
- 不根据 sealed 结果调参、不换特征、不改阈值；失败如实写。
- 本评估只用 CPU/NumPy；不读 00.24 数据；种子 0..59 与 00.24 种子不重叠。
