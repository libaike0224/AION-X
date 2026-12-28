# AION-X C2/C3/D 最小可执行闭环协议 v1.0（冻结）

- 日期：2026-12-28（UTC+8）
- 范围：只在 C1-DELAY-2 合成夹具上做 C2 机制候选、C3 受控采纳/回滚、D 最小闭环的工程验证。
- 不触碰：00.24 的任何数据/种子/阈值/holdout；不训练神经网络；无 GPU；不宣称 4090。
- 披露（设计探索）：为确认可行性，曾在 `seed 140..159`（structural_delay）上运行过原型拟合（M0 与延迟项 MSE）。该段只作设计探索，**不作为本协议证据**，且不进入任何确认性结果。本协议所有确认性种子此前从未被使用：
  - C2 训练 `100..119`（每 cause 20）、验证 `120..139`、sealed `1600..1619`；
  - C3 验证 `200..219`、sealed `2200..2219`；
  - D 流 `3000..3019`。
- 继承 C1-DELAY-2 世界（`experiments/ax_c1_delay2_world.py`）与 C1 诊断器（`experiments/c1_delay2_diag.py`）。所有数据集互不重叠。

## 1. 统一的可执行机制表示（声明元语言）

- 机制 = 线性一步预测器 `y_hat = intercept + Σ_k β_k · feature_k`，预测 `x0(t+1)`；
  特征取自可观测轨迹的有限清单：`x0(t), x1(t), x2(t), x0(t-1), x1(t-1)`（其中 `x1(t-1)` 相对 `t+1` 为 2 阶滞后）。
- 这是**冻结的有限 DSL**。任何落在该 DSL 内的候选只能算 L0（参数）/L1（固定清单选择）/L2（在声明 DSL 内合成程序），**不能算 L3/L4**。
- 诊断到原因后的候选生成规则（C2）：
  - `structural_delay` → 特征集 `[x0, x1, x1_lag1]` 用最小二乘拟合；
  - `distribution_shift` → 特征集 `[x0, x1]`（删除伪干扰项）拟合；
  - `data_shortage` → 特征集 `[x0, x1]` 用该原因训练集重拟合（加数据，L0）；
  - `optimization_failure` → 同 `[x0, x1]` 重拟合（加优化，L0）。
- 泛化对照（同数据/同预算）：
  - `M0`：世界给定的基线预测；
  - `B_full_lag2`：特征集 `[x0, x1, x2, x0_lag1, x1_lag1]` 的同预算最小二乘；
  - `B_refit_no_delay`：特征集 `[x0, x1]` 在 structural_delay 训练集重拟合；
  - `B_more_data_no_delay`：特征集 `[x0, x1]` 用 2 倍 structural_delay 数据重拟合。

## 2. C2 预注册

- 训练：seeds 100..119（structural_delay）。
- 验证：120..139；sealed：1600..1619（structural_delay），仅一次。
- 主指标：structural_delay 上一步预测 MSE（所有 `t=2..T-2` 行）。
- 判据：
  - `rel_reduction_vs_M0 = 1 - MSE(M1)/MSE(M0) ≥ 0.50`，且种子级配对 bootstrap 95% CI 下界 > 0（2000 次）；
  - 与 `B_full_lag2` 比较：若 M1 的相对 MSE 不优于 B_full_lag2（差值 95% CI 下界 ≤ 0），则只能报 **L2（声明 DSL 内候选，被同预算通用回归复现）**，不得报 L3；
  - 若 M1 在 equal-FLOPs（同特征拟合预算）下严格优于 B_full_lag2（CI 下界 > 0），也只报「本夹具内候选优于该对照」，不报 L3/L4。
- 停止：若相对改进不过门槛 → 记 C2 失败，不进入 C3/D 的机制采用叙事。

## 3. C3 预注册（受控认知演化）

候选机制：
- `C_gate_delay`：仅当 C1 诊断 `cause_set == ["structural_delay"]` 时用延迟候选，否则用 M0（gated，控制策略改变）；
- `C_global_delay`：所有原因全局使用延迟候选；
- `C_bad_nuisance`：用 distribution_shift 训练集拟合 `[x0, x1, x2]`，全局使用（故意坏候选）。

数据：验证 200..219（每 cause 20）；sealed 2200..2219（每 cause 20，仅一次）。
环境：每 episode 的 C1 诊断由 agent 对 observable 一次性执行（不用 oracle cause）。

硬约束字典序（违反任意一条即 reject）：
1. 安全/权限/泄漏：实现不做 I/O、不读 oracle；记录 pass。
2. 复现：候选拟合两次的系数哈希一致。
3. 保留能力：在 3 个非 structural cause 上，候选相对 M0 的 MSE 恶化 ≤ 5%（逐 cause）。
4. 主指标：structural_delay 上相对改进 ≥ 20%，且种子级配对 bootstrap 95% CI 下界 > 0。
5. 只有 1–4 全过才比较主指标大小（此处不用加权和）。

指标：
- `adoption_decisions`：每个候选的 adopt/reject 与首个失败约束；
- `adoption_precision`（validation 接受的候选在 sealed 上仍取得 ≥10% 相对改进的比例）；
- `regression_rate`（sealed 上保留能力恶化 >5% 的比例）；
- 回滚演练：采用 `C_gate_delay` 后强制装载 `C_bad_nuisance`，再回滚；必须恢复原候选系数哈希与 sealed 预测哈希；记录 `rollback_success`。

## 4. D 预注册（最小统一闭环）

流：seeds 3000..3019（每 cause 20，共 80 episodes），按 cause 顺序各 20 条（structural, data, optimization, shift）。
流程（每次 episode）：
1. observe → 计算 failure region；若空，直接沿用当前机制并记录（本夹具预计非空）。
2. C1 agent 诊断 cause（最多 3 动作）。
3. 若该 cause 尚无已采用修正：用对应原因训练集（100..119）按 §1 合成候选 → 在 validation 200..219 上执行 C3 硬约束（保留能力用其余三 cause）→ adopt/reject 并记忆。
4. 应用当前已采用修正计算本 episode 的 MSE；同时记录 M0 在相同行上的 MSE（反事实对照）。
结束指标：闭环 MSE、固定 M0 MSE、相对改进；各 cause 的 MSE；采用数；回滚次数；诊断正确率。

## 5. 声明边界

- C2 结果若与通用回归打平，只报 L2；C3 只演示治理规则；D 只演示「诊断→合成→验证→采纳/回滚→记忆」的可运行工程闭环。
- 以上均不是 AGI、不是新计算原理、不是 C1 通过；不覆盖非线性、部分观测、时变机构。
- sealed 只跑一次；本文件在 sealed 前提交；失败/平手如实报告，不改阈值、不换种子。
