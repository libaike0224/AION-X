# AION-X RCD 数学与接口规范 v0.1

- 依据：R46 §3–§5、§9–§13。
- 状态：规范草案；不含实验结论。

## 1. 对象与记号

- 世界：W = (X, A, O, P, H, I, N, R)
  - X 状态空间；A 状态转移；O 观测方程；P 参数/隐藏机制；
  - H 干预语义；I 信息可见性边界；N 随机流；R 资源/预算。
- 认知机制：M = (S, F, Θ, I_o, O_c)
  - S 状态语义与空间；F 更新算子；Θ 可学习参数；I_o 输入输出契约；O_c 复杂度/适用范围/性质/限制。
- 观测历史 h_t = (y_{0:t}, a_{0:t-1}, r_{0:t})；任务 τ；预算 B。
- 预测与误差：ŷ_t = W_t(x_t; C_t), e_t = y_t − ŷ_t。
- 机制版本：v(M) 含代码哈希、配置哈希、父版本、差异。

## 2. RCD-002 线性 AR(2) 世界（已实现）

    x_{t+1} = A1 x_t + A2 x_{t-1} + B u_t + w_t,   w_t ~ N(0, σ² I_D)
    y_t     = P x_t + v_t,                        v_t ~ N(0, σ_obs² I_k)

- D=4，L=2；`P` 为 `observe_dims` 选择矩阵；`k=len(observe_dims)`。
- 机制族：
  - `ar1`：A2 ≡ 0；
  - `ar2`：A2 含 2 阶边 `(i → (i+2) mod D)`（基准权重 0.80，随后按目标谱半径整体缩放）；
  - `ar2_novel`：A2 含 `(i → (i+1) mod D)` 与 `(i → (i+3) mod D)`，仅出现在 test。
- 稳定性：对每个机制按相同比例缩放 `(A1, A2)`，用二分使伴随矩阵谱半径等于目标 `ρ`（<1）。`ρ` 与 `σ` 每个 episode 由独立 params 随机流采样。
- 参数区域（互斥）：
  - train: ρ∈[0.35,0.50], σ∈[0.005,0.020], 机制 {ar1, ar2}；
  - validation: ρ∈[0.55,0.68], σ∈[0.020,0.050], 机制 {ar1, ar2}；
  - test: ρ∈[0.75,0.86], σ∈[0.050,0.100], 机制 {ar2_novel}（结构 OOD）。
- 干预语义：`do(x_j(t) = v)` 在 `t∈[start, end)` 的下一状态写入 `v`，覆盖动力学；要求 `start ≥ L−1`。观测中只给出干预记录，不给出隐藏参数。
- 观测可见字段：`generator_version, steps, D, lags, observe_dims, observations, interventions, dt`。
- 禁止字段：`params, A1, A2, B, sigma_process, obs_noise, seed, split, mechanism, mechanism_family, oracle, hidden_params, spectral_radius`。
- 随机流：对每个 episode，`SeedSequence([base_seed=910000, split_code, mechanism_code, episode_index])` spawn 出
  `params, init, process, observation, intervention, noise_probe` 六个独立流；同一配置精确重放。
- Oracle：`oracle` 含真实 `true_states, A1, A2, B, sigma_process, spectral_radius, mechanism, split, obs_noise, base_seed, episode_index`，仅评测器可见。

## 3. 可识别性定义

- 两个机制 `M, M'` 在给定允许观测/干预协议下观测等价，当且仅当对所有允许实验轨迹产生相同的观测分布。等价类记为 `[M]`。
- 正确输出是等价类或弃权（明确不可识别），不得输出单一精确参数。
- RCD 的评测必须把「不可识别」写入 oracle，并把错误精确回答单独计分。

## 4. 局限报告（C1 输出契约）

机器可读 `limitation_report` 至少含：
`task_id, mechanism_id, failure_region, failure_metric, competing_hypotheses[], excluded_factors[], identifiable, equivalence_class, discriminating_experiment, negative_controls[], confidence_interval, evidence_refs[], budget`。
仅有误差幅度检测、没有竞争解释与区分实验的报告不合格。

## 5. 机制候选（C2 输出契约）

候选含：数学定义、状态语义、更新时序、输入输出与维度、可执行参考实现、单元/性质/边界测试、反例与适用失败边界、复杂度/内存/FLOPs、与相关方法等价性映射、可区分预测、父版本/差异、依赖与回滚信息。

## 6. 评估与统计

- 预注册主终点、最小效应、排除规则、种子、置信区间、停止规则。
- 训练/验证/测试按机制、参数区域、干预组合隔离；仅按行随机拆分不合格。
- 多重比较按预注册校正；汇报效应量、CI、失败率、全部候选与有效运行。
- 共享随机数只作配对诊断；正式评估还需独立随机流重复。
- 不可识别任务报等价类/弃答。

## 7. 预算与公平对比

每个方法同时报告：参数量/状态容量、样本数/步数/优化器预算、推理与训练 FLOPs、CPU/GPU 时间、峰值内存/能耗（可测时）、搜索与验证访问次数、干预次数、人工介入、重写/编译/回滚/审计开销。
至少两种比较：等状态容量、等计算预算。

## 8. 门禁（G1–G5）

- G1 科学门：假设、定义、可识别性、理论边界清楚；
- G2 正确性门：实现、性质/负控/边界测试通过；
- G3 公平对比门：基线、数据、参数、FLOPs、步数、搜索预算、验证访问匹配；
- G4 独立验证门：冻结协议、封闭测试、独立随机流、可复现；
- G5 治理门：权限、日志、数据隔离、回滚、审计。
任何门失败，返回对应阶段，不跳级。

## 9. 当前实现映射

- `rcd/world/contracts.py`：Episode/Intervention/Observable 契约与泄漏检查。
- `rcd/world/rng.py`：独立随机流。
- `rcd/world/linear_ar.py`：AR(2) 生成器、区域、Oracle。
- `rcd/world/controls.py`：无关干预/零机制/时间错配/正控。
- `rcd/world/manifest.py`：配置与探针哈希。
- 以上为 RCD-002 基础设施；C1 检测器、强基线训练、C2/C3/D 闭环尚未运行。
