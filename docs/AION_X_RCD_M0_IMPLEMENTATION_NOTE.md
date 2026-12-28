# AION-X RCD M0 实施记录（首轮与 R1 勘误）

## 状态

本文件记录首轮生成器及后续 R1 反方修复。**RCD-M0 仍未通过完整验收，C1 仍未通过。** 原始分支的 14 项测试与 R1 修复分支的 26 项测试是两个不同版本的结果，不能混写。

## 首轮实现（历史基线）

首轮分支 `research/rcd-m0-generator-implementation` 提供：
- 稀疏线性动力学生成器；
- Oracle 一步预测工具；
- 原始 14 项单元测试；
- 最小 Python 包配置。

DeepSeek 后续审查发现首轮实现存在三项 P0：零耦合时 adjacency 仍保留伪边、learner 对象暴露 seed/latent/graph/coefficients、收缩性声明与允许配置不一致。首轮代码保留为历史基线，不再作为当前修复版接口。

## R1 修复版本

修复分支：`research/rcd-m0-adversarial-fixes-r1`

- `ObservableEpisode`：学习器可见对象，只含 observations、intervention_mask、intervention_values。
- `OracleEpisode`：评估端对象，单独包含 latent_states、adjacency、coefficients、seed。
- `generate_episode()`：学习器接口，返回 ObservableEpisode。
- `generate_oracle_episode()`：仅供评估/测试端使用；正式评测必须通过进程隔离，禁止向 learner 传递 seed 或 Oracle 对象。
- adjacency 在耦合缩放后按实际非零耦合定义，并断言与算子支持集相等。
- `self_damping` 限制在 [0, 0.90]；算子契约统一为 `||A||₂ <= 0.90 < 1`。注意边界配置 damping=0.90 且零耦合时范数恰为 0.90，因此不能写成严格小于 0.90。
- Oracle 预测支持目标时刻的 intervention mask/value，正确处理硬干预转移。
- 配置验证拒绝 NaN/Inf、非整数索引，以及无 intervention_node 却提供 start/stop 的情况。
- 默认 burn-in 为 66，对应收缩上界 0.90、瞬态衰减容差 1e-3；`recommended_burn_in()` 可按指定收缩界计算建议值。自定义更短 burn-in 不构成稳态保证。

数学定义仍为节点状态向量 (x_t\in\mathbb R^N) 的线性系统：

\[
x_{t+1}=A x_t+\epsilon_t,\qquad A=dI+G.
\]

耦合方向为 `A[target, source]`，即状态更新使用 `A @ x_t`。观测为 (y_t=x_t+\eta_t)。干预在指定窗口内替换目标节点的结构方程输出，而不是只覆盖观测。

## R1 测试记录

在当前工作环境执行：

```bash
python -m py_compile rcd/world/dynamics.py rcd/world/oracle.py tests/test_dynamics.py
python -m pytest -q
```

结果：**26 passed in 0.07s**。测试覆盖可复现性、形状/有限值、干预时序、RNG 子流隔离、非法参数、极端参数下 adjacency/support 一致性、算子范数边界、learner 字段审计、干预感知 Oracle 预测和 burn-in 建议。

这是当前 Python 环境的本地运行记录，尚非第二台机器或 DeepSeek 的独立复现。原始 14 项测试仍只代表旧版本的覆盖范围。

## 尚未完成的验收项

1. 零耦合端到端消融；
2. 非祖先节点干预负控与祖先路径正控；
3. 历史—未来错配负控；
4. 按机制、参数区间和干预组合隔离的数据划分 manifest；
5. 随机流 manifest 与独立性诊断；
6. learner/evaluator 进程隔离测试；
7. 线性回归、MLP、RNN、SSM、Transformer、GN/TGN 等强基线及公平预算账本。

当前生成器仍是全观测线性 correctness fixture，不含隐藏混杂、非线性、时变结构或部分观测。它不是新计算原理证据，也不能证明 C1 或 AGI。训练、00.24 正式统计采样和 GPU 运行均未启动。
