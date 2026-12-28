# AX-MATH-00.1 验收测试报告

- **里程碑**：AX-MATH-00.1 环境生成器 — 工程化修复与验收
- **生成时间**：2026-12-26 12:12:23 UTC+08:00
- **生成方式**：`python experiments/ax_math_00_1_acceptance.py`
- **运行环境**：Python 3.12.11 / NumPy 1.26.4 / Linux-6.6.95.bck.4-rc6-amd64-x86_64-with-glibc2.35
- **总体结论**：✅ 全部通过，可验收为 v1.0
- **耗时**：4.0s
- **源码指纹（source_manifest.json 的 sha256）**：`e4f1100b6d0220fcf92248e1bf75f396a8b14fcff5788dec0a37e6b63e9a315a`

## 1. 验收检查总表

| 编号 | 检查项 | 对应验收要求 | 结果 |
|---|---|---|---|
| C1 | 自动化测试（unit + system） | 运行全部自动化测试 | ✅ PASS |
| C2 | 环境切换（时间/阈值/边界） | 修复环境切换测试 | ✅ PASS |
| C3 | 数值积分收敛阶与解析解误差 | 检查数值积分的稳定性 | ✅ PASS |
| C4 | 能量单调/守恒 + Lorenz 有界 | 检查数值积分的稳定性 | ✅ PASS |
| C5 | 随机种子可重复性（含切换环境） | 检查随机种子的可重复性 | ✅ PASS |
| C6 | 隐藏参数泄漏检查 | 检查隐藏参数是否泄漏给学习器 | ✅ PASS |
| C7 | 长程运行（20k/10k/20k 步） | 系统测试：长期运行 | ✅ PASS |
| C8 | Lorenz 长程有界性 | 检查数值积分的稳定性 | ✅ PASS |

## 2. 自动化测试明细（C1）

- 命令：`python -m pytest tests -q`
- 结果：`53 passed in 1.60s`（exit code 0）
- 通过 53 项，失败 0 项
- 原始 pytest 输出已落盘：`runs/pytest_last_run.txt`
- 覆盖文件：
  - `tests/unit/test_integrator.py`（RK4 解析解对照、4 阶收敛、能量性质、Lorenz 有界）
  - `tests/unit/test_dynamics.py`（平衡点、系统注册表、全家族 rollout 有限性）
  - `tests/unit/test_noise.py`（零噪声精确观测、部分可观测维度、噪声尺度、噪声可复现）
  - `tests/unit/test_intervention.py`（u 控制稳态、do 干预、动作日志、非法动作报错）
  - `tests/system/test_reproducibility.py`（同种子逐位一致、重置复现、切换环境复现）
  - `tests/system/test_replay.py`（带动作序列的确定性回放）
  - `tests/system/test_switching.py`（时间触发/阈值触发/不触发/维数不符/状态连续）
  - `tests/system/test_leakage.py`（观测 schema、public_spec 字段、隐藏值不出现、LearnerView 隔离）

## 3. 数值积分稳定性复核（C3 / C4 / C8）

### 3.1 RK4 对解析解的误差与收敛阶（阻尼振子 T=5）

| dt | 绝对误差 ‖x−x_analytic‖ |
|---|---|
| 0.04 | 2.398e-07 |
| 0.02 | 1.487e-08 |
| 0.01 | 9.255e-10 |
| 0.005 | 5.773e-11 |

- 相邻步长误差比 log2 ≈ 4.01, 4.01, 4.00（理论 4.0）

### 3.2 能量性质

- 阻尼振子能量单调下降：是
- 无阻尼单摆能量漂移（5000 步, dt=0.01）：6.962e-10

### 3.3 Lorenz 长程有界

- 10000 步（dt=0.005, t=50）全部有限：是
- 最大 |state|：45.43（阈值 <100）

## 4. 环境切换复核（C2）

- 时间触发：第 100 步触发（设定 switch_step=100）→ ✅
- 切换后隐藏参数已更换为目标参数：✅
- 切换时状态连续（单步位移范数 0.0089 < 0.2）：✅
- 切换后第一步与手工 RK4（新参数）逐位相等：✅
- 阈值触发：期望第 57 步首次穿越，实际一致：✅

## 5. 随机种子可重复性（C5）

| 环境 | 同种子两次运行哈希一致 | 换种子结果不同 | 轨迹 sha256 前缀 |
|---|---|---|---|
| oscillator | ✅ | ✅ | `f34358a2d4bb013a...` |
| lorenz | ✅ | ✅ | `6e8e7b75409263bc...` |
| pendulum | ✅ | ✅ | `f0443435f2540d4d...` |

- 切换环境（含事件序列与全轨迹）可重复：✅

## 6. 隐藏参数泄漏检查（C6）

| 环境 | 观测字段仅 t/step/y/observed_dims | public_spec 字段固定 | 隐藏数值未出现 | 观测维度正确 | LearnerView 无实例字典 |
|---|---|---|---|---|---|
| oscillator | ✅ | ✅ | ✅ | ✅ | ✅ |
| lorenz | ✅ | ✅ | ✅ | ✅ | ✅ |
| pendulum | ✅ | ✅ | ✅ | ✅ | ✅ |

## 7. 长程运行（C7）

- 振子 20000 步（含噪）：全部有限
- Lorenz 10000 步最大 |state|：45.43
- 单摆 20000 步：通过

## 8. 三层测试覆盖说明

| 层 | 本里程碑覆盖情况 |
|---|---|
| 单元测试 | ✅ 完整（积分器、系统、噪声、干预接口） |
| 系统测试 | ✅ 完整（长期运行、重置恢复、环境切换、动作回放、随机种子、泄漏隔离） |
| 科学实验 | ⏸ 本里程碑不适用：需要 AX-MATH-00.2 固定结构基线完成后才有对照对象 |

## 9. 失败原因与修复记录（人工转录，非脚本自动生成）

> 本节内容为人工转录自首次全量运行的真实输出（49 passed / 4 failed），不是脚本自动生成的字段。
> 机器可复核的"测试是否真能抓错"的证据见第 11 节变异测试报告 `runs/audit_mutation_report.md`。

首次全量运行：49 passed / 4 failed，修复后 53 passed / 0 failed。

| # | 失败测试 | 现象 | 根因 | 修复 |
|---|---|---|---|---|
| 1 | test_replay_with_actions_is_identical | np.stack 形状不一致 | 回放测试把真实状态与观测堆在同一个数组里 | 观测只用 observation.y，状态单独记录 |
| 2 | test_replay_with_actions_on_lorenz_is_identical | 同上 | 同上 | 同上 |
| 3 | test_different_actions_produce_different_trajectory | 同上 | 同上 | 同上 |
| 4 | test_switch_actually_changes_dynamics | 切换前第 99 步两轨迹不一致 | 对照环境用 make() 重新采样，初值/参数与切换环境不同 | 对照环境直接复用切换环境的 x0/params/noise_seed |
| 5 | （自查发现）test_observation_only_contains_observed_dims | 一条断言恒真：`audit_trace()[-1]["x"][[0]]` 与自己比较 | 写测试时的笔误，属于空断言 | 改为逐步核对：`observation.y == audit_trace()[-1]["x"][[0]]` 逐位相等 |

说明：前 4 项为测试代码缺陷，第 5 项为自查发现的空断言；环境实现本身未发现错误。

## 10. 验收结论

**AX-MATH-00.1 通过验收，可标记为完成（v1.0）。**

下一里程碑：AX-MATH-00.2 固定结构基线（RNN / 状态空间模型等对照）。

## 11. 真伪审计：变异测试

- 做法：把项目复制到临时目录，逐个注入 10 种真实缺陷，每个缺陷单独重跑一遍完整 pytest，看测试会不会失败。
- 结果：基线（未注入）53 passed；10 个变异 10 个被捕获（captured=10/10）。
- 详见：`runs/audit_mutation_report.md`（由 `python experiments/audit_mutation_test.py` 自动生成）

