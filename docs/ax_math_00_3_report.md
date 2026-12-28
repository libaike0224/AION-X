# AX-MATH-00.3 验收测试报告 —— 新计算原语 RGC-0.1（参数与关系结构的联合更新）

- **里程碑**：AX-MATH-00.3 新计算原语候选 RGC-0.1
- **生成时间**：2026-12-26 20:27:23 UTC+08:00
- **运行环境**：Python 3.12.11 / NumPy 1.26.4 / torch 2.16.0+cpu / Linux-6.6.95.bck.4-rc6-amd64-x86_64-with-glibc2.35
- **协议**：`docs/ax_math_00_3_protocol.md`（预注册，验收前写定）
- **源码指纹**：`9aacde7fa5ad93e4dd771ce7900c932e760dec1630618945ffa38f1420a94e8d`（`runs/source_manifest_00_3.json`）
- **工程验收结论**：✅ 全部通过，可验收为 AX-MATH-00.3 v1.0（测量有效）
- **研究假设 H1 结论**：无增益 / 负结果（mean Δ = +0.0374，joint 更优环境数 0/3）
- **总耗时**：436s

## 1. 判据总表（C1–C7 工程/测量有效性）

| 编号 | 判据 | 规则 | 实测 | 结果 |
|---|---|---|---|---|
| C1 | 全量 pytest | 0 failed | 90 passed in 23.92s | ✅ |
| C2 | 联合更新真实且受门控 | 每环境有提案；accepted 全过门控；全局 accepted≥1 | oscillator: 提案96/接受33(p27,g6) 违规0; pendulum: 提案96/接受32(p29,g3) 违规0; lorenz: 提案96/接受23(p23,g0) 违规0; 全局接受 88 | ✅ |
| C3 | 公平消融 | 同初始 mask、同 720 epoch、frozen 无编辑 | oscillator: 初始边 589==589 sha一致=True epochs=720; pendulum: 初始边 589==589 sha一致=True epochs=720; lorenz: 初始边 589==589 sha一致=True epochs=720 | ✅ |
| C4 | 可重复性 | joint 同 seed 重训逐位一致 + edit_log 一致 | NMSE一致=True log一致=True | ✅ |
| C5 | 不泄漏 | 只接收 ndarray 观测；val/test 不重叠 | 见 pytest | ✅ |
| C6 | 数值健康 | 全部 NMSE 有限 | 非有限项: [] | ✅ |
| C7 | 防伪 | 结果当次写盘 + manifest + 变异 M15–M18 全捕获 | {'caught': {'M15': True, 'M16': True, 'M17': True, 'M18': True}, 'baseline_passed': True, 'all_caught_total': True, 'mutations_total': 18} | ✅ |

## 2. 主结果：一步预测 NMSE（σ = 0.01，t ≥ 16，未见初值测试回合）

| 环境 | oracle | persistence | linear_ar_16 | gru_rnn_h64 | rgc01_frozen | rgc01_joint | Δ(joint−frozen) |
|---|---|---|---|---|---|---|---|
| oscillator | 0.982 | 4.885 | 1.188 | 1.114 | 1.566 | 1.615 | +0.050 |
| pendulum | 0.971 | 4.831 | 1.213 | 3.077 | 1.314 | 1.325 | +0.010 |
| lorenz | 1.043 | 1342.920 | 3.859 | 3.536 | 3.701 | 3.753 | +0.052 |

- NMSE=1.0 为噪声地板；越小越好。
- `rgc01_frozen` = 同 seed 同初始图同 720 epoch 的纯参数训练（消融对照）；`rgc01_joint` = 额外带验证门控的增删边。

## 3. 结构编辑明细（RGC-0.1 joint）

| 环境 | 初始边 | 终态边 | 提案总数 | 接受总数 | prune 接受/proposed | grow 接受/proposed |
|---|---|---|---|---|---|---|
| oscillator | 589 | 568 | 96 | 33 | 27/48 | 6/48 |
| pendulum | 589 | 563 | 96 | 32 | 29/48 | 3/48 |
| lorenz | 589 | 566 | 96 | 23 | 23/48 | 0/48 |

## 4. 逐环境明细

### oscillator

- 隐藏参数：[1.9322390067326647, 0.1398552583353933]；dt=0.05；观测维度 [0]
- oracle: NMSE=0.982
- persistence: NMSE=4.885，耗时 0.0s
- linear_ar_16: NMSE=1.188，耗时 0.0s
- gru_rnn_h64: NMSE=1.114，耗时 63.08s，final_train_loss=0.002091
- rgc01_frozen: NMSE=1.566，耗时 30.9s，final_train_loss=0.00304
- rgc01_joint: NMSE=1.615，耗时 31.2s，final_train_loss=0.00316，final_val_loss=0.004039

### pendulum

- 隐藏参数：[1.899977862510759, 0.17578305445206818]；dt=0.05；观测维度 [0]
- oracle: NMSE=0.971
- persistence: NMSE=4.831，耗时 0.0s
- linear_ar_16: NMSE=1.213，耗时 0.0s
- gru_rnn_h64: NMSE=3.077，耗时 60.15s，final_train_loss=0.002091
- rgc01_frozen: NMSE=1.314，耗时 31.04s，final_train_loss=0.001496
- rgc01_joint: NMSE=1.325，耗时 31.44s，final_train_loss=0.001506，final_val_loss=0.002162

### lorenz

- 隐藏参数：[9.25073293089179, 25.79454578100838, 2.182009728094305]；dt=0.01；观测维度 [0, 1]
- oracle: NMSE=1.043
- persistence: NMSE=1342.920，耗时 0.0s
- linear_ar_16: NMSE=3.859，耗时 0.0s
- gru_rnn_h64: NMSE=3.536，耗时 63.87s，final_train_loss=7e-06
- rgc01_frozen: NMSE=3.701，耗时 32.84s，final_train_loss=7e-06
- rgc01_joint: NMSE=3.753，耗时 33.09s，final_train_loss=7e-06，final_val_loss=1.1e-05

## 5. 研究假设 H1 判定（预注册规则）

- 三环境 Δ = joint − frozen：oscillator=+0.050, pendulum=+0.010, lorenz=+0.052
- mean Δ = +0.0374；joint 更优环境数 0/3
- 预注册规则：mean Δ < 0 且 ≥2/3 环境 Δ < 0 → 有初步正向信号；否则无增益/负结果
- **判定：无增益 / 负结果**

解读（人工分析）：
- 结构编辑机制确实在运行（有提案、有接受、有回滚），受独立验证集门控，全程可复现；
- 但在当前预算下，编辑后的关系图没有带来可测的预测增益；RGC-0.1 在全环境上仍落后于 linear_ar_16 / gru_rnn_h64 对照（见 §2）；
- 按预注册纪律，不改设置回改结果；此负结果如实保留，作为 M0-A 原理验收（AX-MATH-00.5）的输入。

下一步候选改动（尚未预注册，供下一次迭代择一或组合）：
1. 结构编辑尺度太小（每轮仅 4 条边 / 共 96 条），改为更大的结构温度（每条边独立门控、连续 relaxation + 稀疏正则），而不是硬去边；
2. 用验证集分块（多折）减少门控噪声（8 回合验证集的 val_loss 抖动可能与编辑增益同量级）；
3. 更换任务环境（分布变化 / 部分观测非线性 / 参数漂移）——静态振子上固定结构可能已经够用，结构更新的价值可能只在环境变化时才出现；
4. 检查验证损失与测试 NMSE 的排序是否一致（val 选择是否过拟合到 val 自身的 8 回合）。

## 6. 失败与修复记录（人工转录，非脚本自动生成）

| # | 事件 | 根因 | 处理 |
|---|---|---|---|
| 1 | 原型阶段 joint 打印的初始边数前后不一致（230 vs 240） | `torch.as_tensor(mask, dtype=torch.bool)` 与 numpy 数组共享内存，编辑边时污染原始 mask（诊断脚本已确认共享内存=True） | 正式模块显式 `np.array(..., copy=True)` + `torch.tensor(...)` 拷贝隔离；新增回归测试 `test_mask_not_shared_with_input_numpy_array` |
| 2 | 手写 Python 循环 GRU 原型太慢（0.35s/epoch，200 epoch 才到 NMSE≈1.99） | 纯 Python 逐步循环无批处理 | 改用 `nn.GRU` + forward 前按 mask 压权重、optimizer.step() 后再压回 |
| 3 | 开发期校准各档超参（H=32/48、密度 0.10/0.25、k=4/8）全部未见 joint 优于 frozen | 未知（负结果） | 不改结果，按校准选定的 H=48/密度 0.25/k=4 预注册并照实报告 |
| 4 | 新增测试 `test_grow_candidates_are_only_inactive_edges` 首跑失败（val_delta 变差但被接受） | 该测试用了 `grow_margin=-1` 强制接受，断言却写成 val 必须下降（测试写错） | 改为只断言真实不变量：边数账目 = 初始 + 接受 grow 数、提案边不重复、终态存在 |
| 5 | 初版测试里出现过一条 `assert ... if False else True` 的恒真断言 | 写法失误 | 已删除并重写为两条真实断言（numpy→模块 / 模块→numpy 双向隔离） |

## 7. 验收结论

**AX-MATH-00.3 工程验收通过（v1.0）：RGC-0.1 联合更新机制真实、可复现、受门控、不泄漏，测量有效。**

**研究结论（H1）：无增益 / 负结果。** 新计算原语目前不构成"有独立贡献的新范式"；是否继续沿 RGC 方向改进，留待 M0-A 总验收（AX-MATH-00.5）与用户决策。

## 8. 复现命令

```bash
python -m pytest tests -q
python experiments/ax_math_00_3_primitives.py     # 对照实验 → runs/ax_math_00_3_results.json
python experiments/ax_math_00_3_acceptance.py     # 本报告
python experiments/audit_mutation_test.py         # 18 项变异测试（含 00.3 新增 M15–M18）
```
