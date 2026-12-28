# AX-MATH-00.2 验收测试报告 —— 固定结构基线

- **里程碑**：AX-MATH-00.2 固定结构基线（环境正确性验证 + 传统算法对照）
- **生成时间**：2026-12-26 12:37:55 UTC+08:00
- **运行环境**：Python 3.12.11 / NumPy 1.26.4 / torch 2.16.0+cpu / Linux-6.6.95.bck.4-rc6-amd64-x86_64-with-glibc2.35
- **协议**：`docs/ax_math_00_2_protocol.md`（预注册，验收前写定）
- **源码指纹**：`72aab75ab7b390651a5a8349e01a6cabd6c8122f9ac666558153ca440275bd7a`（`runs/source_manifest_00_2.json`）
- **总体结论**：✅ 全部通过，可验收为 AX-MATH-00.2 v1.0
- **总耗时**：174s

## 1. 验收判据总表

| 编号 | 判据 | 规则 | 实测 | 结果 |
|---|---|---|---|---|
| C1 | 全量 pytest | 0 failed | 69 passed in 8.64s | ✅ |
| C2 | oracle 噪声地板 | 三环境 ∈[0.85,1.15] | oscillator=0.982, pendulum=0.971, lorenz=1.043 | ✅ |
| C3 | 任务非平凡 | persistence > 1.5 | oscillator=4.89, pendulum=4.83, lorenz=1342.92 | ✅ |
| C4 | 线性系统可学 | osc AR16 ≤ 1.35 | 1.188 | ✅ |
| C5 | 可重复性 | AR 重训逐位一致 + GRU 同种子单测 | AR一致=True | ✅ |
| C6 | 不泄漏 | 基线只收 ndarray 观测 | 见 pytest | ✅ |
| C7 | 防伪 | 结果当场写盘 + 源码指纹 + 变异测试 | manifest 已落盘 | ✅ |

## 2. 主结果：一步预测 NMSE = MSE / σ²（σ = 0.01，t ≥ 16，未见初值测试回合）

| 环境（隐藏参数） | oracle | persistence | linear_ar_16 | gru_rnn_h64 |
|---|---|---|---|---|
| oscillator (params=['1.932', '0.140']) | 0.982 | 4.885 | 1.188 | 1.114 |
| pendulum (params=['1.900', '0.176']) | 0.971 | 4.831 | 1.213 | 3.077 |
| lorenz (params=['9.251', '25.795', '2.182']) | 1.043 | 1342.920 | 3.859 | 3.536 |

- NMSE=1.0 表示达到不可约噪声地板；>1 表示还有可学结构没学到；<1 不可能（除非数据泄漏）。
- 各环境经验噪声方差（观测与真实状态之差的方差，应 ≈ 1.0e-04）：oscillator=9.923e-05, pendulum=9.587e-05, lorenz=1.036e-04

## 3. 逐环境明细

### oscillator

- 隐藏参数：[1.9322390067326647, 0.1398552583353933]；dt=0.05；观测维度 [0]
- oracle: NMSE=0.982
- persistence: NMSE=4.885，耗时 0.0s
- linear_ar_16: NMSE=1.188，耗时 0.0s
- gru_rnn_h64: NMSE=1.114，耗时 57.33s，final_train_loss=0.002091

### pendulum

- 隐藏参数：[1.899977862510759, 0.17578305445206818]；dt=0.05；观测维度 [0]
- oracle: NMSE=0.971
- persistence: NMSE=4.831，耗时 0.0s
- linear_ar_16: NMSE=1.213，耗时 0.0s
- gru_rnn_h64: NMSE=3.077，耗时 52.65s，final_train_loss=0.002091

### lorenz

- 隐藏参数：[9.25073293089179, 25.79454578100838, 2.182009728094305]；dt=0.01；观测维度 [0, 1]
- oracle: NMSE=1.043
- persistence: NMSE=1342.920，耗时 0.0s
- linear_ar_16: NMSE=3.859，耗时 0.0s
- gru_rnn_h64: NMSE=3.536，耗时 53.49s，final_train_loss=7e-06

## 4. 探索性发现（不设门槛，如实记录）

- oscillator 排序：oracle(0.98) < gru_rnn_h64(1.11) < linear_ar_16(1.19) < persistence(4.89)
- pendulum 排序：oracle(0.97) < linear_ar_16(1.21) < gru_rnn_h64(3.08) < persistence(4.83)
- lorenz 排序：oracle(1.04) < gru_rnn_h64(3.54) < linear_ar_16(3.86) < persistence(1342.92)
- 环境难度梯度（按 AR 基线）：线性（振子）≈ 弱非线性（单摆）<< 部分可观测混沌（洛伦兹）。
- **GRU 在单摆上不稳定（如实记录）**：预注册 1200 epoch 时单摆 NMSE=3.08，差于 AR 的 1.21。实测训练损失在 1050→1199 epoch 间从 0.001188 回弹到 0.002091（固定 lr=5e-3、无学习率调度导致的优化回弹）。
- 探索性补测（非判据，`runs/ax_math_00_2_exploratory.json`）：同一 GRU 配置仅改 epochs=900 → 单摆 NMSE=1.197。说明该训练配置对 epoch 数敏感；下一里程碑应加学习率调度后重新预注册。

## 5. 失败与修复记录（人工转录，非脚本自动生成）

| # | 事件 | 根因 | 处理 |
|---|---|---|---|
| 1 | 单条长轨迹方案不可用：振子/单摆长程衰减到 0，后段只剩噪声 | 阻尼系统长时间后信号消失，任务退化 | 改为多回合采样（每回合新初值、300 步），保留瞬态动力学 |
| 2 | 校准脚本里测试回合用了另一组隐藏参数 | 脚本重新调用 make(seed+7) 而不是复用同一 params | 改为显式共享同一 params、只换初值与噪声种子 |
| 3 | 初版 Elman RNN 严重欠拟合（oscillator NMSE 3.2 / lorenz 596） | 无跳连、训练不足 | 改 GRU + 残差读出 + 线性跳连，1200 epoch；并如实记录其仍受 epoch 影响 |
| 4 | 单摆 GRU 1200 epoch NMSE=3.08，差于 AR 1.21 | 训练损失 1050→1199 epoch 回弹（0.001188→0.002091），固定 lr 不稳定 | 不修改预注册设置，如实记录；探索性补测 900 epoch=1.197 |

## 6. 验收结论

**AX-MATH-00.2 通过验收（v1.0）。**

备注：本里程碑只建立固定结构基线 + 证明环境正确；
M0-A 的「新计算原语 vs 基线」对照（AX-MATH-00.3 起）才需要判断新机制是否有增益。

## 7. 复现命令

```bash
python -m pytest tests -q
python experiments/ax_math_00_2_acceptance.py   # 本报告
python experiments/audit_mutation_test.py       # 14 项变异测试（含基线变异 M11–M14）
```
