# AION-X C2/C3/D 最小闭环报告（C1-DELAY-2 夹具上的工程验证）

- 协议：`docs/AION_X_C2C3D_MINIMAL_PROTOCOL.md`（sealed 前已提交，commit 21c387d）
- 结果：`runs/ax_c2c3d_minimal_results.json`（sealed 一次性；marker `runs/.c2c3d_sealed_used`）
- 性质：**工程闭环演示；不是 L3/L4、不是新计算原理、不是 C1 通过、不是 AGI**。

## 1. C2：机制候选（L2，声明 DSL 内）

冻结 DSL：线性一步预测器，特征只能取 `[x0, x1, x2, x0_lag1, x1_lag1]` + 截距。

- 候选（从 C1 诊断 structural_delay 生成）：features `[x0, x1, x1_lag1]`，最小二乘拟合，sealed 前训练 seeds 100..119。
- sealed（seeds 1600..1619，structural_delay）：

| 方法 | MSE |
|---|---|
| M0（缺延迟） | 3.396e-3 |
| **候选 M1** | **8.78e-32**（≥ 99.999% 相对下降） |
| 同预算通用全滞后回归 `B_full_lag2` | 8.00e-32 |
| 无延迟同预算重拟合 `B_refit_no_delay` | 1.872e-4 |
| 2 倍数据无延迟 `B_more_data_no_delay` | 1.864e-4 |

判定：候选大幅优于 M0，但**不优于同预算通用全滞后回归**（配对差 CI 下界 ≤ 0；`C2_beats_generic_full_lag2_ci=false`）。因此按协议只报 **L2（声明有限 DSL 内的候选合成，被通用回归复现）**，不报 L3/L4。数据/优化本身不能修结构延迟（后两者 MSE 仍高）。

## 2. C3：受控演化（硬约束字典序）

Validation seeds 200..219；sealed seeds 2200..2219。三个候选：

| 候选 | 主效应（validation） | 保留能力（逐非结构原因） | 采纳？ | 首个失败约束 |
|---|---|---|---|---|
| C_gate_delay（诊断门控，仅 structural 用延迟） | 1.000 | 0%，0%，0% | **采纳** | — |
| C_global_delay（全局用延迟） | 1.000 | +45.75%，+45.75%，+13.33% | 拒绝 | retention_non_inferior |
| C_bad_nuisance（伪干扰项全局） | 0.000 | −100%，−100%，−100% | 拒绝 | primary_min_rel_gain |

- `adoption_precision = 1.0`（被采纳的候选在 sealed 上仍取得 ≥10% 相对改进）；`regression_rate = 0.0`。
- 回滚演练：强制装载坏候选后回滚到好候选，哈希与预测哈希恢复，`rollback_success=true`。
- 结论：硬约束字典序能在本夹具上区分“局部有效但破坏旧能力”的候选与有范围限制的候选；这是治理规则演示，不是认知进化能力的证明。

## 3. D：最小统一闭环

流 seeds 3000..3019（4 cause × 20）。

- 每 episode：失败观测 → C1 agent 诊断 → 该原因首次出现时按 §1 合成候选（structural/shift 改结构特征；data/opt 重拟合参数）→ C3 硬约束字典序验证（validation 200..219）→ 采纳/拒绝并记忆 → 应用到后续同原因任务。
- 结果：4 个原因各采纳 1 个修正；诊断准确率 1.0；平均 MSE 从 2.707e-3 降到 7.26e-32（相对下降 1.0）。`D_closed_loop=true`。
- 这是“诊断→合成→验证→采纳/回滚→记忆”的可运行工程闭环；未覆盖 R46 §8 的跨任务族、多轮自主调度、不确定时停止、独立评测器隔离等要求。

## 4. 声明边界与下一步

- C2 的候选在通用全滞后回归面前无优势 → 只能算 L2 搜索/组合，不能算机制创造（L3/L4）。
- C3 的保留能力在 gated 候选下是构造性保持；`global` 被拒绝证明治理门有用。
- D 的 4 个修正都落在同一合成世界、同一特征 DSL、同一原因集内；不能外推为 AGI/统一智能。
- 按 R46：建立 RCD 独立目录、独立种子空间、独立协议；C1 采用非线性/部分观测/组合原因和强基线；C2 采用冻结元语言+独立参考实现+等价映射；C3 用独立评测器/封闭测试/多轮；D 跨任务族多轮循环。
