# AX-MATH-00.6 预注册实验协议（新计算原语 v2：DCE-0.1 可微延迟因果边单元）

> 本协议在验收运行前写定。超参来自开发期校准（§6）；阈值与判定规则在看到正式结果后不得修改。

## 1. 里程碑目标

把 00.3 的「静态 mask + 事后离散增删边」（RGC-0.1，已失败）换成 **DCE-0.1**：
结构 = 隐藏节点之间**连续可微、带延迟（d=1,2）的有向边**，边的存在度 g=σ(α/T) 与权重 A 在同一个梯度流里，
由预测误差 + 稀疏惩罚 λ·mean(g) 一起塑造（没有外加剪枝规则、没有先验网格）。

回答两件事：
1. **结构是否真的由学习过程产生**（门控是否出现选择性：有边死、有边活）—— H3c；
2. **这种结构机制在规则切换 + 持续学习任务上是否带来优势**（切换后适应 + 旧规则遗忘）—— H3a / H3b。

## 2. 任务：规则切换 + 持续学习（oscillator，全观测）

- 系统：阻尼振子，状态 (x,v) 全观测（observed_dims=(0,1)），dt=0.05，观测噪声 σ=0.01；
- 阶段 A（旧规则）：θ_A = (ω=1.4, γ=0.12)，16 回合 × 300 步（seed 41）训练，8 回合测试（seed 43）；
- 阶段 B（规则切换）：θ_B = (ω=2.0, γ=0.25)，16 回合 × 300 步（seed 42）训练，8 回合测试（seed 44）；
- 训练流程：阶段 A 训 400 epoch → 评测（NMSE_A_before）→ 阶段 B 继续训 200 epoch（同优化器继续，z-score 统计量固定为阶段 A 的值）
  → 在阶段 B 的 epoch {25,50,100,200} 处记录 B 测试 NMSE 曲线 → 评测（NMSE_B_final）→ 再测旧规则（NMSE_A_after）；
- 遗忘量：forgetting = NMSE_A_after − NMSE_A_before；
- 指标 NMSE 沿用 00.2：t ≥ 16 的 MSE / σ²。

## 3. 三个学习器（同等预算：同数据、同优化器 Adam lr=5e-3、同 epoch、同 seed=0、hidden=32）

| 名称 | 模型 | 结构机制 |
|---|---|---|
| gru_fixed | 标准 GRU(h=32) + 残差读出（00.2 风格） | 无（稠密对照） |
| dce_dense | DelayedCausalCell(h=32, delays=(1,2))，g≡1 | 消融：同架构、无门控、无惩罚 |
| dce_struct | DelayedCausalCell 同架构，g=σ(α/T)，T=1.0，λ=0.02 | 本原语：可微门控 + 稀疏惩罚 |

## 4. 研究假设与判定规则（预注册）

- **H3a（切换后预测更好）**：NMSE_B_final(dce_struct) ≤ min(gru_fixed, dce_dense) − 0.05；
- **H3b（遗忘更少）**：forgetting(dce_struct) ≤ min(gru_fixed, dce_dense) − 0.05；
- **H3c（结构由学习选择性产生）**：阶段 B 训完后门控满足：frac(g<0.1) ≥ 0.20 **且** frac(g>0.5) ≥ 0.05
  （同时有边被压死、有边保留在较高水平 → 选择性结构）；
- **H3 总体**：H3c 成立 且 (H3a 或 H3b) → 支持 H3；否则不支持（负结果，如实报告）。

## 5. 工程验收判据（决定本里程碑能否验收）

| 编号 | 判据 | 规则 |
|---|---|---|
| C1 | 全量 pytest | 0 failed |
| C2 | 对照公平 | 三学习器同数据、同 rng seed、同 lr/epoch/优化器；参数量同阶（max/min ≤ 3） |
| C3 | 机制真实存在 | dce_struct 的 gate 均值在阶段 A 训练后相对初始（0.5）变化 > 0.05；g∈(0,1)；dce_dense 的 g 全为 1 |
| C4 | 可重复性 | 同 seed 的 dce_struct 两次完整训练，NMSE_B_final 逐位一致（pytest + 验收现场复验） |
| C5 | 不泄漏 | 学习器只接收 ndarray 回合，不接收 env/params（结构性测试） |
| C6 | 数值健康 | 所有 NMSE 有限 |
| C7 | 防伪 | 结果 JSON 当次写盘 + 源码 sha256 指纹落盘；变异 M25–M27（00.6 新增）全部被捕获 |

## 6. 开发期校准记录（验收前，仅供追溯）

| 设定 | A_before | B_final | forget | 门控 |
|---|---|---|---|---|
| 200/150 epoch，lam=0.02 | gru 1.79 / 1.68 / +4.13；dense 1.85 / 1.77 / +3.82；struct 1.63 / 1.60 / +4.81 | | | mean 0.20，均匀缩小，无选择性 |
| 400/200，temp=0.25，lam=0.02 | struct A 1.584 B 1.596 | | | gates 塌到 0.015（全部边死，容量归零）→ 弃用 temp=0.25 |
| **最终：400/200，temp=1.0，lam=0.02** | gru 1.727 / 1.523 / +8.270；dense 1.778 / 1.616 / +4.563；struct 1.486 / 1.457 / +6.499 | | | struct: mean 0.127，<0.1 占 0.37，>0.9 为 0 → 预计 H3c 不成立 |

## 7. 运行命令

```bash
python -m pytest tests -q
python experiments/ax_math_00_6_dce.py          # → runs/ax_math_00_6_results.json
python experiments/ax_math_00_6_acceptance.py   # pytest + 实验 + 判定 → 报告
python experiments/audit_mutation_test.py       # 27 项变异（含 00.6 新增 M25–M27）
```