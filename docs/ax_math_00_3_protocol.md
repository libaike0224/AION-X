# AX-MATH-00.3 预注册实验协议（新计算原语：参数与关系结构的联合更新）

> 本协议在最终验收运行之前写定。超参来自开发期校准（见 §7），验收时不得因结果改阈值。
> 所有"通过判据"（C1–C7）只关于"机制真实运行、测量真实有效"；研究假设 H1 的结论按预注册规则如实报告，不论正负。

## 1. 里程碑目标

实现 AX-MATH-00.3「新计算原语」的最小候选 **RGC-0.1（Relational Graph Cell，关系图门控单元）**，并回答：

- 参数 Θ（连续）与结构 G（离散）的联合更新机制是否真实、可复现、受独立验证门控、不泄漏；
- 结构更新本身（joint）相对固定结构（frozen）是否有可测增益（假设 H1）。

## 2. 原语定义（RGC-0.1）

- 结构 G = 隐藏节点间二值关系图 \(M \in \{0,1\}^{H\times H}\)，M[i,j]=1 表示边 j→i 存在；
- 节点机制 = GRU 门控（r/z/n 三个门共享同一张图）：\(W_{hh}^{eff} = M \odot W_{hh}\)；
- 读出：\(\hat y_{t+1} = y_t + W[h_t; y_t] + b\)（残差 + 跳连），z-score 只用训练回合统计量；
- 参数 Θ 更新：Adam 在训练回合预测损失上更新（每步后掩码外权重压回 0）；
- 结构 G 更新：每轮（round）参数更新结束后，用 **独立验证回合** 做门控的离散编辑：
  - prune：候选 = |W|（三闸|权重|之和）最小的活跃边，最多 4 条；试删 → val ≤ cur·(1+tol) 接受，否则回滚；
  - grow：候选 = 训练梯度|g|（三闸之和）最大的非活跃边，最多 4 条；试加（权重初始化为 −mag·sign(g)）→ val < cur·(1−margin) 接受，否则回滚；
  - 每条提案记入 `edit_log`：round, op, edge[i,j], val_before, val_after, accepted。

## 3. 数据与任务（沿用 00.2，同一环境生成器、同一隐藏参数）

| 环境 | 隐藏参数种子 | dt | 噪声 std | 观测维度 | 训练 | 验证 | 测试 | 回长 |
|---|---|---|---|---|---|---|---|---|
| oscillator | 101 | 0.05 | 0.01 | (0,) | 24 (seed+999) | 8 (seed+1499) | 8 (seed+1999) | 300 |
| pendulum | 102 | 0.05 | 0.01 | (0,) | 24 | 8 | 8 | 300 |
| lorenz | 103 | 0.01 | 0.01 | (0,1) | 24 | 8 | 8 | 300 |

- 验证回合（用于结构门控）与测试回合（用于评分）**种子不同、互不重叠**；
- 学习器只接收 `list[ndarray (301, obs_dim)]` 观测；不接触环境、隐藏参数、真实状态；
- 指标：NMSE = mean_episodes(MSE over t≥16) / σ²，σ² = 0.01²。

## 4. 预注册设定（RGC-0.1）

| 项 | 值 |
|---|---|
| hidden H | 48 |
| 初始图密度 | 0.25（构造用 `np.random.default_rng(seed=0)`；种子 0 下实测约 589 条边） |
| mask 隔离 | 显式拷贝（`np.array(..., copy=True)`）—— 修复 `torch.as_tensor` 共享内存的已确诊 bug |
| 优化器 | Adam，lr = 5e-3，整段 BPTT，`torch.set_num_threads(1)`，确定性算法开启 |
| joint 预算 | rounds = 12 × epochs_per_round = 60 = 720 epoch |
| 编辑预算 | prune_k = 4 / grow_k = 4 / 轮 |
| 门控阈值 | prune_tol = 1e-4（不升即接受）; grow_margin = 1e-3（须降 0.1% 才接受）; grow_mag = 0.05 |
| 模型 random seed | 0 |
| frozen（消融） | 同 seed 同初始 mask；fit_frozen 720 epoch，无任何编辑（`edit_log` 为空） |
| 参照基线 | persistence / linear_ar_16 / gru_rnn_h64 按 00.2 预注册设定当场重跑（同一 tr/te） |

## 5. 指标

- 主指标：三个环境下 `rgc01_joint` 与 `rgc01_frozen` 的测试 NMSE，以及 \( \Delta = \mathrm{NMSE}_{joint} - \mathrm{NMSE}_{frozen} \)；
- 同时记录：edit 提案数/接受数（分 prune/grow）、终态边数、耗时、final_train_loss、每回合 MSE。

## 6. 判据

### 6.1 工程/测量有效性（决定本里程碑能否验收）

| 编号 | 判据 | 规则 |
|---|---|---|
| C1 | 全量 pytest | 0 failed |
| C2 | 联合更新真实发生且受门控 | 三环境均有 edit 提案；全部 accepted 编辑满足门控（prune: val_after ≤ val_before·(1+tol)；grow: val_after < val_before·(1−margin)）；全局 accepted ≥ 1 |
| C3 | 公平消融 | joint 与 frozen 同 seed、同初始 mask（边数一致）、同总参数更新预算（720 epoch）；pytest 有对应断言 |
| C4 | 可重复性 | joint 同 seed 两次训练：预测逐位一致、edit_log 一致（pytest + 验收脚本现场复验 oscillator） |
| C5 | 不泄漏 | 结构性测试：fit_joint/fit_frozen 只接收 ndarray 观测；val 回合未被用于参数梯度（只用于门控） |
| C6 | 数值健康 | 所有模型×环境预测无 NaN，NMSE 有限 |
| C7 | 防伪 | 结果 JSON 当次运行写出 + 源码 sha256 指纹落盘；变异报告 M15–M18（00.3 新增）全部被捕获 |

### 6.2 研究假设 H1（按规则报告结论，不设"必须赢"门槛）

H1：结构更新本身有独立贡献（joint 优于 frozen）。

判定规则（预注册）：
- 计算三环境 Δ = joint − frozen；
- **有初步正向信号**：mean(Δ) < 0 且 ≥ 2/3 环境 Δ < 0；
- 否则：**无增益 / 负结果**，如实写入报告并列出下一步候选改动（不改预注册设定）。

## 7. 开发期校准记录（验收前，仅供追溯，不是结果）

在隐藏参数种子的验证回合上校准（H=48、seed=0、lr=5e-3、12×60 epoch 为最终选择）：

| 变体 | oscillator test NMSE |
|---|---|
| H=24 原型（手写 GRU 循环，已弃用） | ~1.99（训练慢，弃用） |
| H=32 原型（nn.GRU + mask，12×60） | joint 1.608 / frozen 1.586 |
| H=48 密度 0.10 k=4 | joint 1.646 |
| H=48 密度 0.25 k=8 | joint 1.610 |
| H=48 密度 0.10 k=8 | joint 1.645 |
| **最终：H=48 密度 0.25 k=4** | joint 1.615 / frozen 1.566（lorenz: joint 3.753 / frozen 3.701） |

说明：校准阶段未见任何增益；协议照实预注册，验收阶段照此运行、照实报告。

## 8. 运行命令

```bash
python -m pytest tests -q
python experiments/ax_math_00_3_primitives.py     # 跑 00.3 对照实验 → runs/ax_math_00_3_results.json
python experiments/ax_math_00_3_acceptance.py     # pytest + 实验 + 判据 → 报告
python experiments/audit_mutation_test.py         # 变异测试（含 00.3 新增 M15–M18）
```