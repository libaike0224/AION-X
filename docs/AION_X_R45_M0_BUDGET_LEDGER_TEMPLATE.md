# AION-X R45 M0 预算账本模板（预注册用，尚未用于训练）

状态：模板草案；不授权训练、不授权 00.24 采样、不声称 4090 已运行。  
目的：在任何 SGCD M0/M1 模型训练前先冻结“状态容量、计算、资源、数据/优化、搜索公平、基线、Oracle”口径；禁止看完结果再改账本。

## 1. 状态容量账本（按持久循环状态标量计数）

```json
{
  "model_id": "<name>",
  "seed": 0,
  "state_capacity": {
    "node_state_scalars": 0,
    "edge_state_scalars": 0,
    "memory_slots": 0,
    "memory_slot_dim": 0,
    "ssm_or_rnn_hidden_scalars": 0,
    "transformer_kv_cache_scalars_at_context_L": 0,
    "discrete_topology_bits": 0,
    "discrete_type_slots": 0,
    "total_continuous_state_scalars": 0,
    "total_discrete_state_bits": 0,
    "structural_rewrite_state_scalars": 0
  },
  "trainable_params": {
    "total": 0,
    "embedding_or_input_projection": 0,
    "recurrent_or_message_passing": 0,
    "edge_or_relation_params": 0,
    "readout": 0,
    "rewrite_or_controller": 0
  },
  "notes": "state capacity ≠ parameter count; report both"
}
```

验收口径（草案，待 GPT 冻结）：
- 等状态容量比较：`total_continuous_state_scalars` 组间相对差 ≤5%；`discrete_topology_bits`、`discrete_type_slots`、`structural_rewrite_state_scalars` 单独列，不用参数量替代状态容量。
- TGN 需拆 node memory / edge memory / time encoding；若只改节点 memory，不得冒称“edge-memory TGN”。
- P1 需拆 `r_ij` 连续边状态、结构重写状态、回滚快照；`P1 无重写` 与 `P1 有重写` 分列。

## 2. 计算账本（forward / backward / 训练 / 搜索 / 重写）

```json
{
  "model_id": "<name>",
  "compute": {
    "forward_flops_per_step": 0,
    "backward_flops_per_step": 0,
    "bptt_or_truncation_length": 0,
    "rollout_steps": 0,
    "train_flops_per_episode": 0,
    "total_train_flops": 0,
    "optimizer_steps": 0,
    "hyperparam_trials": 0,
    "validation_accesses": 0,
    "early_stopping_metric": "<name>",
    "early_stopping_patience": 0,
    "intervention_budget_train": 0,
    "intervention_budget_eval": 0,
    "rewrite_search_flops": 0,
    "rewrite_verify_flops": 0,
    "rewrite_rollback_flops": 0,
    "notes": "all rewrite/search/rollback/validation costs included"
  }
}
```

验收口径（草案）：
- 等 FLOPs 比较：`total_train_flops` 与 `forward_flops_per_step` 分别报告；主比较预先指定其中一组，不能事后择一。
- 推理延迟、峰值 RAM/VRAM、吞吐量另报（见 §3），不能只报 FLOPs。
- 若 `rewrite_*` 无法对齐，单列差额并说明是否给 P1 额外预算；不得隐藏。

## 3. 资源与运行环境账本

```json
{
  "env": {
    "python": "<version>",
    "numpy": "<version>",
    "torch": "<version or null>",
    "cpu": "<model/count>",
    "gpu": "<model/count or none>",
    "cuda": "<version or null>",
    "peak_ram_mb": 0,
    "peak_vram_mb": 0,
    "wall_clock_sec": 0,
    "tokens_or_episodes_per_sec": 0
  }
}
```

## 4. 数据、优化与上下文

```json
{
  "data": {
    "generator_version": "sgcd_r44_probe_v1",
    "generator_config_sha256": "<64 hex>",
    "n_train_episodes": 0,
    "n_val_episodes": 0,
    "n_test_episodes": 0,
    "split_by": "mechanism_or_combination_not_random_rows",
    "context_length_L": 0,
    "phase_lengths": [10, 15, 5],
    "noise_mode": "independent_eval; paired_CRN_diagnostic_only",
    "intervention_schedule_sha256": "<64 hex>"
  },
  "optimizer": {
    "name": "<name>",
    "learning_rate": 0.0,
    "batch_size": 0,
    "weight_decay": 0.0,
    "grad_clip": 0.0,
    "seed_list": []
  }
}
```

禁止进入模型输入：`r_state`、`r0`、`noise_seed`、`episode_id`、`manifest`、`seed`、`filename`。

## 5. 基线清单（同一生成器、同一划分、同一预算）

| 组 | 模型 | 必比项 | 备注 |
|---|---|---|---|
| B0 | 固定 MLP | 短窗口输入 | 基本信息缺失对照 |
| B1 | full-history RNN/GRU | 全历史 + do 标志 | 固定截断/状态重置 |
| B2 | full-history SSM | 全历史 | 固定状态维度/上下文 |
| B3 | full-history Transformer | 全历史因果 mask | 固定层数/头数/上下文长度；禁止未来信息 |
| B4 | SINDy / symbolic regression | 适用最小可解析任务 | 方程发现强基线 |
| B5 | Koopman/线性潜动力学 | 适用任务 | 线性潜表示基线 |
| B6 | TGN 边记忆版 | 明确 edge memory 更新/初始/读出 | 不用节点 memory 冒称边记忆 |
| B7 | GN/Graph ODE 递归边状态（无重写） | 与 P1 等状态/等 FLOPs | 隔离重写贡献 |
| B8 | P1 无重写消融 | 同状态容量 | 必做 |
| B9 | P1 有重写候选 | 计入重写/回滚成本 | 不计入则不得称收益 |
| B10 | 随机变量提案 / 随机干预 | 消融对照 | 检验主动选择收益 |
| Oracle-1 | 已知完整动力学参数 + 读真实 r | 严格上界 | 不参与普通模型排名 |
| Oracle-2 | 仅读真实 r（参数未知） | 中间参照 | 与 Oracle-1 分开 |

## 6. Manifest/结果冻结字段

每次运行输出 JSON 至少包含：
- `git_commit`、`generator_version`、`config_sha256`、`manifest_sha256`；
- `code_sha256`（脚本/测试）、`environment`（Python/NumPy/CUDA/CPU/GPU）；
- `seed_a/seed_b`、`paired_common_random_numbers`（true/false）、`noise_mode`；
- 逐 episode：`y_i/y_j/y_k/do_i/do_j/do_k` 哈希，禁止把 `r_state` 放进模型输入；
- 结果：逐 seed 原始指标、均值/区间、失败/回滚记录；禁止只保留汇总分数。

## 7. 当前 M0 状态（如实标注，R46 更新）

- 已实现并测试：纯合成三阶段探针的固定时序、祖先路径正控（`k->j->i`，Phase I 干预）、非祖先负控（`k`/`m` 自主节点）、CRN/独立噪声模式、仅观测输入的可识别性接口、known-dynamics 噪声重复统计、known-dynamics r 网格后验/混淆矩阵、`known_alpha_local_design_rank` 局部诊断、历史—未来与分类标签置换夹具诊断、元数据重排/禁字段审计、完整运行 manifest 生成器。
- 尚未完成：完整 M0 多任务族最小合成世界、一般 unknown-dynamics 的全局/部分识别分析、独立参考生成器对照、M0 正式验收；因此 **M0 未通过，训练未批准**。
- 00.24 仍独立阻断；未运行 4090。

## 8. 可执行填写实例与计算定义（R46，示例，不是训练授权）

以下数值仅用于说明账本如何填写与如何计算，**不是已训练模型结果，也不是冻结后的预算**。GPT 尚未冻结口径前不得据此启动训练。

### 8.1 状态容量计算定义

```text
total_continuous_state_scalars =
    node_state_scalars + edge_state_scalars
  + memory_slots * memory_slot_dim
  + ssm_or_rnn_hidden_scalars
  + transformer_kv_cache_scalars_at_context_L
  + structural_rewrite_state_scalars
total_discrete_state_bits =
    discrete_topology_bits + discrete_type_slots * type_bits_per_slot
```

- 连续状态与离散状态分开报；`trainable_params` 另报，不得用参数量替代状态容量。
- TGN 必须分列 `node_memory_scalars`、`edge_memory_scalars`、`time_encoding_scalars`；只改节点 memory 时不得填成 edge-memory TGN。
- P1 必须分列 `r_ij` 连续边状态与重写/回滚快照；`P1 无重写` 与 `P1 有重写` 分两行。

### 8.2 计算定义与填写实例（手算示例）

定义：一次乘加按 2 FLOPs 计；反向传播按前向的 2 倍估算；所有搜索/验证/重写/回滚成本单列，不计入“纯训练”行时必须另加总账。

```json
{
  "model_id": "B1_full_history_GRU_example",
  "state_capacity": {
    "node_state_scalars": 0,
    "edge_state_scalars": 0,
    "memory_slots": 0,
    "memory_slot_dim": 0,
    "ssm_or_rnn_hidden_scalars": 32,
    "transformer_kv_cache_scalars_at_context_L": 0,
    "discrete_topology_bits": 0,
    "discrete_type_slots": 0,
    "total_continuous_state_scalars": 32,
    "total_discrete_state_bits": 0,
    "structural_rewrite_state_scalars": 0
  },
  "trainable_params": {
    "total": 3456,
    "embedding_or_input_projection": 0,
    "recurrent_or_message_passing": 3456,
    "edge_or_relation_params": 0,
    "readout": 0,
    "rewrite_or_controller": 0
  },
  "compute": {
    "forward_flops_per_step": 110592,
    "backward_flops_per_step": 221184,
    "bptt_or_truncation_length": 30,
    "rollout_steps": 30,
    "train_flops_per_episode": 9953280,
    "total_train_flops": 9953280000,
    "optimizer_steps": 1000,
    "hyperparam_trials": 1,
    "validation_accesses": 1000,
    "early_stopping_metric": "val_loss",
    "early_stopping_patience": 5,
    "intervention_budget_train": 0,
    "intervention_budget_eval": 0,
    "rewrite_search_flops": 0,
    "rewrite_verify_flops": 0,
    "rewrite_rollback_flops": 0,
    "notes": "示例：d_in=2,d_h=32,batch=16,L=30,episodes=1000,1 seed；GRU params=3*(2*32+32*32+2*32)=3456；forward/step=2*3456*16=110592；backward≈2*forward；train/episode=(fwd+bwd)*30；total=episode*batch 对齐后手算"
  }
}
```

计算过程（便于审计）：

```text
GRU_params = 3 * (d_in*d_h + d_h*d_h + 2*d_h)
           = 3 * (2*32 + 32*32 + 2*32) = 3456
forward_flops_per_step = 2 * GRU_params * batch
                       = 2 * 3456 * 16 = 110592
backward_flops_per_step ≈ 2 * forward_flops_per_step = 221184
train_flops_per_episode = (forward + backward) * L
                        = (110592 + 221184) * 30 = 9953280
total_train_flops = train_flops_per_episode * n_train_episodes
                  = 9953280 * 1000 = 9953280000
```

### 8.3 P1 最小填写实例（占位，不是实测）

```json
{
  "model_id": "B9_P1_with_rewrite_example",
  "state_capacity": {
    "node_state_scalars": 64,
    "edge_state_scalars": 96,
    "ssm_or_rnn_hidden_scalars": 32,
    "memory_slots": 0,
    "memory_slot_dim": 0,
    "transformer_kv_cache_scalars_at_context_L": 0,
    "discrete_topology_bits": 16,
    "discrete_type_slots": 4,
    "total_continuous_state_scalars": 288,
    "total_discrete_state_bits": 16,
    "structural_rewrite_state_scalars": 96
  },
  "notes": "示例：4 nodes * 16 = 64；6 edges * 16 = 96；hidden=32；rewrite snapshot=96；连续合计=64+96+32+96=288。B8 P1 无重写应把 rewrite snapshot 置 0 后重报，不得复用本行。"
}
```

### 8.4 公平性口径（待 GPT 冻结）

- 主口径建议：`total_train_flops` 作为“训练+搜索/验证/重写/回滚”总预算；同时报 `forward_flops_per_step` 作为单步部署成本。GPT 若选其他主口径，必须事前冻结，不能在结果后择一。
- 等状态容差：`total_continuous_state_scalars` 组间相对差候选阈值为 1%、5%、10% 三档敏感性检查；**当前不冻结 5%**，先报告三档下基线排序是否变化，再由 GPT 裁定。
- 搜索/验证/干预/早停：`optimizer_steps`、`hyperparam_trials`、`validation_accesses`、`intervention_budget_train/eval`、`early_stopping_*` 必须填实际值；未搜索/未验证填 0 并注明“未做”，不得留空或省略。
- 重写成本：`rewrite_search_flops + rewrite_verify_flops + rewrite_rollback_flops` 必须计入总账；无法与 B7/B8 对齐时单列差额并说明是否给 P1 额外预算。
- Oracle：Oracle-1（已知完整动力学参数+读真实 r）是严格上界；Oracle-2（仅读真实 r，参数未知）单列，不参与普通模型排名。