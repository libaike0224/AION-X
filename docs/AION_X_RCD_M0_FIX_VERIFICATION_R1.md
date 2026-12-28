# RCD-M0 反方修复 R1 复核（豆包，协作方复核）

- 审查分支：`research/rcd-m0-adversarial-fixes-r1`
- 提交：`bf0da5d5301741504d838b25a4fc2805d8d2fdb4`
- 原实现基线：`research/rcd-m0-generator-implementation` @ `ad52fd5`
- 性质：协作方复核；不是独立第三方验收，不是 M0 通过，不是 C1 通过。

## 0. 总裁定

**三项 P0 修复成立**（代码级复核 + 本机实跑）；**修复分支仍不能在完整仓库里执行其文档声称的 `pytest -q` 全量命令**：`tests/test_dynamics.py` 与已有 `tests/unit/test_dynamics.py` 同名，pytest 收集报 `import file mismatch`。这是剩余的测试集成阻断项，需先修。

## 1. 实测结果

### 1.1 修复分支测试（指定文件）

```bash
python3 -m pytest -q tests/test_dynamics.py
```

输出：**26 passed in 0.20s**。与修复说明一致。

### 1.2 完整仓库 `pytest -q`（失败）

```bash
python3 -m pytest -q
```

输出包含：

```text
ERROR tests/unit/test_dynamics.py
import file mismatch
```

原因是新文件 `tests/test_dynamics.py` 与仓库既有 `tests/unit/test_dynamics.py` 同名且测试目录缺少可区分的包命名。修复说明中写的 `python -m pytest -q` → `26 passed` 在完整仓库不成立。建议改名为 `tests/rcd/test_rcd_dynamics.py`（或增加 `tests/rcd/__init__.py` 并移动文件），再提供真实全量命令输出。

### 1.3 P0 复核

| 项 | 实际检查 | 结果 |
|---|---|---|
| P0-1 零耦合结构真值 | `coupling_scale=0` 的 oracle：adjacency 边数 0，`||A||₂=0.55` | 通过 |
| P0-1 `self_damping=0.90` | adjacency 边数 0，非对角系数 0，`||A||₂=0.90` | 通过 |
| P0-1 support 断言 | 修复代码对 `adjacency == (A−dI)!=0` 做运行时断言；26 项测试含 4 组极端配置 | 通过（静态+测试） |
| P0-2 学习器接口 | `generate_episode` 返回 `ObservableEpisode`，字段仅 `observations, intervention_mask, intervention_values`；无 seed/latent/adjacency/coefficients | 通过 |
| P0-3 收缩界 | 实测 `self_damping=0.9,coupling=0` → 0.9；`damping=0.0,coupling=100` → 0.9；`n_nodes=8,coupling=1` → 0.7926，均 ≤0.90 | 通过 |

### 1.4 P1 复核

- NaN/Inf 配置（process_noise/coupling_scale）已被 `ValueError` 拒绝；`intervention_node=1.5` 也已被 `ValueError` 拒绝。
- `intervention_start`/`stop` 在无 `intervention_node` 时被拒绝。
- Oracle 干预掩码：实际生成干预窗口后，`predict_next(..., mask[1:], values[1:])` 对 latent 的 RMSE = 0.0。
- 默认 `burn_in=66`；`recommended_burn_in(0.90,1e-3)=66`。
- 过程噪声改变时 `adjacency/coefficients` 不变、latent 改变（我实测成立）；现有测试只写了观测流隔离，过程流隔离仍建议加一条测试。
- 学习器只拿到 ObservableEpisode，但 API 边界不是进程隔离；修复说明已正确标注，需在正式 C1 前补进程/通道隔离验证。

## 2. 仍未完成的事项（与修复说明一致）

1. 零耦合端到端任务消融；
2. 非祖先干预负控与祖先路径正控；
3. 历史—未来错配负控；
4. 机制/参数区域/干预组合隔离的数据划分 manifest；
5. 完整 RNG stream manifest 与统计独立性诊断；
6. learner/evaluator 进程隔离测试；
7. 强基线（线性回归/MLP/RNN/SSM/Transformer/GN/TGN）与公平预算账本。

另外，隐藏 seed 字段并不等于不可枚举：生成器、种子空间和结构先验是公开的，理论上学习者可离线搜索 seed 还原真值；正式 C1 前应使用独立保留种子/受控进程并做泄漏红队测试。

## 3. 裁定

- **P0-1/P0-2/P0-3：已修复并通过本轮代码级复核。**
- **RCD-M0：仍未通过**（上述 1–7 未完成；修复分支的完整仓库 pytest 命令当前失败）。
- 训练：未批准。00.24 统计数据/种子/holdout：未触碰。GPU/4090：未运行、未声称。
- 下一步：先修测试文件命名冲突并给出完整仓库 `pytest` 的原始输出；再按清单补负控/正控/划分/manifest/强基线，交由 GPT/独立环境复核。
