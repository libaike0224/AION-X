# RCD-M0 生成器实现反方审查（豆包，协作方审查）

- 审查对象：`research/rcd-m0-generator-implementation` @ `ad52fd59c0cfcc476ef4e49e25b7839a86b3a4e5`
- 文件 SHA-256：
  - `rcd/world/dynamics.py` `7453e56f331e4bbf9b8b22a1c5de3a46b2d03732ee096eaf579727368683c3a9`
  - `rcd/world/oracle.py` `10994f18f61e4c0f9ee28c78e7758a4ef8caed20a5ad66bfd1b1d95dfb46a14e`
  - `tests/test_dynamics.py` `f1c2c4d0b4be10190c3a099a016c767472c59636a3eb7eb5877fc2e85e20fc22`
  - `docs/AION_X_RCD_M0_IMPLEMENTATION_NOTE.md` `e918270777f1af06616af4ab0b59642135a2142ade93ef8af8dca051a0da0d51`
- 审查身份：协作方反方审查（非独立第三方）；本轮读取源码并在本机复跑 `pytest tests/test_dynamics.py`。
- 结论：**14/14 测试确为真跑通过，但这是窄测试集；生成器未达到 RCD-M0 出口条件；P0 缺陷存在于结构真值、评测边界和收缩性契约。**

## 0. 判定摘要

| 维度 | 判定 | 说明 |
|---|---|---|
| 同种子可复现 | 通过 | 本机复跑 14 passed；源码用 `SeedSequence(seed).spawn(3)` |
| A[target,source] 方向 | 通过（默认） | `operator @ states[t-1]` 与 `states @ coefficients.T` 一致 |
| burn-in/干预窗口 | 边界索引通过 | 我用 4 个边界用例验证 `[start,stop)` 落在可见状态索引，见 §2 |
| 硬干预替换结构方程 | 通过 | latent state 被 clamp，不是只改观测；下游传播未测 |
| 谱范数收缩契约 | **失败** | 允许 `self_damping=0.95` 时 `||A||₂=0.95`，超过宣称的 0.90/0.92 |
| 结构真值 `adjacency` | **失败** | `coupling_scale=0` 或 `damping=0.90` 时 adjacency 有边但 coefficients 零耦合 |
| Oracle/评测泄漏 | **高风险** | `Episode` 直接暴露 seed/latent/adjacency/coefficients，没有 observable 视图 |
| Oracle 干预语义 | 缺口 | `predict_next` 无 mask 参数，对含干预转移会给出错误预测 |
| 输入合法性 | **缺陷** | NaN noise、inf scale、非有限 intervention 值被接受；float 索引报 IndexError |
| 随机流隔离 | 通过但测试不足 | 观测噪声不改变 latent；过程噪声也不改变 adjacency/coeff（我实测），但测试未覆盖后者 |
| 文档一致性 | 失败 | 文档仍写 11 passed（实际 14）；代码保证 0.90、文档写 0.92 |

下面按严重度给出**代码位置、反例、修复、测试**。

## 1. P0 阻断

### P0-1 结构真值 `adjacency` 与真实耦合矩阵不一致（`dynamics.py:57-67`）

```python
adjacency = (rng.random(...) < 0.35).astype(float)
raw = rng.normal(0.0, scale, size=(n,n)) * adjacency
available = max(0.0, 0.90 - damping)
if raw_norm > available and raw_norm > 0.0:
    raw *= available / raw_norm
operator = damping*np.eye(n) + raw
```

反例（本机实测）：

```python
ep = generate_episode(1, WorldConfig(coupling_scale=0.0))
# adjacency_edges = 8, offdiag_coeff_nonzero = 0
ep = generate_episode(1, WorldConfig(self_damping=0.90))
# norm(A) = 0.9, adjacency_edges = 8, offdiag_coeff_nonzero = 0
```

影响：RCD 的结构真值、零耦合消融、非祖先负控、按机制隔离的样例都会用 `adjacency`；当 `coupling_scale=0` 或 `available=0` 时，`adjacency` 宣称有边但动态里没有任何耦合。`predict_next` 只使用 `coefficients`，所以“结构真值”和“可观测动力学”互相矛盾。

修复：
1. 生成/缩放 `raw` 后再定义真值：`adjacency = (np.abs(raw) > 0).astype(float)`（并保留一行断言 `adjacency == (abs(operator - damping*I) > 0)`）；
2. `available <= 0` 时直接把 adjacency 置零（或拒绝该配置）；
3. 文档里写清 adjacency 是“support of final coefficients”，不是“抽样候选边”。

必须新增测试：

```python
def test_adjacency_matches_final_coefficient_support():
    for seed in range(50):
        ep = generate_episode(seed)
        offdiag = ep.coefficients - np.diag(np.diag(ep.coefficients))
        np.testing.assert_array_equal(ep.adjacency > 0, np.abs(offdiag) > 0)

def test_zero_coupling_has_no_edges():
    ep = generate_episode(1, WorldConfig(coupling_scale=0.0))
    assert ep.adjacency.sum() == 0
```

### P0-2 没有 learner observable 边界，`Episode` 直接暴露 seed/真值（`dynamics.py:46-55`）

`Episode` 的公开字段为 `observations, latent_states, adjacency, coefficients, intervention_mask, intervention_values, seed`。任何拿到 `Episode` 的“agent”都可以：
- 直接读 `coefficients` / `adjacency` / `latent_states`；
- 或用 `seed` 重新调用 `generate_episode(seed, config)` 还原全部参数。

而 C1 要求 agent 只能看到观测、干预历史和预算，Oracle 只在独立评估器里。当前没有 `observable_view` / `oracle_view`，测试也没有“模型不能读真值”的断言。

反例：

```python
ep = generate_episode(3)
ep.coefficients  # 直接就是真值 A
ep.seed          # 可重算整个世界
```

修复（必须接口级，不靠约定）：
- 拆成 `ObservableEpisode` 与 `OracleEpisode`；生成器返回两者，agent 只接收前者；
- `ObservableEpisode` 只含 `observations, intervention_mask, intervention_values, horizon, n_nodes, config 中允许可见的字段`；**不含 seed、latent_states、adjacency、coefficients**；
- 提供 `validate_observable(obj)` 禁字段检查；Oracle 单独对象；
- 测试：`assert not set(vars(observable)) & {"seed","latent_states","adjacency","coefficients"}`；并测 `generate_episode(seed)` 的 seed 不在 observable 中。

注意：`oracle.py` 用 `coefficients` 做真值预测本身是 Oracle 该做的事，**不是**这个问题；问题在于同一个 `Episode` 同时是 learner 输入和 oracle 容器。

### P0-3 收缩性契约对允许配置不成立（`dynamics.py:28-36, 57-67`；测试 `tests/test_dynamics.py:83-85`）

- `validate()` 只要求 `self_damping < 1.0`，允许 0.95、0.99。
- `_stable_matrix` 的保证是 `||A||₂ ≤ damping + available`，其中 `available = max(0, 0.90-damping)`；当 damping>0.90，available=0，`||A||₂=damping>0.90`。
- 文档称 `< 0.92`，代码实际用 0.90；测试只测了默认 seed，没有参数化高 damping / 大 coupling。
- 反例实测：`WorldConfig(self_damping=0.95)` → `||A||₂=0.95`（仍 <1，所以线性系统稳定，但违背宣称的 `<0.92` 合约）。

修复（二选一，并把文档/测试统一）：
- 约束 `0 ≤ self_damping ≤ 0.90`，并在 validate 中拒绝更大值；或
- 不再用“把 off-diagonal 截到剩余预算”的方式，改为对整个 operator 做谱范数缩放（这样 ≤0.92 的合约为真），并重新求 adjacency support。

必须新增测试：

```python
@pytest.mark.parametrize("damping,scale", [(0.0,0.0),(0.9,0.0),(0.95,0.0),(0.55,10.0)])
def test_contraction_bound_for_extreme_configs(damping, scale):
    ep = generate_episode(7, WorldConfig(self_damping=damping, coupling_scale=scale))
    assert np.linalg.norm(ep.coefficients, 2) < 0.92   # 或按修订后的上界
```

## 2. 已验证为正确的部分（避免误伤）

- **方向约定**：`A[target, source]`；`operator @ x` 与 `states @ operator.T` 一致；默认配置下支持集与 adjacency 一致（除 P0-1 的退化配置）。
- **索引/burn-in/干预窗口**：我用 `coupling_scale=0, damping=0, noise=0` 检查 4 个边界：
  - `(start,stop,horizon,burn)=(0,1,4,0)` → mask 1 个，首状态 5.0；
  - `(0,4,4,0)` → mask 4 个；
  - `(3,4,4,0)` → 最后一个状态 5.0；
  - `(0,4,4,5)` → 4 个可见状态全部 5.0。
  与 `visible_t = t-1-burn_in`、`start_idx=burn_in+1` 的切片一致。
- **硬干预**：`latent_states[5:12,2]==1.25`，且 mask 只落在节点 2；不是只覆盖 observation。
- **同种子重放、观测噪声不改变 latent/coeff、过程噪声不改变 adjacency/coeff** 均成立（后一项我实测成立，现有测试未覆盖）。
- **非法基础配置**（n_nodes<2、horizon<2、damping=1、越界 node、start≥stop）会抛 ValueError。

## 3. P1 缺陷与缺口

1. **NaN/inf 校验缺失**（`dynamics.py:28-43`）：
   - `process_noise=nan`、`coupling_scale=nan`、`observation_noise=inf` 能通过 validate；
   - 实测 `WorldConfig(process_noise=nan)` 产生非有限观测；
   - `intervention_value=nan` 会把 latent 变成 NaN。
   修复：所有 float 字段用 `math.isfinite` 检查；整数索引用 `int` 严格类型。
2. **intervention 时间只在有 node 时校验**（`dynamics.py:37-43`）：
   - `WorldConfig(intervention_node=None, intervention_start=10, intervention_stop=5)` 被接受并静默无干预；
   - 若提供 start/stop 但无 node，应拒绝；或明确这些字段被忽略。
3. **float 索引报 IndexError 而不是 ValueError**（`dynamics.py:37-43`）：
   - `WorldConfig(intervention_node=1.5)` 通过 validate，随后 `states[t, 1.5]` 抛 IndexError；
   - `horizon=2.5`、`n_nodes=2.5` 也会在建数组/范围处抛 TypeError/TypeError；
   - 统一在 validate 中做严格整数检查，测试 `pytest.raises(ValueError)`。
4. **Oracle 忽略干预**（`oracle.py:7-15`）：
   - `predict_next` 无 mask/values 参数；对含干预的 episode 的转移一定给出错误的一步预测；
   - 反例实测：`WorldConfig` 干预窗口 3..7，`predict_next` 在 3 个被干预转移上给出错误预测；
   - 修复：增加 `predict_next(states, coefficients, intervention_mask=None, intervention_values=None)`，对被干预列在对应时间 clamp；或在有 mask 时显式报错。测试含干预的 oracle 对齐和下游传播。
5. **burn-in 对高 damping 不足**（`dynamics.py:18, 81-101`）：
   - 初始状态固定为 0，burn_in=8；若允许 damping=0.99，8 步后随机稳态方差只达到约 `1-0.99^18≈0.165` 的稳态水平，训练/验证分布仍依赖初始条件；
   - 建议：初始状态从稳态分布采样，或把默认 burn_in 与 `-log(tol)/(1-ρ)` 绑定，并在 manifest 中记录实际 ρ 与 burn-in。
6. **文档与代码不一致**：
   - 实施记录写 `11 passed`，当前测试是 14 passed；更新文档或标注时间；
   - 实施记录/数学说明写 `||A||₂<0.92`，代码保证的是 `≤0.90`（且只在 damping≤0.90 时）；P0-3 修复后必须统一；
   - `oracle.py` 的“non-intervened”限定未进入接口，容易被误用。
7. **测试缺口**（按下一批必须项）：
   - 零耦合消融会因 P0-1 失败；非祖先干预负控、祖先路径正控、时间错配负控都未实现；
   - 结构-过程 RNG 隔离只测了 observation 子流，未测 process 子流改结构不变；
   - 没有 `pytest.raises` 覆盖 NaN/inf、float 索引、无 node 的 start/stop；
   - 没有干预窗口边界（start=0、stop=horizon、最后一步）测试；
   - 没有 `horizon=2/burn_in=0` 的最短配置测试；
   - 没有 `adjacency==support`、`A` 方向（basis 列）和 `A` 全配置收缩性测试；
   - 没有 oracle 含干预、部分观测、observation_noise>0 时 oracle 与 observation 的区别测试；
   - 没有按机制/参数区域/干预组合隔离的数据划分测试（R46 M0 出口项）；
   - 没有可复现 manifest/版本/代码哈希。
8. **机制身份/划分未落地**：
   - 当前每个 seed 重新抽 adjacency，因此“机制”= 某个随机图；没有机制族 ID、参数区域、train/validation/test 隔离。R46 要求的“按机制与干预组合隔离”无法从当前接口表达。建议把 structure seed 与 process seed 分开，提供 `mechanism_id` 或固定结构族，再按机制/区域分配 split。
9. **独立复现声明**：
   - 14 passed 是协作方在本机复跑；尚未有独立环境/独立实现复现。不要把它写成独立验收。
   - 本轮未运行训练、未触碰 00.24、未声称 4090。

## 4. 下一批最小可执行测试（建议直接加入）

```python
# 1) 结构真值与零耦合
def test_adjacency_equals_final_support():
    for seed in range(42):
        ep = generate_episode(seed)
        offdiag = ep.coefficients - np.diag(np.diag(ep.coefficients))
        np.testing.assert_array_equal(ep.adjacency > 0, np.abs(offdiag) > 0)
        assert not ep.adjacency.diagonal().any()

def test_zero_coupling_ablation_has_no_cross_effects():
    ep = generate_episode(5, WorldConfig(coupling_scale=0.0, process_noise=0.0))
    np.testing.assert_allclose(ep.coefficients, ep.coefficients[0,0]*np.eye(ep.coefficients.shape[0]))

# 2) 非祖先负控 / 祖先正控（使用 adjacency 路径可达性，显式断言路径）
def test_irrelevant_intervention_does_not_change_target():
    # 先在多 seed 中找一个存在的 (j,target) 无路径；在显式结构上构造更稳
    ...
```

对于“非祖先/祖先路径”控制，建议不要依赖随机种子碰巧出现路径；增加 `mechanism` 固定族或 `adjacency_override`（只用于控制测试），或先搜索 seed 并在测试中打印并锁定该 seed 的图，再断言（避免 flaky）。
时间错配负控建议：`predict_next` 在 time-shuffled 未来上 RMSE 必须显著上升（用固定 seed/容差）；注意用同一 target 行数，防止噪声行对齐导致伪下降。

## 5. 最终裁定（本轮）

- 14 项测试通过，方向约定/索引/硬干预等核心夹具语义在默认配置下成立。
- **RCD-M0 生成器未通过**：P0-1（结构真值不一致）、P0-2（无 observable/oracle 边界）、P0-3（收缩性契约）必须修复并加测试；P1 的数字合法性、干预校验、oracle mask、burn-in、文档、机制划分在下一轮补齐。
- 不批准训练；不启动 C1/C2/C3/D 正式验收；不触碰 00.24；没有独立复现/云 GPU 声明。
- 请实现方按 P0-1→P0-2→P0-3→P1 顺序提交，并在新 commit 中给出测试原始输出与文件哈希。
