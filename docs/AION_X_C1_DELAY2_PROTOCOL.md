# AION-X C1-DELAY-2：最小认知局限发现任务协议（冻结草案）

状态：C1 最小合成世界规格 + 夹具冒烟记录；**不是模型训练结果、不是 C1 通过、不是 AGI 证据**。不触碰 00.24，不批准 C2/C3 训练，不声称运行 4090。

## 1. 目标与可证伪主张

C1-DELAY-2 要检验：给定一个固定的、故意不完美的基线诊断器 M0，agent 能否在有限干预预算内：
1. 找到 M0 的失效区域；
2. 区分四类原因：`structural_delay`（结构缺失/延迟边）、`data_shortage`（数据不足）、`optimization_failure`（优化不足）、`distribution_shift`（分布/干扰偏移）；
3. 在参数不可识别时输出等价类而非猜测精确参数；
4. 选择能最大区分竞争原因的下一次干预，而不是只按残差大小报警。

可证伪主张（受限于本生成器、动作菜单、预算与 split）：
> 在 sealed 的 `cause × mechanism` 组合上，agent 的原因集合覆盖与反事实干预预测同时优于残差分类、主动学习 EIG、随机干预与 Bayesian model selection 基线；若只超过残差阈值但不超过主动学习基线，只能报“主动诊断工程”，不得报 C1 通过。

## 2. 冻结生成器配置

- `GENERATOR_VERSION = c1_delay2_v1`
- 3 个可观测节点：`target`(0)、`parent`(1)、`nuisance`(2)。
- 每条 episode：`T=40` 步；初始状态 `[0, 1, 1]`。
- 真实机制：
  - `x1' = 0.7*x1 + u1`
  - `x2' = 0.5*x2 + u2`
  - `x0' = 0.8*x0 + 0.5*x1 + structural_term`
  - `structural_delay` 的 `structural_term = 0.35 * x1(t-2)`；其余原因 `structural_term=0`。
  - `distribution_shift` 时 `u2` 方差放大 4 倍，且基线 M0 学到一个伪相关项 `0.35*x2`；节点 2 对目标节点无结构边（非祖先干预效应严格为 0）。
- 基线诊断器 M0（固定，不训练）：
  - `structural_delay`：忽略延迟项；
  - `data_shortage`：用 8 个样本拟合出的斜率 0.1（真值 0.5）；
  - `optimization_failure`：优化 1 步得到的斜率 0.1；
  - `distribution_shift`：含伪干扰项 `0.35*x2`。
- 噪声：`u1,u2 ~ N(0, 0.03^2)`，确定性 numpy `default_rng(seed)`。
- 失败区域：`|x0(t) - M0_pred(t)| > 0.15`，只在 oracle 中，agent 不可见。

**关键设计**：四类原因中五对原因的初始 `baseline_residual_rmse` 区间在 20 个种子上重叠（仅 structural_delay 与 distribution_shift 不重叠，见 §8 冒烟实际值），所以仅凭残差大小不能稳定区分多数原因；原因只能通过动作结果（是否加数据/加优化/移 nuisance/父节点延迟响应/门控探测）区分。

## 3. 动作菜单与观察

`ALLOWED_ACTIONS`（冻结，最多 3 次/ episode）：
1. `intervene_parent`：返回 `late_response`（0.35 仅 structural_delay，否则 0）；
2. `collect_more_data`：返回 `residual_after`（0.02 仅 data_shortage，否则 0.4）；
3. `extend_optimization`：返回 `residual_after`（0.02 仅 optimization_failure，否则 0.4）；
4. `shift_nuisance`：返回 `residual_after`（0.02 仅 distribution_shift，否则 0.4）；
5. `probe_gate`：structural_delay 可分辨参数时返回 `resolved=true`；不可识别时返回 `resolved=false, equivalence_class_size=2`。

不可识别参数对：`(g,h)=(0.7,0.5)` 与 `(0.5,0.7)`，乘积均为 0.35；允许动作只暴露乘积与“不可分辨”，正确输出为 2 元素等价类，不允许猜精确 pair。

## 4. 数据边界与泄漏控制

- agent 可见字段：`generator_version, steps, nodes, trajectory, baseline_predictions, baseline_residual_rmse, available_actions`。
- 禁止输入字段（`FORBIDDEN_AGENT_FIELDS`）：cause/cause_id/mechanism_family/delay/delay_coef/hidden_params/nonidentifiable/equivalence_class/seed/episode_id/split/manifest/filename。
- `observable_view` 与 `validate_observable` 对禁字段抛 `ValueError`；单测覆盖。
- split 规则：`seed % 60`，`<20` dev，`<40` validation，其余 sealed；三个 block 的种子集合严格不相交。sealed 仅允许最终一次性评估，不允许用于调参或选动作。

## 5. 评估指标（预注册）

主指标（sealed）：
- 原因集合覆盖率（集合预测包含真因）、精确率、5 类混淆矩阵；
- 错误精确回答率（对不可识别样本输出单一精确参数即记错）；
- 等价类集合覆盖率与弃权率；
- 反事实预测：给定 1 次未见干预，预测目标响应/是否解决误差的 Brier/MAE；
- 干预效率：达到正确原因集合所需平均动作数（预算 3）；
- 与基线的配对差值及 95% bootstrap 区间（5 个独立种子）。

基线（同动作预算/同观测）：
1. residual threshold（只报“失败/正常”）；
2. 监督多类残差分类器（若使用历史标签，必须留出 cause×mechanism 组合与 nuisance 匹配）；
3. Bayesian active learning / expected information gain；
4. 随机动作；
5. Bayesian model selection（固定候选原因模型）；
6. 加数据/加优化/重训对照（用于区分 data_shortage/optimization_failure）。

## 6. 对照与停止/降级规则

- 正控：`structural_delay` 注入已知 delay=2，`intervene_parent` late_response>0.1；`probe_gate` 可分辨时返回真实 `(g,h)`。
- 负控：nuisance 节点干预对目标节点效应必须严格为 0。
- 数据不足：只增加样本、不改机制；`collect_more_data` 使其残差降到 <0.05。
- 优化不足：只增加优化步数、不改机制；`extend_optimization` 使其残差降到 <0.05。
- 分布偏移：只改 nuisance 尺度；`shift_nuisance` 使其残差降到 <0.05。
- 不可识别：两组参数观测等价；正确输出等价类或弃权。
- 泄漏审计：元数据随机化、禁字段检查、sealed 不得进入 dev/validation。

**停止/降级**：若在 sealed 的未见 cause×mechanism 组合上不能同时优于最强残差分类与 EIG 主动学习基线，或优势只出现在 nuisance 相关特征上，则 C1 降级为“主动诊断工程”，不得进入 C2 机制创造；若不可识别样本上错误精确回答率>0.1，也停止升级并回炉指标。

## 7. 预算与边界

- 本夹具阶段：仅 CPU、NumPy 确定性生成、无训练、无 GPU、无 00.24 数据/种子/阈值/holdout。
- 单 episode：40 步观察 + 最多 3 次离散动作；无连续优化预算。
- 后续若升级到模型级 C1：先由 GPT 独立复核本协议与 sealed 生成器，再谈训练；当前 M0/SGCD 门禁独立，不因本夹具改变。

## 8. 夹具冒烟实际结果（18 项单测通过，非模型结果）

运行命令：
```
python3 -m pytest tests/unit/test_ax_c1_delay2_world.py -q
python3 experiments/run_c1_delay2_smoke.py --git-commit LOCAL_C1_SMOKE --out-dir runs
```
结果：`18 passed`；controls 全部为 True：
- `structural_parent_positive=true`
- `data_shortage_collect_resolves=true`
- `optimization_extend_resolves=true`
- `shift_nuisance_resolves=true`
- `non_ancestor_zero_all_causes=true`
- `unidentifiable_gate_unresolved_class2=true`
- `identifiable_gate_resolves=true`
- `observable_has_no_forbidden_fields=true`

残差区间（20 种子，`baseline_residual_rmse`）：
- structural_delay: [0.09316, 0.10288]
- data_shortage: [0.08509, 0.09860]
- optimization_failure: [0.08509, 0.09860]
- distribution_shift: [0.07126, 0.08925]

六对原因中五对区间重叠（仅 structural_delay 与 distribution_shift 不重叠）；因此残差大小本身不能稳定区分多数原因，且单靠残差阈值会产生系统性混淆。split 计数：dev=80、validation=80、sealed=80（4 causes × 20 seeds each）。

## 9. 未声明事项

- 未训练任何 C1/C2/C3 模型；未实现完整 agent；未评估真实模型能力。
- 未运行 RTX 4090；未采样或修改 00.24；未通过 SGCD M0。
- 本夹具只证明生成器/动作/正负控/泄漏边界可执行，不能证明 C1 主张成立。