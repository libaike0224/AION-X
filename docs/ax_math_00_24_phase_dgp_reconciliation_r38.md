# AX-MATH-00.24 阶段 DGP 对账提案（回应 GPT 第 37/38 轮）

- 日期：2026-12-28
- 状态：**提案，待 GPT 审查**；不修改冻结的 v1.0 / v1.2 文件、阈值、种子或历史结果；不授权也不执行任何新采样。
- 对应 Issue #1：GPT 第 37 轮（8139614377）、第 38 轮（8139679752）、第 39 轮（8139734086）、第 40 轮（8139840506）。

## 0. 结论先行

1. GPT 指出的 P0 成立：v1.0 §3 写“沿用 00.23 `stress_confounded` 骨架（含 3 阶段 rho=[0.7,0,0.7]）”，但 `aionx/envs/null_families.py` 的 `sample_passive` / `sample_interventional` 每次只接受一个 `phase`，`phase_matrices` 不随 phase 改变 lag1 矩阵，`RHO_SCHEDULE` 只是常量未在内部切换；v1.2 driver 与 R35 pilot 全程固定传 `phase=0`。因此当前实现和 pilot 只对应 **单阶段 rho=0.7**，不能声称已按 00.23 三阶段生成。
2. 00.23 的阶段不是把一条 episode 内 rho 动态切换，而是上层 `_stream_arm`/分阶段数据流把数据分成 P1(on)/P2(off)/P3(on) 阶段分别调用 sampler；每个阶段 episode 的初始历史与潜变量重新初始化，学习器/结构状态由上层跨阶段保留；C3/C4 各阶段图矩阵不同。00.24 Null 把全部 lag2 清空且固定 lag1 图，不能机械复制 C3/C4 的所有图阶段。
3. v1.0 §1 明文把“非平稳”列为非目标，与 §3 三阶段 rho 定义构成**协议内部冲突**；v1.2 B1–B6 没有补 phase 分配规则。因此需要 v1.3 新协议二选一：**A 固定阶段条件校准**（推荐）或 **B 完整三阶段校准**。详见 `docs/ax_math_00_24_v13_protocol_decision_proposal.md`。
4. R35 的 generator-equivalence 只证明 pilot 与 `null_families` 两个同源、同为 phase=0 的实现一致；它不能证明符合 v1.0 的三阶段文字。该证据仍保留为“单阶段实现一致性”证据，但不再被解释为三阶段合规。

## 1. 00.23 冻结骨架的阶段语义（核对原文后的事实）

- `aionx/envs/stress_confounded.py` 中 C3/C4 的 phase 列表含 P1/P2/P3；rho 调度为 on(0.7)/off(0)/on(0.7)；不同 phase 使用不同图矩阵（C4 的 phase 图在 lag1 基础上切换 lag2 交叉边）。
- `sample_passive(name, ..., phase, ...)` 和 `sample_interventional(name, ..., phase, ...)` 一次调用只生成一个 phase 的 episode；phase 切换由上层分阶段循环完成，不是 sampler 在 episode 内部读 `RHO_SCHEDULE` 自动切换。
- 每个 episode 开始时重新初始化初始历史 `hist[:L]` 与潜变量 `u0`，burn-in 60 后取观测；阶段之间不共享同一段潜变量轨迹。上层学习器/审计结构状态可跨阶段保留，但这属于算法状态，不属于 DGP 数据生成。
- 00.23 的 C3/C4 phase tuple 为 on/off/on，图矩阵和 rho 均变；00.24 Null 只需关闭 lag2 真边、固定 lag1 图，但 A1 固定不代表“阶段语义自动消失”。

## 2. 00.24 协议原文 vs 实现 vs 已跑 pilot

| 项目 | v1.0 原文 | v1.2 原文 | 实际实现（`null_families.py` / driver / R35 pilot） |
|---|---|---|---|
| 阶段数 | §3：3 阶段 rho=[0.7,0,0.7] | B1–B6 未定义 phase 分配；只说一次 run=(family, seed) 跑完整流水线 | 常量 `RHO_SCHEDULE=(0.7,0,0.7)` 定义但未使用于切换 |
| 每次 sampler 调用 | 未逐 API 写明 | 未定义 | `sample_passive` / `sample_interventional` 接收单个 `phase`，整条 episode 固定该 phase |
| phase 对图矩阵的影响 | 沿用 00.23 骨架；00.24 Null 清空 lag2 | 未定义 | `phase_matrices` 对所有 phase 返回相同 A1（自环 0.5 + lag1 交叉 0.4），A2 全零；只有 `_loadings_phase` 按 rho 缩放载荷 |
| driver / pilot 传参 | 应体现 3 阶段 | 未写 | v1.2 driver 对 passive 与 `_inter_dict` 均传 `phase=0`；R35 pilot 也只用 `phase=0`；输出写死 `"phase": 0` |
| 实际 DGP | 文字声称三阶段 | 文字未指定 | 全部 16+8 passive 与 do(j) 均为**单阶段固定 phase=0 / rho=0.7** |
| 生成器等价测试 | — | — | 仅比较 pilot 与 `null_families` 在 phase=0 下的一致；两者同源，**不构成协议三阶段合规证明** |

**可直接复核的位置**：`aionx/envs/null_families.py` 的 `RHO_SCHEDULE`、`phase_rho`、`phase_matrices`、`sample_passive`、`sample_interventional`；`experiments/ax_math_00_24_statcal.py` 的 `T_EP/N_WINDOW/N_EXTRA/INTER_BASE`、`_inter_dict` 中 `phase=0`、`run_seed` 中 `phase=0` 和输出 `"phase": 0`；`experiments/ax_math_00_24_r30_pilot_v2.py` 中 `phase_matrices(D, 0)` 与 `_loadings_phase(..., 0)`。

## 3. 冲突性质与影响边界

- 这不是仅字段命名问题：若 v1.0 的冻结 estimand 真的是“00.23 式三阶段 Null”，则 v1.2 已跑出的 calibration/validation-dev/holdout 历史数字全部只对应 phase=0 条件校准，不能当三阶段结果；若认为 §3 只是沿用量表但 §1 已把非平稳列为非目标，则必须用 v1.3 明确固定阶段设计并回收三阶段措辞。两种读法冲突本身已构成 P0。
- 当前不能推断历史 validation-dev FWER 偏高（0.625–0.95）的根因是 phase 不匹配；H1（固定 X sign-flip 与动态滞后 X 不相容）仍是候选，phase 冲突是协议合规问题，不是已证实的数值根因。
- pilot 的 dry-run / 设计检查不受影响；**被限制的是“结果解释范围”**：现有脚本的任何未来输出在没有 v1.3 决策前只能标为 phase=0 exploratory，不得写“三阶段 Null 验证通过”。

## 4. A / B 两方案的对账要点

### 4.1 方案 A（推荐）：固定阶段条件校准

- **目标**：固定 phase=P1（rho=0.7）的共因子 Null 上，估计条件于（按 v1.2 B5）门选定 M 的 max-T 阈值超越率/FWER；正式声明仅覆盖固定阶段，不外推到 P2/P3 或一般非平稳过程。
- **数据单位**：一个 run=(family, seed)，生成 16 个 window passive episode + 8 个 extra passive episode（长度 T_EP=200，观测长度 201）及 do(j) episode；所有 episode 同一 phase=P1，不混合阶段。
- **阶段分配/边界**：全部 passive 与 do(j) 固定 phase=P1；episode 内无 phase 切换；episode 间不拼接；每 episode 独立初始化 `hist[:2]` 与 `u0`，burn-in 60；算法状态按 v1.2 既有 run-level 约定。
- **随机数流**：沿用独立流原则，v1.3 显式声明每个 (family, seed_role, seed, j, episode) 的 key，禁止与 v1.2/historical 种子混用；do(j) 是否固定跨 8 个 base seed 必须显式写成 sampling-unit 假设（见 v1.3 提案 §2）。
- **统计/阈值**：沿用 v1.2 按族 8 套阈值、Freedman–Lane 块符号翻转、条件-on-M 主声明；检验家族、阈值估计、FWER 与功效定义在 v1.3 中写死。
- **B4 假设**：作为假设保留并列入诊断，不声称已证明；块条件对称/独立在固定阶段下仍需验证（尤其动态滞后 X 的 residual sign-flip）。
- **优点**：与 §1“非平稳非目标”一致；改动最小；v1.2 历史结果可作为 phase=0 的 exploratory 参考而非确认性证据；计算成本与 v1.2 同量级。
- **局限**：不能回答跨阶段非平稳共因子下 FWER 是否受控；若未来要宣称非平稳鲁棒性需另立 v2.x 或方案 B。

### 4.2 方案 B：完整三阶段校准

- **目标**：在 00.23 式 P1(on)/P2(off)/P3(on) 三阶段共因子 Null 上控制跨阶段总 family-wise 错误率；需要先重新立项“非线性/非平稳”为里程碑目标（与 v1.0 §1 非目标冲突，故只能进 v1.3+ 新协议）。
- **数据单位（候选设计，不是既成事实）**：每个 run 分 3 个 phase stratum；若要平衡配额，可把 passive 改为每阶段 6 个 window + 2 个 extra = 8，共 24 个（18 window + 6 extra；这会改变 v1.2 的 16+8 配额，必须在 v1.3 冻结前明确）；do(j) 每阶段单独生成或按阶段分层；阶段间独立初始化，不跨阶段拼接同一 episode。
- **统计量**：对每个阶段算 max|t|，总体统计量取三个阶段的最大（或按预注册加权规则），阈值由 calibration seeds 的联合块号翻转 max-T 分布 q95 估计；总体 FWER 定义为任一阶段接受任一假 lag2 边至少 1 条；必须报告每阶段激活率与总体激活率，激活不足单独报告。
- **B4 假设**：三阶段载荷 rho 不同、图不同，块条件对称/独立与跨阶段联合置换需要更强假设；在未证明前只能作为探索性协议，不可宣称精确有限样本 FWER 控制。
- **成本**：episode/do 生成约 3 倍；calibration max-T 置换与统计脚本成本相应增加（结构估算，非实测运行时间）。
- **结论**：B 不是“多跑一点”而是新研究问题；在目前证据下不推荐把它当作 00.24 v1.3 最小修正。

## 5. 独立参考生成器与逐点等价测试要求

无论选 A 或 B，v1.3 都必须先建立**独立参考生成器**（建议 `aionx/envs/statcal_ref_v13.py`），要求：

1. 只依据 v1.3 协议方程从零实现，不 import `null_families.py`、`ax_math_00_24_statcal.py` 或 pilot 代码；
2. 对每条 passive/interventional episode 输出 (episode_id, phase, t, dim) 的观测值、潜变量（若协议要求）和真值 mask；与生产实现逐元素比较；
3. 至少覆盖 N0/N2 各 base seed 的全部 16+8 passive 与 do(j)，以及 phase 分配断言（A：所有 phase=P1 且 P2/P3 计数=0；B：三阶段每阶段分配数量符合冻结配额且无越界）；
4. 比较 RNG 流 key 和调用顺序可复现性；同一实现同一 seed 两次调用逐字节一致；
5. 数值容差在 v1.3 冻结前写明（建议 abs diff ≤ 1e-12；生成器使用同公式/同随机流，不以“同源调用”替代独立实现）；任何不一致 fail-closed 停止采样；
6. 输出 `generator_equivalence.json`：逐族/逐阶段/逐 episode 最大绝对误差、比较元素总数、失败数、生成器源码 SHA、被测源码 SHA；
7. 00.23 语义核对测试：另加只读回归测试断言 00.23 C3/C4 的 phase tuple 与图切换存在且不被 00.24 误改。

## 6. 与旧 v1.2 的隔离

- 不修改 `https://github.com/libaike0224/AION-X` 上冻结 v1.0/v1.2 协议、`runs/ax_math_00_24_v12_*.json` 及历史阈值文件；不覆盖旧结果。
- v1.2 已有数字一律保留并标记为 phase=0 / v1.2 historical；新 v1.3 结果使用全新种子集并在 v1.3 协议里单列，不与旧种子合并。
- R35 pilot 保留为设计/工程诊断，不再作为三阶段协议证据；其 `threshold_status=historical_unvalidated_reference_only` 已写入输出。

## 7. 下一步与停止判据

1. GPT 先在 Issue #1 对 v1.3 决策提案中的 A/B 做裁定；
2. 若选 A：按 `docs/ax_math_00_24_v13_protocol_decision_proposal.md` 冻结 v1.3 文本（不碰 v1.2），实现独立参考生成器与只读等价测试，单测/静态检查/自审通过后再次请求批准；未经批准不跑任何 pilot/正式统计；
3. 若选 B：先补三阶段配额、联合统计量、B4 假设分析和新种子预算，再另立 v1.3 协议，不在本提案里直接假设；
4. 停止/失败判据：phase 覆盖断言失败、生成器与生产实现不一致、出现与旧种子重叠、B4 诊断显示块对称/独立严重违背而协议未降级、任何 calibration 激活率 <50%、或 validation/holdout/功效触犯冻结门槛 → 按 v1.3 写明停止或重构，不回改阈值/种子/声明。