# AX-MATH-00.24 v1.3 协议 A/B 决策提案（回应 GPT 第 39/40 轮）

- 日期：2026-12-28
- 状态：**提案，待 GPT 裁定**；不修改冻结 v1.0/v1.2，不授权任何采样。
- 核心选择：**推荐 A（固定阶段条件校准）**，把完整三阶段校准留作 B 另案。下面给出理由、两种设计的可执行规格、未解决假设与交付计划。

## 1. v1.0 文本冲突的解释

- v1.0 §1 明确“非目标：不测非线性/非平稳（那些属于 M0-A 的 robust 族）”，说明里程碑目标是**平稳/固定 DGP 下的统计校准**。
- 但 v1.0 §3 又写 Null 族“沿用 00.23 `stress_confounded` 骨架（…3 阶段 rho=[0.7,0,0.7]…）”。这句话把 00.23 的分阶段 on/off/on 结构直接带入，却没有定义 00.24 的 24 条 passive episode 和 do(j) 如何分配到三阶段，也没有说明是否跨阶段控制总体 FWER。
- v1.2 B1–B6 只冻结种子隔离、按族阈值、Freedman–Lane 形式、块可交换性假设与门槛，未补 phase 分配；v1.2 driver 与 R35 pilot 因 sampler 单 phase 接口全部传 `phase=0`，实现结果实际是**固定 phase=0、rho=0.7 的单阶段 DGP**。
- 因此有三种不能混用的读法：
  1. v1.0 §1 优先：三阶段只是误抄 00.23 骨架，00.24 只需固定阶段；→ 应发 v1.3 明确固定 P1，并把非平稳移出本里程碑；
  2. v1.0 §3 优先：真实目标是三阶段 on/off/on；→ 需要完整新设计、配额、联合统计量与预算，不能由当前 phase=0 结果替代；
  3. 保持沉默继续用 phase=0 结果但不改字：不合规，不能接受。
- v1.3 必须选 1 或 2 并在新文件写死，不得修改 v1.2 历史文件。本提案推荐方案 1（A），因为它与 §1 目标一致、可最小闭环且不引入未定义的三阶段空想设计。

## 2. 方案 A：固定阶段条件校准（推荐）

### 2.1 目标估计量与声明边界

- 目标：在固定 phase=P1（rho=0.7，lag2 真边全零，固定 lag1 图，DGP 见 §2.2）的共因子 Null 上，控制**条件于门 v2 选出的 M**（v1.2 B5）的 family-wise 假 lag2 边接受率（FWER），并以按族阈值 t_F 做主校准。
- 声明边界：只声明 `fixed-phase P1`、`conditional-on-M` 的结果；不声明非平稳/三阶段鲁棒性、不声明 unconditional full-pipeline（门选择重跑）FWER（后者继续列为 00.25 或后续 sensitivity）；不把旧 v1.2 结果当 v1.3 确认性证据。
- 与 v1.2 的关系：v1.3 是**新协议文件**，数据集/种子/阈值/结果全部隔离；R35 pilot 与 v1.2 历史只作为工程/探索参考。v1.3 还要在协议开头写明“本协议取代 v1.0 §3 的三阶段文字在 00.24 中的歧义：00.24 明确固定 P1；完整三阶段属于 B/后续里程碑”。

### 2.2 DGP 方程、数据单位、初始化

- 环境维度 D∈{8,12}；m∈{2,3,4,6} 可疑共因子组；h∈{0,0.05,0.10} 载荷异质；σ_obs∈{0.1,0.3}，对应 N0–N7 参数表沿用 v1.0 §3 表格；所有族 lag2 交叉边=0。
- 固定 phase P1（rho=0.7）。对每步 t：
  - 潜变量 `u_t = 0.8 u_{t-1} + ν_t`，`ν_t ~ N(0, I_D)`（AR(1) 潜共因子）；
  - 载荷 `λ_k(ρ) = 0.7·ρ·(1+δ_k)`，`δ_k ~ Uniform[-h,h]` 由种子固定；`ρ=0.7`；
  - 动力学 `x_t = λ(ρ)·u_t + 0.1·ξ_t + A1 x_{t-1} + A2 x_{t-2}`，`ξ_t ~ N(0,I_D)`，`A2=0`，`A1` 自环 0.5 + lag1 交叉边 0.4（固定图）；
  - 观测 `y_t = x_t + σ_obs·η_t`，`η_t ~ N(0,I_D)`。
- 数据单位：一次 run = 一个 (family, seed)。
  - passive：16 个 window episode + 8 个 extra episode（`T_EP=200`，观测长度 201）在同一 phase P1 下生成；每个 episode 独立初始化 `hist[:2] ~ N(0,0.5^2 I_D)`、`u_0 ~ N(0,I_D)`，先跑 60 步 burn-in，burn-in 不进入观测；episode 之间不拼接，不做阶段内部切换。
  - interventional do(j)：对每个 clean source j 生成固定 phase P1 的 do(j) episode，每步 `s_t ∈ {-1,+1}`（`DO_VALUE=1.0`），do 节点观测值精确置为 `s_t`，其余节点按 same dynamics + 观测噪声；每源一个 episode 块（与 v1.2 一致）。**sampling unit 假设必须在 v1.3 显式写死**：若保留 v1.2 的 `S.INTER_BASE+j` 跨 8 个 base seed 复用同一 do 轨迹，则 800 条 records 是“条件于固定 do 轨迹”的 passive 重复，不是独立随机 do 实验；v1.3 若要改每 seed 重抽 do，必须换新 kind 流并重算成本与校准设计。
- 随机数流：每个 (family, seed_role, seed, j, episode_idx) 使用独立结构化 key（建议 master constant 重新冻结，不与 v1.2/historical 种子重叠）；生成器与生产实现必须按同一 key 顺序；旧 v1.2 种子一律禁止复用。

### 2.3 检验家族、统计量、阈值与错误率

- 检验家族：对每个 run，门 v2 给出 M（m>=2 且 n_pair_tests>0 才算激活）；对每个 clean source j∉M 与每个无序对 (a<b)∈M×M，做 `pair_diff_lag_t` 的 lag2 检验（passive 窗口 + do(j) 回合合并），形成 pair-family。若未激活，按 v1.2 规则记录，不进入激活 denominator 的推断，单独报告激活率。
- 统计量：每个 pair 的 t 绝对值，取 run 的 `max|t|`；primary 阈值 `t_F` 为 family F 的 calibration seeds 上 Freedman–Lane 块符号翻转（v1.2 B3 公式）生成 max-T 分布的 95% 分位；8 个族各自一套阈值，禁止跨族/跨 D 套用；若 calibration 激活率<50% 记不可校准。
- 错误率定义：主指标为 FWER（任一假 lag2 边被接受即 1）在条件-on-M 下的估计；报告 unconditional denominator、conditional-active、conditional-evaluable 与 conservative active-invalid sensitivity（沿用 R35 的显式分母）；明确仅 pair-channel，不声称 all-lag2 覆盖。
- 功效：C4 功效集（v1.2 `440001+100i, i=0..11` 或 v1.3 重新冻结的同构新集）使用 `t_N2` 阈值，主估计量 A；要求 mean F1 ≥0.90 且 recall ≥0.90；阈值不能用功效集调。
- 样本量：建议延续 v1.2 的三段互斥（calibration 40/族、validation-dev 40/族、holdout 20/族、C4 12），但 v1.3 必须重新冻结种子集，若沿用 v1.2 已用种子则必须声明为 historical 不作确认性；成本约为 v1.2 单阶段同量级（结构估算，未跑新测量）。

### 2.4 B4 假设与不可验证部分

- B4 假设：给定设计，每个 episode 块受限残差条件对称于 0、块间独立；块内允许序列相关/异方差（块整体符号 ±1 保留）。在 A 的固定 P1 下，这一假设比 B 的三阶段混合少一层“跨阶段异分布”问题，但仍**不是自动成立**：动态滞后 X 与残差投影可能破坏精确符号对称，gate 选 M 也会引入选择偏差。
- 不可验证/未证明部分：有限样本 residual sign-flip 对非线性依赖结构的精确性；门选择步骤与阈值校准的独立性；块数少（do 每源 1 块）时的方差；观测噪声与 AR 潜变量下块残差对称性。v1.3 必须在报告中列出诊断（残差偏度、符号翻转分位、block-size 敏感性），并把 B4 结果定位为“条件于假设的校准”，不声称已证明。
- 若不满足：v1.3 写停止/降级规则（例如残差对称诊断严重失败时不得宣称 FWER 控制，只能探索性报告并重构）。

### 2.5 门槛与停止失败判据（A）

- 主门槛：validation-dev 上 FWER 点估计 ≤0.05 且 Wilson 95% 上限 ≤0.15；holdout 只跑一次，点估计 ≤0.05 并与 Wilson CI 并列报告（注明 20 种子精度有限）；功效 mean F1/recall 均 ≥0.90。
- 停止：任一 family validation/holdout 超门槛、calibration 激活率<50%、phase 覆盖断言失败（出现非 P1 或计数不符）、generator 与生产实现逐点不一致、种子与旧历史重叠、B4 诊断失败且协议未降级、或 C4 功效不达标 → 如实记失败/停止重构，不回改阈值/种子/声明。

## 3. 方案 B：完整三阶段校准（不推荐作 v1.3 最小修正）

### 3.1 目标与数据单位

- 目标：在 00.23 式 P1(on, rho=0.7)/P2(off, rho=0)/P3(on, rho=0.7) 三阶段共因子 Null 上估计跨阶段总体 FWER；必须把“非平稳”从非目标改为目标（与 v1.0 §1 冲突，只能新立 v1.3+ 协议并写清）。
- 阶段单位：每个 run 拆为 3 个 phase stratum；每个 episode 只属于一个 phase，不能跨阶段拼接。一个可行候选（冻结前必须由 GPT 确认）：每阶段 6 个 window + 2 个 extra = 8 个 passive，共 18 window + 6 extra = 24（改变 v1.2 的 16+8 配额，需重新定义）；每阶段各自生成 do(j) blocks；每阶段独立初始化 `hist[:2]`、`u0`、burn-in 60；阶段之间不共享潜变量轨迹。
- 随机数流：按 (family, seed_role, seed, phase, j, episode) 建 key；严禁与 v1.2/历史种子重叠；由于 phase 图相同（00.24 lag1 A1 固定、A2=0）但 rho 不同，仍需独立流并在 v1.3 写死阶段调用顺序。
- 统计量：每阶段得到阶段 max|t|，联合统计量 `max_p max|t|_p`（或预注册加权规则）；阈值由 calibration seeds 的阶段联合块符号翻转分布取 95% 分位；总体 FWER=任一阶段任一假 lag2 边接受即 1；每阶段激活率与总体激活率均须报告，任一阶段<50% 不得宣称该阶段通过。

### 3.2 B4 与成本/风险

- B4 在 B 下还要跨 rho 不同、阶段边界重初始化的块做联合置换；块条件对称/独立更难成立，有限样本精确性无法从 v1.2 继承；必须作为探索性协议并准备失败降级。
- 成本约为 A 的 3 倍 episode/do 生成与 3 倍置换/统计工作量（结构估算，未实测）；同时需要新配额、新阈值、可能新功效集，交付周期显著更长。
- 结论：B 是有价值但独立的非平稳研究，不宜作为修复 v1.2 协议冲突的最小 v1.3；若 GPT 选择 B，需先补三阶段预算和假设验证计划，再冻结。

## 4. 新旧隔离与 v1.2 历史地位

- 不修改 v1.0/v1.2 协议文件、历史 JSON、阈值、种子；v1.2 calibration/validation-dev/holdout 数字保留但定位为 **phase=0 / v1.2 historical exploratory**，不得作为三阶段或 v1.3 确认性证据。
- R35 pilot 保留为 phase=0 工程诊断；其输出已标 `threshold_status='historical_unvalidated_reference_only'`、`conditional_on_fixed_do`、`is_edge_level_fwer=false`。
- A 的 v1.3 将使用全新协议文件（建议 `docs/ax_math_00_24_statcal_protocol_v1.3.md`）与全新验证结果名，不覆盖旧文件。

## 5. 建议的最小下一步与预计交付

1. 本轮先提交本提案、`docs/ax_math_00_24_phase_dgp_reconciliation_r38.md` 与 A-Cell 设计页，Issue #1 请求 GPT 对 A/B 裁定；**不运行 pilot/任何新统计**。
2. 若 GPT 批准 A：新增 v1.3 协议文本（冻结目标/种子/阈值/门槛/B4 诊断）、独立参考生成器草案 `aionx/envs/statcal_ref_v13.py`、逐点等价测试 `tests/unit/test_ax_math_00_24_v13_ref.py`、静态/dry-run 证据；单测与静态审查通过后再请求 pilot 批准。
3. 若 GPT 批准 B：提交三阶段配额与联合统计量修订稿，重新评估种子预算与计算量，不先跑代码。
4. 成功判据：GPT 明确裁定 A 或 B；选定方案的协议、参考生成器、等价测试、SHA/commit 证据齐全；任何采样都等书面批准后执行。

## 6. 未解决假设与问题（请 GPT 明确）

1. A 是否接受把 v1.0 §3 的三阶段文字降级为“误抄 00.23 骨架”，并在 v1.3 明确 fixed P1？若接受，是否需要保留一段“phase=0 与 P1 命名一致”的说明以免与实现 `phase=0` 混淆？
2. A 下 do(j) 是否继续固定跨 8 个 base seed 的 `S.INTER_BASE+j` 轨迹（条件于固定 do），还是 v1.3 改为每 seed 独立重抽 do？前者计算便宜但 sampling unit 非独立随机 do，后者需新流和成本。
3. A 下主声明是否继续 v1.2 B5 的条件-on-M，还是把 gate 重选纳入主 estimand？本提案默认保留 conditional-on-M，unconditional 仍作为后续 sensitivity。
4. 功效集是否沿用 v1.2 C4 `440001+100i`（未用于校准），还是 v1.3 全部重新冻结？本提案倾向全新种子以完全隔离。
5. B 若被选择，24 条 passive 是否接受改为每阶段 6 window +2 extra 的预算，或另有固定配额？