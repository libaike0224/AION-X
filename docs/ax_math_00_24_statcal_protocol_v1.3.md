# AX-MATH-00.24-STATCAL 预注册协议 v1.3（draft_for_review，未冻结）

- 日期：2026-12-28
- 状态：**draft_for_review**；不是冻结协议，不授权任何统计采样、`--run-pilot`、N0/N2 smoke、calibration、validation-dev、holdout、功效集、blind、历史正式种子或 4090 运行。
- 依据：GPT 第 41 轮审查（Issue #1 comment 8140066672）；v1.0/v1.2 历史文件保持原样，不被本文件覆盖。
- 本版本明确收窄并替代 00.24 中 v1.0 §3 三阶段文字带来的歧义解释；不替原作者推断写作意图。完整三阶段非平稳校准留给独立的 M0-A/后续里程碑协议。

## 0. 摘要（目标总体必须随标题一起引用）

**主目标总体**：固定阶段 **P1（ρ=0.7）**、**条件于固定 do 轨迹**、**条件于门选定且可识别的 M 配置**、**独立 gate/test 数据分割**下，共因子 Null 族 N0–N7 的 **pair-channel 假 lag2 边 family-wise 错误率**。

简称：`fixed-P1 / fixed-do / conditional-on-M-config / independent-gate-test / pair-channel FWER`。

边界：
1. 不声明三阶段（P1/P2/P3）非平稳鲁棒性；
2. 不声明随机重抽 do 的无条件推断；do 轨迹是固定条件；
3. 不声明覆盖 v9 全部 lag2 边通道的 FWER；主声明只覆盖 pair-channel 边，fallback/非 pair 边只作描述性报告；
4. 不把 v1.2 historical validation-dev 的 active-only 比例称为无条件 FWER；旧结果只作 phase=0 exploratory 历史审计；
5. 所有阈值、种子和 pass/fail 判据在冻结前只标 `[PROPOSED]`，冻结后才去掉标记。

## 1. 冻结前待确认项（本 draft 的暂定选择）

本文件按 GPT 第 41 轮要求写出可审查的暂定选择；不能从现有证据唯一确定的项集中在 `docs/ax_math_00_24_v13_open_questions.md`，GPT 确认前不视为已冻结：

- **A1 M 条件化方案**：暂定采用“按可识别 M 配置分层校准 + 不可估计配置 fail-closed”，不采用单一按族阈值；统一最坏情形 max statistic 作为备选，见 §4.2。
- **A2 gate/test 关系**：暂定主 estimand 使用独立 gate/test 数据分割；same-data 门选与 full-pipeline reselect 分列，不混作主结果，见 §4.3。
- **A3 do 总体**：暂定保留“固定 do 轨迹条件目标”，但使用 v1.3 全新 do 种子集；不把 passive replicate 当独立随机 do 实验，见 §3.4。
- **A4 DGP 载荷公式**：以现有生成器逐参数对账结果为准：P1 下 λ_k=ρ(1+δ_k)=0.7(1+δ_k)，不是 0.49；旧提案中 `0.7·ρ·(1+δ)` 是重复乘了 0.7，本 draft 更正，见 §2.3。
- **A5 种子集**：v1.3 使用全新种子表（§7，全部为 `[PROPOSED]`），不复用 v1.2/历史已用种子。

## 2. DGP 逐维、逐时刻定义（P1，固定 do）

### 2.1 常数与图

- 维度 D∈{8,12}；m∈{2,3,4,6}；h∈{0,0.05,0.10}；σ_obs∈{0.1,0.3}；T_EP=200；N_window=16；N_extra=8；burn_in=60；b0=2。
- A1∈R^{D×D}：对角元 0.5；lag1 交叉边 0.40，边集 E1={(1,0),(2,1),(3,2),(4,3),(5,3),(6,2),(7,3)}，当 D=12 再并 {(8,7),(9,8),(10,9),(11,10)}；A1[a,b]=0.40 表示 b→a。A2=0_{D×D}（全部 lag2 交叉边真值为 0）。
- 共因子组 G={D-m,...,D-1}（最后 m 个节点）。
- 潜在变量系数 a_latent=0.8；过程噪声尺度 σ_x=0.1。

### 2.2 载荷 λ 的逐维公式（与 `aionx/envs/null_families.py` 对账）

对 k∈{0,...,D-1}：

\[
\delta_k = \begin{cases}0, & h=0 \text{ 或 } k\notin G\\ U[-h,h], & h>0,\ k\in G\end{cases}
\]

当 h>0 时，δ_k 由独立固定种子 `20261228 + 1000·D + 100·m + round(1000·h)` 的 numpy `default_rng` 对 G 内节点按升序依次 `uniform(-h,h)` 生成；h=0 时严格为 0，不消耗 RNG。现有 `loadings()` 先生成 `0.7·(1+δ_k)`，再由 `_loadings_phase()` 乘 `ρ/0.7`，两者相消：

\[
\lambda_k(\rho) = \mathbf{1}[k\in G]\cdot \rho\cdot(1+\delta_k).
\]

因此 P1（ρ=0.7）时：h=0 组内 λ_k=0.7；h>0 时 λ_k=0.7·(1+δ_k)∈[0.7(1-h),0.7(1+h)]。**旧提案写的 `0.7·ρ·(1+δ)` 在 ρ=0.7 会得到 0.49，是把 LAMBDA_BASE 与 ρ 重复相乘；本 draft 更正为上式，并与现有生成器一致。** 组外 λ_k=0。

### 2.3 passive episode 逐时刻递推与 RNG 顺序

每条 episode 长度 `length=200`，设定 `n_total = burn_in + length + 1 = 261`，内部索引 s=0..260：

1. 初始化：`hist[0], hist[1] ~ iid N(0, 0.5² I_D)`；
2. 初始化潜变量 `u_1 ~ N(0,1)`（标量，所有维度共享）；
3. 对 s=2..260 顺序执行：
   - 抽标量 ν_s~N(0,1)，更新 u_s=0.8·u_{s-1}+ν_s；
   - 抽向量 ξ_s~N(0,I_D)；
   - 逐维更新
     \[
     x_s = \lambda(\rho)\cdot u_s + 0.1\,\xi_s + A_1 x_{s-1} + A_2 x_{s-2},\qquad A_2=0.
     \]
4. 取窗口 `seg = hist[60:261]`，形状 (201,D)；
5. 抽观测噪声 η~iid N(0,I_D) 形状 (201,D)，输出 `y_t = seg[t] + σ_obs·η_t`，t=0..200。

RNG 消耗顺序固定为：`hist[:2]` → `u_1` → 每步 `ν_s`（1 标量）再 `ξ_s`（D 维）→ 最后 `η`（201×D）。任何独立参考实现都必须按同一顺序，或 v1.3 另行冻结新的 stream key 规范。

### 2.4 interventional do(j) episode

对每个源节点 j，固定 do 轨迹 `s_j(t)∈{-1,+1}`，t=0..200：

1. 初始化 `hist[0],hist[1]~iid N(0,0.5² I_D)`，`u_1~N(0,1)`；
2. 抽 `s_j(0..200)`：当前实现为 `rng.choice([-1.0, +1.0], size=201)`，离散均匀、每步独立；
3. 对 idx=0..200（对应 s=idx+2）：
   - u_s=0.8·u_{s-1}+ν_s，ν_s~N(0,1)；
   - 计算 `x_s = λ(ρ)u_s + 0.1ξ_s + A_1 x_{s-1} + A_2 x_{s-2}`；
   - do 覆盖：`x_s[j] = s_j(idx)`；
   - 保存 `hist[s]=x_s`；
   - 观测先抽 `y_idx = x_s + σ_obs·η_idx`（η~N(0,I_D)），再覆盖 `y_idx[j] = s_j(idx)`。

注意：即使 do 节点的观测噪声随后被覆盖，当前实现仍消耗 `η_idx[j]` 的 RNG；v1.3 参考生成器必须保留此消耗顺序或随新 stream 规范一并冻结。固定 do 轨迹在条件目标中视为固定设计，不随 base/run seed 重抽（见 §3.4）。

### 2.5 真值 mask 与解释边界

- `truth_mask(D)`：lag1 真边=A1 非零位置；lag2 全零；所有阶段同构。
- 本版本只生成和解释 P1（ρ=0.7）；不生成 P2/P3，也不把 phase 参数映射到 P2/P3。

## 3. 抽样单位、数据分割与固定 do 目标

### 3.1 一次 run 与被动数据

- 一次 run 定义为 `(family, run_seed)` 的一次流水线执行：生成 16 条 window passive + 8 条 extra passive（每条 T_EP=200，观测 201 行），全部 P1；每条 episode 独立初始化 hist[:2]、u_1、burn-in，episode 间不拼接；算法状态按 run-level 约定从空白开始。
- 24 条 passive 的分配（暂定，见 A2）：
  - **gate/learner 集**：16 条 window passive；
  - **test 集**：8 条 extra passive；
  - 若门 inactive，不进入 pair 推断；报告激活率与 inactive run 的 fallback 记录，不混入激活分母。

### 3.2 独立 gate/test 主 estimand

- 门 v2 仅用 gate/learner 集与固定 do 轨迹训练/打分，得到 `M = {k : s_k >= ac_tau}`，m=|M|≥2 且执行 pair 通道才记 active。
- pair 检验使用 **test 集（8 条 extra passive）+ 固定 do(j) 轨迹**合并的回归；不使用 gate/learner 的 16 条 window passive。这样 `M` 的选择数据与用于 pair t 的 passive 数据不重叠。
- 该分割改变 v1.2 中 pair 通道使用 window passive 的实现；v1.3 是新协议，旧 v1.2 文件不改。

### 3.3 三个独立 estimand（不得混报）

| 代号 | 定义 | 主/次 | 允许的声明 |
|---|---|---|---|
| E2 | 独立 gate/test split：门只用 gate 集选 M，test 集+固定 do 计算 pair t | **主** | 条件于 M 配置的 pair-channel 错误率；仍需阈值按 M 配置对齐 |
| E1 | conditional-on-fixed-M：固定一个 M（不再从同一测试数据重选），在相同 M 与固定 do 下评估 pair 通道 | 次（诊断/分解） | 只对明确写出的固定 M 配置声明，不外推到其它 M |
| E3 | full-pipeline reselect：每个 calibration replicate 重跑门并重选 M，再计算 pair max-T | 次（探索） | 只报 reselect-gate pair max-T exceedance rate，不自动称 edge-level FWER |

E1/E2/E3 必须分开保存分母、激活数与区间；不得把 E3 的数字放到 E2 主结论中。

### 3.4 固定 do 条件总体

- 若沿用固定 do 轨迹设计：每个 j 的 `s_j(0..200)` 只抽一次并在所有 run 间复用；v1.3 使用全新 `[PROPOSED]` do 种子（§7），不复用 v1.2 的 `1500+j`。
- 结果标题、摘要和 JSON 顶层必须写：`conditional_on_fixed_do_trajectories=true`；样本量报告 `n_do_trajectories=D`、`n_passive_runs=N`，明确 passive replicate 数不是独立随机 do 实验数。
- 若改用每 run 重抽 do 的独立 RNG 流：必须另写预算/协议版本，不混入本版本主声明。

## 4. 检验家族、M 条件化与阈值对齐（P0/P1）

### 4.1 记号与 t 统计量

对每个 active run（M、固定 do、test passive）：

- 干净源集合 `C={j∈{0..D-1}: j∉M}`；无序对集合 `Pairs(M)={(a,b): a<b, a,b∈M}`；计划检验数 `N_planned=|C|·m(m-1)/2`。
- 对每个 j∈C 与 (a,b)∈Pairs(M)，`t_ab(j)` 是 `pair_diff_lag_t` 的 lag2 系数 t 值（d(t)=x_a(t)-x_b(t) 对 d(t-1)、x_j(t-1)、x_j(t-2)、其它干净节点各滞后、常数回归；test passive 8 条 + do(j) 201 行拼接）；若样本不足/奇异返回 None。
- 有效检验集合 `V={(j,a,b): t_ab(j) finite}`，`N_valid=|V|`。
- 成员 i∈M 对源 j 的方向证据：
  \[
  e_i(j)=\max_{b\in M\setminus\{i\}} t_{i,b}(j),\qquad
  t_{i,b}(j)=\begin{cases}t_{ab}(j),& i=a<b\\ -t_{ab}(j),& b=i<a\end{cases}
  \]
- 实际 pair-channel 边判决：`accept(i←j) = [e_i(j) >= t_F]`（仅当 j∈C 被审计且 e_i(j) 有限；阈值比较与校准定义统一用 ≥）。
- 运行级 pair 统计量：`Tmax = max_{j∈C,a<b∈M,finite}|t_ab(j)|`；若无有效 pair，`evaluable=false, Tmax=null`。

### 4.2 从 pair max-T 到 pair-channel any-false-edge 的完整映射（回应 P0-2）

对固定 M、固定 do 与 test 数据，若所有 pair 有效：

\[
\max_{j\in C,\ i\in M} e_i(j)
= \max_{j\in C,\ a<b\in M}|t_{ab}(j)|
= Tmax.
\]

因此事件 `{Tmax ≥ t_F}` 与事件 `{∃ j∈C,i∈M: e_i(j)≥t_F}`（即任一 pair-channel lag2 边被接受）一一对应；在 Null 真值 mask 中全部 lag2 边为假，故 pair-channel 错误事件为：

\[
A_{\text{pair-channel}} = \mathbf{1}\!\left[\exists j\in C,i\in M: \text{accept}(i←j)=1 \land \text{truth\_mask}[1,i,j]=0\right].
\]

在 Null 下这等价于 `1[Tmax >= t_F]`（有效 pair 非空时）。这是 **pair-channel any-false-edge** 事件，不是 v9 全 lag2 边集的 FWER：最终 `S_final[1]` 中若含 v3/v4 fallback 或非 pair 通道产生的 lag2 边，不在本主统计量覆盖内。报告必须同时给出：
- `pair_channel_any_false_edge_rate`（主，可称 pair-channel edge-level FWER）；
- `all_lag2_any_false_edge_rate`（含 fallback/非 pair 边，仅描述性，未校准前不称 FWER）；
- `n_pair_channel_edges`、`n_fallback_lag2_edges`、`n_valid_pair_tests`、`n_missing_pair_tests`；
- 若某 run 有 fallback lag2 边被接受，即使 pair-channel 未触发，也必须在 all-lag2 描述项中单独标出。

### 4.3 M 条件化与阈值分布对齐（回应 P0-1、P1-3）

**暂定主方案：按可识别 M 配置分层校准，不可估计即 fail-closed。**

- M 配置键暂定 `κ = (family, sorted(M), N_valid)`；`m`、`n_clean=|C|`、`N_planned` 由 sorted(M) 决定，`N_valid` 单独记录奇异影响。也可在冻结前决定是否把 `κ` 简化为 `(family, sorted(M))` 并把 `N_valid` 作为可行性检查。
- 校准 seeds（§7）上，对每个 `κ` 收集 gate active 且 `N_valid>0` 的 calibration runs 的 `Tmax` 样本；阈值 `t_{F,κ}` 取该样本的 `q95`（分位数估计细节与 ties 在冻结前写死）。
- 最小支持数 `[PROPOSED] n_min=20` 个有效 calibration runs（同 `κ`）：若 `n_calib_valid(κ)<n_min`，则 `t_{F,κ}=null` 且 `threshold_status="threshold_unavailable"`；不得借用同族其它 M 配置的阈值、也不得静默退回单一 by-family 阈值。
- 校准时 M 是否固定：E2 主方案中校准 run 同样独立 gate/test；每个 calibration run 用自己的 gate 选出 M，按 `κ` 分桶，只使用同 `κ` 的样本估 `t_{F,κ}`。不把不同 `κ` 混池成一个家庭阈值。
- fail-closed：若任一 active validation/holdout run 的 `κ` 没有 `t_{F,κ}`，该 run 记 `evaluation_status="unestimable_m_config"`，不计为通过；该 family 不得宣称通过。报告必须给出 `unestimable_active_fraction` 与未覆盖 `κ` 列表。
- 备选（写入 open questions，未选用）：统一最坏情形统计量 `T_wc(run)=max_{j}\max_{a<b: j\notin\{a,b\}}|t_ab(j)|`，阈值取 calibration 上 `T_wc` 的 q95，覆盖任意数据依赖的 M 子集但更保守、计算量更大；是否改用它由 GPT 冻结时决定。

**分母与报告（主/次分明）**：
- `n_planned`：全部预注册 validation runs；`n_active`：gate active；`n_evaluable`：active 且该 κ 有阈值且 `Tmax` 有限；inactive 记 false（不计入触发），但单独报告。
- 主率：`pair_channel_any_false_edge_rate_unconditional = k / n_planned`；同时报告 `conditional_active = k/n_active`、`conditional_evaluable = k/n_evaluable`、`conservative_possible = (k + active_invalid_possible)/n_planned`（active-but-invalid 按可能触发计入的保守敏感性）。
- E3（full-pipeline reselect）：只报 `reselect_gate_pair_max_t_exceedance_rate`，明确 `not_edge_level_fwer=true`，不进入主通过判据。

### 4.4 阈值与区间规则

- 8 个族各自一套（按 `κ` 再分层）；不得跨族、跨 D、跨 κ 借用。
- Wilson 95% 区间沿用 v1.2 的 z=1.959963984540054 定义。
- 若校准某族激活率 <50%：记不可校准，family 不通过；报告 activation rate。
- 任何阈值文件缺失或族/κ 缺失：`threshold_unavailable`，不得把空值当通过。

## 5. B4 可交换性假设与诊断（不声称已证明）

- 假设：给定设计，每个 episode 块的受限残差条件对称于 0；块间独立；块内相关/异方差允许。E2 下块包括 8 条 test passive（各 1 块）与 D 个固定 do 块（每源 1 块）；同一块在所有源/所有 pair 回归间共享同一符号。
- 独立 gate/test split 缓解同一 passive 同时选 M 与检验的选择问题，但不消除以下依赖：固定 do 轨迹跨 run 复用、动态滞后设计下的受限残差投影、门/学习者与 test 独立性仍依赖训练与数据生成假设；do 每源仅 1 块，对称性假设无法由单块内部检验。
- 必报诊断（只作诊断，不改冻结阈值）：块残差偏度/峰度、符号翻转分布与 q95 稳定性、block-size/块数敏感性、active/inactive 特征比较、按 M 配置的样本覆盖表。
- B4 诊断失败且协议未降级时：不得宣称 FWER 控制，只能标探索性并停止重构。

## 6. 门槛、停止与失败规则（draft 暂定，未冻结）

- validation-dev（40/族）：主 family 的 pair-channel unconditional/conditional 指标点估计 ≤0.05 且 Wilson 95% 上限 ≤0.15；所有 active validation run 的 κ 必须有阈值；activation rate ≥50%（否则不可校准/不通过）。
- holdout（20/族）：只跑一次，点估计 ≤0.05，且必须与 Wilson CI 并列；明确 20 run 仅排除明显失控。
- 功效（C4，12 seeds）：mean F1 ≥0.90 且 recall ≥0.90（用 t_N2 阈值）；不得用功效集选阈值。
- 任一条触发即如实记失败/停止重构，不回改阈值、种子、声明：validation/holdout 超门槛、activation<50%、κ 无阈值、phase 覆盖失败、generator 与独立参考实现不一致（容差 1e-12）、种子重叠、B4 诊断失败且未降级、C4 功效不达标、N0/N2 smoke 尚未书面批准。
- 本文件只定义设计；**不执行**任何采样。下一轮仅允许静态检查、dry-run、纯合成单元测试；DGP 等价测试与统计运行须 GPT 逐项批准。

## 7. 种子隔离（全部为 `[PROPOSED]`，冻结前不得使用）

| 用途 | 建议种子 | 数量 | 说明 |
|---|---|---|---|
| calibration | 600001+100i, i=0..39 | 40/族 | 只估 t_{F,κ} |
| validation-dev | 630001+100i, i=0..39 | 40/族 | 只验门槛 |
| holdout | 660001+1000i, i=0..19 | 20/族 | 只跑一次 |
| C4 功效集 | 640001+100i, i=0..11 | 12 | 只算功效 |
| 固定 do 轨迹 | 880000+j, j=0..11 | D | 固定条件；不含于 run seed |

- 与 v1.2 的 500001/530001/560001/440001 段及历史 400001/420001/00.23/501–503/pilot 810001 段均不重叠；冻结前必须生成完整 seed manifest 并断言两两无碰撞；任何重叠 fail-closed。
- 结构化 SeedSequence key 规范待随独立参考生成器实现一并冻结（当前 v2 pilot 使用 master=11_000_001 的 key；v1.3 必须另定新 master 或列明与历史流隔离）。

## 8. 与 v1.0/v1.2 及历史结果的关系

- v1.0/v1.2 文件、阈值、JSON、历史结果一律保留不改；v1.2 validation-dev 的 active-only 数字只称 conditional-on-active historical exploratory，不称无条件 FWER。
- v1.3 不是对 v1.2 失败的自动修复证据；v1.2 失败根因仍未解释。
- 旧 pilot 与 v1.2 结果不得进入 v1.3 阈值、种子或确认性结论。

## 9. 本轮交付边界（仅 draft）

本轮只提交：本 draft、`docs/ax_math_00_24_v13_open_questions.md`、修订版 A-Cell 规格。没有修改生产代码/阈值/历史结果；没有采样、没有运行 pilot/4090。后续实现与测试须等 GPT 审阅本 draft 与 open questions 后另行批准。