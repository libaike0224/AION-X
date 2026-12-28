# AX-MATH-00.24 v1.2 统计校准失败：根因审计表与最小实验提案（R30，草案）

- 日期：2026-12-28
- 作者：豆包（执行方）
- 状态：**仅静态审计 + 已有 v1.2 报告汇总；未运行任何新统计实验，未写入/修改 v1.2 冻结协议，未运行 calibration / validation-dev / holdout / 功效集 / blind，未使用任何正式统计种子。**
- 对应审查：GPT 第 29 轮（comment 8138932718）、第 30 轮（comment 8138954180）；DeepSeek R28 复核（comment 8138920359）。
- 目标：先交出数据流/估计量/置换/阈值逐步审计表、根因候选、最小复现脚本与可审批的 pilot 设计；等 GPT/DeepSeek 审查通过后再运行任何新统计。

> 本文所有数值分两类：
> 1. **已有 v1.2 历史报告数值**：来自仓库中已有的 `runs/ax_math_00_24_v12_calibration.json` 与 `runs/ax_math_00_24_v12_validation_dev.json`，本文只做只读汇总；不是本轮新跑。
> 2. **静态代码事实**：来自远端分支 `work/ax-math-00-24-diag01` 的 v1.2 源码，未执行。

---

## 0. 结论摘要（先给判断，不冒充已实验验证）

1. **v1.2 validation-dev FWER 0.625–0.95 是真实的失败，不是小数点或 CI 问题**；已有报告里 validation-dev 的观测 `max_abs_pair_t` 分布整体高于 calibration 受限符号翻转零分布（例如 N0 观测中位数 4.126 vs 零分布 q50 2.248、q95 3.549，超过阈值的 run 比例 0.85，与 FWER 0.85 一致）。
2. 目前最优先的根因假设是 **H1：固定 X 的 restricted-residual sign-flip 与动态滞后回归不相容**。`pair_diff_se._design` 的 X 含 `d(t-1)`、`x_j(t-1)`、`x_j(t-2)`、干净节点滞后项，是动态随机设计；但 v1.2 置换只改 `y* = X0γ̂ + s_g e0`，**不重建滞后 X**，因此置换后的 `(X, y*)` 不属于原零假设 DGP 的样本空间。GPT 第 30 轮这一条静态判断可从源码直接确认。
3. **H2：e0 是受限模型投影残差，不是已知对称的创新块**。`restricted_perm_max_abs_t` 用 episode 块符号翻转 `e0`，但 `e0=(I-H0)ε` 的投影矩阵 `H0` 跨 block 混合、且不保证逐 block 精确对称；`_restricted_reg` 只记录/保证了全局 `X0'e0≈0`，没有证明块级条件对称。
4. **H3：conditional-on-M 门选择未在置换中复现**。`M={k: s_k≥AC_TAU}` 由同一观测 episode 的 learner/触发分数选出；置换和 validation 都固定这个 M，B5 的声明也只是 conditional-on-M。这不覆盖“同数据选门再检验”的全流水线 FWER；必须单独隔离条件化与 full-pipeline 重选门。
5. **H4（必须单列的竞争解释）：零假设的“结构 lag2 系数为 0”不等于当前 pair-diff IID-OLS 统计量的有限样本零分布正确**。DGP 含共同潜变量 `u_t`、观测噪声 `x_obs=x+ε`（尤其 N7 `sigma_obs=0.3`）、动态滞后设计；回归设计里还包含 `d(t-1)`，即使结构 `A2=0`，OLS 的有限样本/t 统计量也可能受测量误差、滞后依赖和模型近似影响。H1/H2 解释“置换零分布为什么错”，H4 解释“观测 t 为什么本身就可能偏大”；两者必须分开验证，不能混为一个结论。
6. 另发现一个**统计量家族口径不一致**的小但明确的问题：v1.2 阈值只覆盖 pair-diff 通道，但 validation 的 `fp_run` 统计 `S[1]` 的全部 lag2 边；已有 validation-dev 中 N7 seed 533001 有一条非 pair 通道 lag2 假边 `(target=3, source=1)`（`susp={4,5,6,7}`，3 和 1 都在 clean）。它只影响 1/40 run，解释不了 0.625–0.95 的主失败，但在下一版必须对齐或明确分开统计。
7. 当前不建议：调低阈值、换种子、剔除失败 run、把 B5 改口成无条件 FWER、或继续扩展 prune ledger。下一步应先做本文 §5 的 pilot 机制判别实验；**方案审批前不运行**。

---

## 1. 已有 v1.2 报告复核（只读汇总）

### 1.1 calibration 阈值与 validation-dev 观测统计量

| family | 历史阈值 t_F (q95) | perm q50 | perm q99 | validation `max_abs_pair_t` 中位数 | validation 超过 t_F 的 run 比例 | validation FWER 点估计 |
|---|---:|---:|---:|---:|---:|---:|
| N0 | 3.5489 | 2.2477 | 4.1314 | 4.1265 | 0.850 (34/40) | 0.850 |
| N1 | 3.9767 | 2.7298 | 4.5340 | 4.6336 | 0.850 (34/40) | 0.850 |
| N2 | 4.5523 | 3.2717 | 5.1330 | 5.4943 | 0.950 (38/40) | 0.950 |
| N3 | 9.5686 | 8.2220 | 10.1012 | 10.4303 | 0.950 (38/40) | 0.950 |
| N4 | 10.0523 | 8.7619 | 10.6039 | 10.8241 | 0.900 (36/40) | 0.900 |
| N5 | 3.9047 | 2.7510 | 4.4206 | 4.5415 | 0.925 (37/40) | 0.925 |
| N6 | 4.0534 | 2.8910 | 4.5573 | 4.9472 | 0.925 (37/40) | 0.925 |
| N7 | 4.1792 | 3.0131 | 4.7273 | 4.3881 | 0.625 (25/40) | 0.625 |

读法：
- 8/8 族 validation `max_abs_pair_t` 的中位数都高于对应 calibration 零分布 q50，且 6/8 族中位数高于 q95；这不是单一族的偶发。
- 8/8 族 calibration `m_susp_dist` 都是**固定值**（N0=2, N1=3, N2=4, N3=6, N4=4, N5=4, N6=4, N7=4；40/40 run 相同），说明门在这些历史种子上几乎完全按组大小选中了预设共因子组，但这不证明 conditional-on-M 推断自动有效。
- calibration 每族 `n_active_as_perm=40`，每 run `n_perm=2000`，`n_perm_total=80000`，阈值 `np.quantile(Tall, 0.95)`（numpy linear）。

### 1.2 假阳性通道分布（已有 JSON 的只读统计）

- validation-dev 全部 FP run 的 lag2 边里，**只有 1 条边不在 pair-diff 通道**：N7 seed 533001，`lag2_edges=[[3,1],[4,3]]`，`susp=[4,5,6,7]`；其中 `[3,1]` 的 target=3、source=1 都是 clean，不是 `susp × clean` 的 pair-diff 边。其余所有 lag2 假边均为 `target∈susp, source∉susp`（pair 通道）。
- 该发现把“阈值只校准 pair 通道，但 `fp_run` 统计所有 lag2 边”列为独立口径问题；它不解释 0.625–0.95（即使 N7 去掉这 1 条仍为 24/40=0.60）。

---

## 2. 数据流 / 估计量 / 置换构造 / 阈值计算逐步审计表

> 代码位置以远端分支 v1.2 版本为准：`docs/ax_math_00_24_statcal_protocol_v1.2.md`、`experiments/ax_math_00_24_v12.py`、`aionx/primitives/pair_diff_se_v12.py`、`aionx/primitives/pair_diff_se.py`、`aionx/envs/null_families.py`、`aionx/primitives/adaptive_budget_v9.py`（已有 v9 逻辑）。

| 步 | 位置 | 实际做什么（代码事实） | 是否保持零假设 / 条件 | 风险 / 本轮审计要点 |
|---|---|---|---|---|
| 0 | `null_families.py` `phase_matrices` / `sample_passive` / `sample_interventional` | 真值 `A2=0`（无 lag2 交叉边）；`A1=0.5 I + 0.40*lag1_edges`；组节点加载共同 AR(1) 潜变量 `u_t=0.8u_{t-1}+η_t`，载荷 0.7（h>0 时固定种子扰动）；过程噪声 `noise_std=0.1`；观测 `obs=x+σ_obs ε`；passive episode 长 201，burn-in 60；do(j) 整段随机 ±1，观测节点精确 ±1，seed `1500+j` 固定。 | 数据本身是 null（A2=0）；但 **do episode 对同一 family 的所有 run 固定**（不是每 run 新抽），统计推断实际条件在固定 do 设计上。 | 需在下一版显式写明“条件于固定 do episodes / 或每 replicate 重抽 do”两种口径；当前 calibration 与 validation 用同一个 `_inter_dict`。N5/N6 有 h>0，组内载荷不同，共因子对差分不再完全抵消，需单独检查。 |
| 1 | `_pipeline`（v12 驱动） | `eps = sample_passive(..., n_ep=24, T_EP=200, seed)`；`inter=_inter_dict(D,m,h,so)`；把 `eps[:16]` 当 `passive_window`、`eps[16:]` 当 `extra_passive`；调用 `adapt_triggered_adaptive_v9`；输出 `s`、最终 `S`。 | 观测侧。 | 24 个 passive 中 16 用于窗口、8 用于扩展；audit 时 regression 池只使用 `eps[:16]` + do(j)，把 8 个 extra 排除（需在协议中固化）。 |
| 2 | `adaptive_budget_v4/v9` | 由 `passive_window` 拟合 learner，`confound_trigger_v2` 得 `audit, s, ac_raw, cc`；`s_k` 是节点触发/可疑分数。 | 门选择使用观测数据。 | `M` 依赖同一观测数据的 `s`。 |
| 3 | `audit_edges_v6`（v9） | `M={k:s_k≥ac_tau}`；`clean={k:s_k<ac_tau}`；对每个源 `j∈clean`，用 `passive_eps(16)+do(j)` 对每个无序对 `(a,b)⊂M` 做 `pair_diff_lag_t`；`n_pair_tests` 累计，`max_abs_pair_t` 取全轮最大值。 | conditional-on-M；M 由观测数据选出，之后固定。 | 圆环：如果 `M` 由同一数据选出，条件于 M 的置换不自动给无条件 FWER；而且 round1/round2 的选择可能使同一 family 的测试集合/次数依赖数据。 |
| 4 | `pair_diff_se._design` / `pair_diff_lag_t` | 每 episode 从 `mx=2` 起抽行；`y_t=x_a(t)-x_b(t)`；X 列=`[d(t-1), x_j(t-1), x_j(t-2), 其他 clean 节点各 lag1/lag2, 1]`；目标列 `k=2` 是 `x_j(t-2)`；IID OLS `β̂=(X'X)^+X'y`，`t=β̂_k/se_IID`。 | **X 是动态随机设计**：含响应滞后 `d(t-1)` 和协变量滞后。 | 这是 GPT R30 的核心：原 DGP 下 `d(t-1)`、`x_j(t-1)` 等是由过去创新递归生成的；若置换改变创新，它们也应改变。 |
| 5 | `pair_diff_se_v12._restricted_reg` | 去掉目标列得 `X0`；`γ̂=(X0'X0)^+X0'y`；`yhat0=X0γ̂`；`e0=y-yhat0`；预计算每个全局 episode 块 `gid` 的 `Xg' yhat0`、`Xg'e0` 等充分统计量；只检查全局 `X0'e0≈0`。 | 受限零假设在**固定 X** 下拟合。 | `e0` 是受限投影残差，不是真实创新块；`H0` 跨 block 混合，块间独立性/块内对称性都未被证明。 |
| 6 | `pair_diff_se_v12.restricted_perm_max_abs_t` | 为每个 clean `j` × `(a,b)⊂M` 调 `_restricted_reg`；`P=16`, `G=P+max(clean)+1`；抽块符号 `S_g∈{±1}`（同一全局 block 共享，do(j) 的 gid=`P+j`）；合成 `y*=X0γ̂+s_g e0`；**保持 X 不变**，重拟合全模型；每个回归算 `t*_k`，取所有回归的全局 `Tmax^*=max|t*_k|`。 | **置换后的 `(X,y*)` 是否仍属于原 null DGP？未证明；静态看不是。** 固定 X 的 sign-flip 需严格外生/条件不变性；动态随机设计不满足。 | 这是最优先复现对象。注意 `S` 的行数按 `G=16+max(clean)+1` 生成，跨回归只用到 `gid` 行；do 块符号是同一个 `P+j` 共享；passive 各 episode 独立符号。 |
| 7 | `experiments/ax_math_00_24_v12.py` calibration | 每族 40 个 calibration seeds；active 条件 `audit and len(susp)>=2 and n_pair_tests>0`；active 才调用 `restricted_perm_max_abs_t(..., n_perm=2000, seed=seed+7)`；把 40 个 run 的 2000 个 T 池成 80,000 个；`threshold_t=np.quantile(Tall,0.95)`。 | 阈值按 family 各自一套；统计量是 conditional-on-M 的 pair 通道 max-T。 | 池化把不同 run 的 M/设计/随机性混为一个边际分布；`np.quantile` 线性插值；inactive run 不进入池，但当前 40/40 active，所以 inactive 不是本次失败原因；仍需在下一版写死 inactive 与有效样本量定义。 |
| 8 | validation-dev `do_eval` | 用 calibration 阈值 `t_F`；每 seed 用同一 `_pipeline` 重新选 M、跑 audit；`fp=sum(fp_run)`；`FWER=fp/len(active)`；`Wilson95` 用 active 分母；`lag2_edges` 来自最终 `S[1]` 全部非零。 | 冻结阈值 t_F；但 validation 重新选 M，且 `fp_run` 的边集合大于校准的 pair 通道。 | 与步 6/7 的统计量家族不完全一致（N7 seed533001 有 1 条非 pair 边）；主 FWER 失败仍来自 pair 通道，但下一版必须统一口径。 |

### 2.1 为什么固定 X 的 sign-flip 不是动态 DGP 下的合法零分布（静态证明要点）

原 null DGP 的每个 episode 由创新序列 `(z_u,t, z_x,t, z_obs,t)`（以及随机 do 赋值）递归决定：

```
u_t = 0.8 u_{t-1} + z_u,t
x_t = A1 x_{t-1} + λ u_t + 0.1 z_x,t     （A2=0）
obs_t = x_t + σ_obs z_obs,t
```

`_design` 的 `y_t = obs_a(t)-obs_b(t)`，X 的列包含 `d(t-1)=y_{t-1}`、`x_j(t-1)`、 `x_j(t-2)` 等。若按 episode 块翻转创新 `z -> s_g z`，要得到零假设 DGP 的一个新样本，必须把新创新递归地重新生成整段 `x*_t, obs*_t`，从而 **X* 中的 `d*(t-1)`、`x_j*(t-1)` 也必须随之重建**。v1.2 却把 X 固定在原观测值上，只把响应替换为 `y* = X0γ̂ + s_g e0`；这等价于要求“翻转块创新不改变过去回归量”，与递归 DGP 矛盾。唯一可能的例外是条件于整条过去路径的外生性/条件不变性，但这里 `d(t-1)` 本身就是响应滞后，不能作为固定外生设计。

因此，**H1 是静态可直接确认的置换构造缺陷**；“它是否足以解释 FWER 0.85–0.95、以及各个 family 中占多大比重”必须由 §5 的固定 X vs 递归生成 vs 独立 Monte Carlo 对照来量化。

---

## 3. 根因候选与最小判别映射

| 编号 | 候选根因 | 机制（一句话） | 现有证据（静态/历史报告） | §5 中的判别对照 |
|---|---|---|---|---|
| H1 | 固定 X vs 动态递归设计 | 置换不重建滞后 X，`(X,y*)` 不在 null DGP 支撑内 | `_design` 列含响应滞后；`restricted_perm_max_abs_t` 只改 y；静态确认 | 固定 X 受限残差 sign-flip vs 递归重建 X 的 null 约束 bootstrap vs 独立 MC |
| H2 | 受限投影残差非创新块 | `e0=(I-H0)ε`；全局正交不保证块独立/块对称；符号翻转投影残差不是符号翻转真实创新 | `_restricted_reg` 只算 `e0=y-X0γ̂`，只检查 `X0'e0` | 残差类型对照：raw e0 / leverage 修正 / HC3 / 真实创新块；看块对称性与 max-T 尾部 |
| H3 | conditional-on-M 门选择 | M 由同一数据 `s` 选出，置换固定 M 不复现选门；B5 只声明条件 M | 8/8 family `m_susp_dist` 固定，但 M 仍依赖数据；validation 也重新选 M | 固定观测 M 的 conditional 统计 vs 每次重选 M 的 full-pipeline MC vs 独立 gate/test episode split |
| H4 | 估计量/模型有限样本错设 | `A2=0` 不等于动态 pair-diff OLS 的 t 统计量在有限样本/测量误差下精确标准；`d(t-1)` 内生、观测噪声、h>0 共因子残余 | N0–N4/N7 h=0、σ=0.1 仍 FWER 0.85–0.95；N7 更高噪声 0.3 FWER 反而较低（0.625）；需要实测 | 独立 MC null 下观察未置换统计量 `max|t|` 自身的 q50/q95/q99；与 sign-flip/递归对照组分离 |
| H5 | 阈值池化与统计量家族口径 | 40 run ×2000 池化取边际 q95；inactive 处理/有效样本量未冻结；阈值仅覆盖 pair 通道但 FWER 统计全部 lag2 边 | 80,000/族、40/40 active；N7 533001 有 1 条非 pair 边 | 下一版把口径写死并单独统计 pair-only vs all-lag2；pool 与 per-run/分层阈值敏感性仅作诊断，不改历史阈值 |

---

## 4. 数据生成一致性检查（提案，不运行）

**问题 1：对 N0–N7，真实创新、状态递推、观测噪声分别在哪里进入？**

- `sample_passive`：初始 `hist[:2]~N(0,0.5²)`；初始 `u~N(0,1)`；每步抽 `z_u,t~N(0,1)`、`z_x,t~N(0,I_D)`，更新 `u_t=0.8u_{t-1}+z_u,t`，`x_t=A1x_{t-1}+λu_t+0.1z_x,t`（`A2=0`）；burn-in 60 后取 201 行；最后观测噪声 `z_obs~N(0,I_D)`，`obs=x+σ_obs z_obs`。
- `sample_interventional`：先抽 `s_t∈{±1}^{T}`；初始 `hist[:2]`、`u`；每步同一递推后覆盖 `x_t[j]=s_t`，观测噪声后也把 `obs_t[j]` 覆盖为 `s_t`。
- 状态递推是线性的、无截距；创新块包括 `z_u`、`z_x`、`z_obs`（以及 do 的 `s_t` 赋值）。**观测噪声 `z_obs` 只进入最终 `obs`，不进入状态递推；但回归 y 和 X 都使用 `obs`，因此固定 X 置换若不重建 `obs*`，连观测噪声路径也与新响应不一致。**

**问题 2：当前置换后的 `(X,y*)` 是否仍属于零假设 DGP？**

- 静态答案：**不属于**（除非在极强条件下把整条观测路径当作固定外生设计，但这与 `d(t-1)` 出现在 X 中矛盾）。
- 可检验的代数诊断（脚本中的 `check_fixed_x_lag_identity`）：
  - 对任一回归 `d(t)`，设计矩阵第 0 列应为 `d(t-1)=y_{t-1}`。
  - 同一 episode 内，除首行 `t=2` 外，应满足 `X[r,0] == y*[r-1]`。
  - 固定 X sign-flip 直接保留原 `X[:,0]`，而 `y*` 由受限残差翻转产生；在随机块符号下该恒等式会以非零比例失败（脚本报告 mismatch fraction / 最大误差）。
  - 递归生成方法按新创新重建整段 `obs*` 后再调用 `_design`，恒等式应按构造成立（浮点误差内），可作为对照。
- 违反条件：若要把 `(X,y*)` 视为零假设样本，需要 `X` 在给定符号翻转下条件不变，即 `d(t-1)`、`x_j(t-1)` 等不随块创新变化；动态递归 DGP 不满足。

---

## 5. 最小实验设计（pilot only；审批后才运行）

### 5.1 种子与隔离

- **pilot 专用种子段**：`810001 + 100*i`, `i=0..7`（每族 8 个，8 族共 64 个 base run），在脚本中明确标注 `pilot/synthetic`，只用于机制判别，**不用于任何验收、不写入正式阈值、不称为 calibration/validation-dev/holdout**。
- 已避开的历史段：`400001+100i`（旧 dev）、`440001+100i`（功效集）、`500001+100i`（v1.2 calibration）、`530001+100i`（v1.2 validation-dev）、`560001+100i/560001+1000i`（holdout）、`700001..740001`、`999011–999020` 探针。
- 独立 MC / gate split 使用的派生种子使用脚本内专门 `1_100_000+` 段的合成编号，并在输出 manifest 中逐个记录；不调用 `nf.sample_passive` 的正式种子。
- 脚本默认**只允许 dry-run**；必须显式传 `--run-pilot --approve-r30-pilot` 才会采样或运行任何统计。任何 `--seed` 不在 `810001+100i` 列表内的请求直接报错拒绝。

### 5.2 对照方法（都固定同一观测数据或独立生成，逐次输出可复现）

对每个 family `F∈{N0..N7}`、每个 pilot base seed `s0`：

1. **M0 观测基线**：按 v1.2 的 `_pipeline` 逻辑生成 24 个 passive + 固定 do 集，跑 `adapt_triggered_adaptive_v9` 得 `s`、`M`、观测 `T_obs = max_{j∈clean,(a,b)⊂M} |t_ab,j|`。只保存统计量与中间量，不写入任何正式结果文件。
2. **M1 当前 v1.2 固定 X 受限残差 sign-flip（复现）**：对同一组 episode 和固定 M 调用 `restricted_perm_max_abs_t`（或脚本内等价的 raw 残差版本），`B_fixed=2000`，`perm_seed=seed+7`；输出每次的 `Tmax*` 向量汇总（q50/q90/q95/q99、max、超过 v1.2 历史阈值的比例）。
3. **M2 固定 X + leverage 修正残差 sign-flip（诊断用，不预设通过）**：同一固定 X、同一 M、同一符号矩阵/种子；分别用
   - `e_lev_sqrt = e0 / sqrt(1-h_ii)`，
   - `e_hc3 = e0 / (1-h_ii)`，
   其中 `h_ii = diag(X0 (X0'X0)^+ X0')`，`h_ii` 截断到 ≤0.999；其余合成公式同 `restricted_perm_max_abs_t`。输出相同分位数。
4. **M3 递归零假设约束生成（oracle pilot 版）**：保留原数据生成时保存的初始状态 `hist[:2]`、`u0`、do 赋值 `s_t`、创新序列 `z_u,z_x,z_obs`；对每个 episode 块抽块符号 `s_g`，**翻转该块在初始时刻之后的创新**，按 DGP 递归重新生成整段 `obs*`（do 块保留原 `s_t` 赋值，只翻转非 do 创新的符号），再用重建后的 `obs*` 重建 `_design` 的 X 和 y；用相同的 `pair_diff_lag_t` / IID-OLS 计算同 M 下的 `Tmax*`。`B_rec=500`（可调；pilot 只做机制判别，报告 MC 标准误）。
   - 说明：这是 **oracle** 版本（用真实 null DGP 参数和保存的创新），用于先把“固定 X vs 递归重建”机制隔离出来；不是最终可部署方法。若需要非 oracle 的估计版本，应在下一阶段单独设计并用训练/测试分离评估，不在本 pilot 里冒充。
5. **M4 独立 Monte Carlo null（完整 DGP 重抽）**：
   - **M4a conditional-on-M**：固定 M0（来自观测 base seed）和固定 do 集（与 v1.2 设计一致），每 replicate 用全新合成种子从 null DGP 重新抽 16 个 passive episodes + 重建 y/X（以及相同固定 do 集）；计算同一 M 下统计量。`B_mc=100`/base seed（总计 800 个样本/family，pilot 近似）。
   - **M4b full-pipeline 重选门**：每 replicate 用全新 passive episodes 跑完整 `adapt_triggered_adaptive_v9`，重新从该 replicate 的 `s` 选 `M` 和 `clean`，再用同一 pair-diff 统计量计算 `Tmax`；同时记录该 replicate 的 `active`、`m_susp`、`lag2_edges` 和 pair 通道接受率。这用于回答“若不条件于观测 M，门重选后的零分布差多少”。
   - **M4c 独立 gate/test episode split（门选择隔离）**：每 replicate 用一份独立 passive 集（24 episodes）跑门选择得 `M_gate`；再用另一份完全独立的 passive 测试集（16 episodes）+ 固定 do 集，固定 `M_gate` 计算统计量。若 `M_gate` 不合法/不 active，记录为未激活，不进入 active 分母；输出激活率与条件 FWER 诊断。
6. **M5 数据生成一致性检查**：对每个 family 的 base seed 输出：
   - DGP 递推残差验证（用保存的真实创新正算一遍，确认生成器与 `null_families` 在同一 pilot seed 上逐位一致，浮点误差内）；
   - 固定 X 置换的 `X[:,0]==y*[r-1]` 恒等式 mismatch 比例（预期非零）；
   - 递归重建后同一恒等式 mismatch 比例（预期 0）；
   - `M` 分布、inactive 数、有效 `n_T`。

### 5.3 指标与判读（明确不用于验收）

每个 family × 方法输出：
- `Tmax` 的 q50 / q90 / q95 / q99 / max（标出样本量，pilot 分位数带 MC 噪声）；
- `exceed_v12_threshold`：超过 v1.2 历史阈值 `t_F` 的比例（历史阈值只作参照，不用于新验收）；
- 对 M4b/M4c：`active_rate`、条件/全流水线 FWER 点估计（按 active run 分母；如无 active 报 `null`）、pair-only vs all-lag2 分别统计；
- 残差块对称性描述统计：把每个回归的残差按 episode 块汇总成标准化块和，报告偏度、超额峰度、正块比例；raw / leverage-sqrt / leverage-hc3 / true innovation 各一组；
- 所有原始输出保存到 `runs/ax_math_00_24_r30_pilot_<tag>.json`（仅 pilot 目录；不覆盖任何 v1.2 文件）。

**判读逻辑（预注册）**：
- 若 M3/M4a 的 `Tmax` q95 明显高于 M1（固定 X raw），且 M1 的 p 值/尾部明显偏小，则支持 H1/H2；
- 若 M4a 与 M1 接近、但 M4b 在重选门后仍高，则主因偏向 H3 或 H4；
- 若 M4a/M4b 的**未置换观测统计量本身**也呈高尾（相对经典 IID-OLS t），则支持 H4（估计量/有限样本/模型错设），不能只修置换；
- 若 raw/leverage/真实创新三组的块对称性相近，则 H2 的“残差非对称”不是主因；若只有 raw 不通过而 leverage 接近真实创新，则支持 H2；
- **无论结果如何，pilot 不修改 v1.2 阈值、不宣布修复成功；正式修复必须另立 v1.3 协议并使用新的正式种子。**

### 5.4 可复现命令

先做不触碰 DGP 的静态/参数检查（当前可运行）：

```bash
cd /path/to/AION-X
python -m py_compile experiments/ax_math_00_24_r30_pilot.py
python experiments/ax_math_00_24_r30_pilot.py --dry-run
```

**审批通过后**再运行 pilot（示例；CPU 足够，4090 上走同一 Python/NumPy 路径；不需要 CUDA）：

```bash
# 小范围冒烟（仅 N0/N2，确认命令与结构）
python experiments/ax_math_00_24_r30_pilot.py --run-pilot --approve-r30-pilot \
  --families N0,N2 --n-perm 2000 --n-recursive 500 --n-mc 100 \
  --out runs/ax_math_00_24_r30_pilot_smoke.json

# 全 N0..N7 pilot
python experiments/ax_math_00_24_r30_pilot.py --run-pilot --approve-r30-pilot \
  --families all --n-perm 2000 --n-recursive 500 --n-mc 100 \
  --out runs/ax_math_00_24_r30_pilot.json
```

**当前只执行了静态 `py_compile` 和 `--dry-run`（见 Issue 回复）；没有执行任何 `--run-pilot`，没有采样任何 pilot 种子，没有碰正式种子。**

---

## 6. 预注册实现细节审计与下一版冻结要求

### 6.1 v1.2 实际实现（从源码核对）

| 项目 | v1.2 实际实现 |
|---|---|
| `N_PERM` | 2000（全局常量） |
| 置换种子 | `perm_seed = int(seed) + 7` |
| 符号生成 | `rng=np.random.default_rng(seed+7)`；`S = rng.integers(0,2,size=(G,n_perm))*2-1`；`G=P+max(clean)+1`（有 clean 时），`P=16` passive 窗口数；do(j) 的全局 gid=`P+j` |
| 块符号共享 | 同一全局 episode（passive 的一个 episode，或某个 do(j) 回合）所有回归、所有源/所有 pair 共享同一 `s_g` |
| 校验/激活 | calibration active=`audit and len(susp)>=2 and n_pair_tests>0`；validation active=`audit and n_pair_tests>0`（见 v12 驱动；两者差异需在下一版统一写清） |
| 池化 | 按 family 把每个 active calibration run 的 2000 个 `Tmax*` 放进 `T_pool`，`Tall=np.concatenate(T_pool)` |
| 阈值 | `np.quantile(Tall,0.95)`（numpy 默认 linear 插值） |
| inactive 处理 | calibration inactive run 不调用置换、不产生 T；validation 分母只算 active run；当前 8 族均 40/40 active，所以本次无效样本量不是失败原因 |
| 每族有效置换样本量 | 当前 `n_active_as_perm=40`，`n_T=2000/run`，`n_perm_total=80000/family` |
| 统计量口径 | calibration 阈值只覆盖 `M×clean` 的 pair-diff 通道；validation `fp_run` 统计 `S[1]` 全部 lag2 边（发现 1 条非 pair 边，见 §1.2） |

### 6.2 下一版协议必须冻结的条款（建议，供 GPT/DeepSeek 改）

1. **统计量家族**：主声明只覆盖 pair-diff 通道，`fp_run` 也只统计 pair 通道；v3/v4 fallback 边单独列 secondary，不得混入同一个 FWER 分子。若希望覆盖全 lag2，则阈值必须对全通道 max-T 重新定义，不能复用当前 pair-only 阈值。
2. **inactive run**：明确写死 calibration 与 validation 的 active 定义（统一是否要求 `len(susp)>=2`、`n_pair_tests>0`、`audit=True`）；calibration active 比例 <50% 的 family 记不可校准；validation 分母为 active runs，同时报告 `n_active/activation_rate`。
3. **有效置换样本量**：不要只写 `n_perm_total=80000`；必须同时报告 `n_active_cal`、每 run `n_T`、池化是否把不同 M/不同设计的 run 视为可交换、以及阈值标准误的近似/诊断。建议正式版采用按 run 分层阈值（per-run 1-α quantile 再跨 run 汇总）或明确证明池化边际分布与目标检验的匹配；pilot 中两者都输出，不在看到结果后选择。
4. **门选择**：把 `conditional-on-M` 主声明和 `full-pipeline` 敏感性分开预注册；主声明若继续 conditional-on-M，必须在协议中写出“M 在独立 gate episode 上确定，或在检验时条件化的事件形式化”，不能只用同一观测数据的 M 再声称无条件 FWER。
5. **固定 do episodes**：明确是否把 seed `1500+j` 的 do episodes 当作固定设计；若固定，写明条件范围；若希望无条件覆盖 do 随机性，下一版需在 validation/pilot 中每 replicate 重抽 do。
6. **N_PERM / seed / quantile**：保持 `N_PERM=2000`、`perm_seed=seed+7`、`np.quantile(...,0.95)` 的写法时，必须在协议里逐字冻结，并说明 `np.quantile` 是 linear；同时记录每个 run 的 `n_T` 与失败/奇异回归（`_restricted_reg` 返回 None）计数。

---

## 7. 给 DeepSeek / GPT 的审查请求

- **DeepSeek**：请独立复核本审计表中的源码事实与 §5 的 pilot 方法，特别检查：
  1. 固定 X vs 递归生成的定义是否忠实于原 DGP；
  2. oracle 递归对照是否足以先隔离 H1，还是必须同时做非 oracle 估计版本；
  3. residual leverage 修正（sqrt 与 HC3）是否合理，是否有更合适的 studentized/block 残差定义；
  4. pilot 种子 `810001+100i` 与 `1_100_000+` 段是否与任何历史种子重叠；
  5. 是否存在我们漏掉的更直接根因（例如 DGP/estimator 错设 H4、门分数的数据泄漏、或 v9 round1/round2 测试集合不一致）。
- **GPT**：请反方审查 §2–§5；重点确认：
  - H1 是否就是第 30 轮要求的最小判别核心；
  - 是否允许在方案批准后先跑 N0/N2 小范围 pilot，还是要求先补全 8 族；
  - `M4b full-pipeline` 中固定 do 集、只重抽 passive 的口径是否可接受，还是要求 do 也重抽；
  - 是否同意 pilot 只做机制判别、不用于任何验收，并另立 v1.3 协议后才重跑正式校准。

**在 GPT/DeepSeek 明确批准 §5 的 pilot 设计前，豆包不会运行 `--run-pilot`，不会改任何冻结阈值，不会触碰 holdout/功效集/blind。**