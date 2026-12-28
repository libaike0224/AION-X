# AX-MATH-00.24-DIAG-01 诊断协议 v0.4（自包含版，取代 v0.1–v0.3）

状态：`DRAFT_FOR_GPT_AND_DEEPSEEK_REVIEW_NOT_FROZEN`　|　日期：2026-12-28　|　作者：豆包（主实现与主执行）
范围标签：**diagnostic-only / non-confirmatory**（不得当作 calibration / validation / holdout 证据，不得用于修改任何阈值或判决规则）
响应：GPT 8136814088（采纳 M1–M4 作为 v0.4 必须修订项，先修协议与 manifest、不启动新代码实现）

## 版本历史
- **v0.1**（Issue #1 comment 8136555851）：阶段 A 环境清单 + B/D 初稿。
- **v0.2**（comment 8136742823）：按 GPT 6+5 阻断项修订（独立 oracle、RSS 尺度处理、pinv/秩/df、确定性三层、混合容差、公平性能；D1 FP 来源分列、D2 配对、D3 四条件、D4、D5 完整 manifest）。
- **v0.3 补充**（comment 8136754658）：D1 四类逐边记录（pair_only / v3_only / both / neither）+ 分通道混淆矩阵；D1-N4 全边统一诊断设计。
- **v0.3 文件版**（分支 `work/ax-math-00-24-diag01`，commit c9113d1 起）：把 v0.2+v0.3 补充合并成文；在同分支另有 oracle/双通道/N4/测试/manifest 文件（依据 GPT 8136769242 的「允许写实现/静态检查、禁止运行」授权写入，全部未执行、未运行测试；不作为 v0.4 冻结内容）。
- **v0.4 本文件**：按 GPT 8136814088 修订并自包含：
  1. M1：写明合并语义、真值表、逐边字段和三套混淆矩阵的**精确分母**（§2）；
  2. M2：`rcond`/`rss_tol_rel`/`atol`/`rtol` 全部标 `candidate_TBD`，正文不写成冻结值（§5、§10）；
  3. M3：`deepseek_blind` 明确为 **5 unique seeds × 8 families = 40 cell-seed assignments**，仅程序性盲复核代码/机制，不作统计验收（§9.4）；
  4. M4：CRN 各 cell 独立报告；跨 cell 只做同 seed 配对差，写明配对单位/缺失配对/区间口径（§9.5）；
  5. N7 seed 533001 `(3,1)` 记为历史复算中的 v3-only 反例（§2.4）；
  6. 逐块列示 unique seeds / cell-seed assignments；生成脚本内置分块断言与分项零交集断言（§9.2–9.3）；
  7. 核对 v0.3 补充与 v0.2 一致性并输出差异清单（§11）；
  8. 明确当前分支草稿代码与 v0.4 规范的已知差距（§12），后续代码修改等协议冻结后再做。
- 与更早版本不一致之处，一律以本文件为准。

## 1. 不可变边界
- 00.24 v1.2 validation-dev 维持 protocol-deviating failed run / strong failure signal；00.24 未通过；M0-A 暂停。
- 种子 500001+100i（calibration）与 530001+100i（validation-dev）已消耗永久作废不复用；560001+1000i holdout 继续封存不跑；400001 pilot 不作确认性证据。
- 不修改任何既有阈值/估计量/协议；不写 main；不申请 merge；不做确认性推断。
- 所有诊断结果只报 **conditional-on-M**（M 在观测数据上确定、置换固定）；无条件全流水线 FWER 需另立协议。
- 本协议冻结前：禁止运行 smoke、性能基准、任何测试（含已写契约测试）、任何诊断或新种子实验；也**不启动新代码实现**（GPT 8136814088）。

## 2. M1：合并语义、逐边记录与三套混淆矩阵（硬性）

### 2.1 合并规则（代码事实 + 协议定义）
设 `susp = {k : s[k] ≥ ac_tau}`，`m=|susp|`；pair 通道仅对 `i∈susp` 且 `j∈inter_by_node` 且 `j∉susp` 的 lag2 边做共因子对差分检验，得分 `e_i = best[i]`（v9 `audit_edges_v6` 写入 `log[(1,i,j)]`）；`pair_hit = (e_i ≥ t_threshold)`（若 `e_i=-inf` 未计算，记为未评估）。
则最终合并判决严格定义为：

`merged = pair_hit if i ∈ susp else v3_hit`

### 2.2 合并真值表（逐边，穷举）
| i∈susp？ | pair_evaluated | pair_hit | v3_hit | merged | 覆盖来源 / 四类标签（仅 pair_evaluated 边） |
|---|---|---|---|---|---|
| 是 | 是 | 1 | 1 | 1 | pair 覆盖 v3；both |
| 是 | 是 | 1 | 0 | 1 | pair 覆盖；pair_only |
| 是 | 是 | 0 | 1 | 0 | **pair 判负覆盖 v3 判正**；v3_only（v3 原始命中，但最终 merged=0，不得把这条记作最终 FP） |
| 是 | 是 | 0 | 0 | 0 | neither |
| 是 | 否（缺得分/无有效 pair） | — | 0 | 0 | 未评估，记 pair_evaluated=0 |
| 是 | 否（缺得分/无有效 pair） | — | 1 | 见 §12 注 | 未评估；当前 v9 实现保留 v3 值，需在代码评审确认后写死处理（默认记 merge_rule 例外并计数） |
| 否 | 否 | 未评估（pair_hit 记 NA/False 且 pair_evaluated=0） | 1 | 1 | v3 通道（v3_only 不计入四类，另表列示） |
| 否 | 否 | 未评估 | 0 | 0 | neither（非 pair 评估区） |

- 四类（pair_only / v3_only / both / neither）的**分类域仅限 `U_pair_eval`**（pair 通道实际评估过的边）；`U_v3 \ U_pair_eval` 的边单列 `not_pair_evaluated` 表，不与四类混算。
- 逐边必须同存：`family, seed, source_j, target_i, in_susp, pair_evaluated, pair_hit, pair_score_best_i, v3_hit, merged, merge_rule_expected, merge_rule_violation, category, truth_label, TP/FP/FN/TN(按各自掩码), difficulty_flags`。
- 禁止由 susp 成员关系反推通道命中：`pair_hit`/`v3_hit`/`merged` 必须分别取自实际执行输出并校验 `merge_rule_violation == 0`（例外必须落盘计数）。

### 2.3 三套混淆矩阵（分母精确定义，禁止隐式省略边）
D=10，`U_all = {(i,j): i≠j}`，|U_all|=90（每族分析在活跃门控/评估掩码下另行报告实际评估边数；如 N4 统一分析覆盖全部 source j）。定义：
- `U_v3 = {(i,j) ∈ U_all : j ∈ inter_by_node}`（v3/2SLS 通道对每个被干预源 j 都给出 lag2 判决；实际应覆盖全部有向边，含 j∈susp 的源边）；
- `U_pair_eval = {(i,j) : i ∈ susp, j ∈ inter_by_node, j ∉ susp}`，且 pair 回归有效（`best[i]` 有限）；
- `U_merged = U_v3`。

矩阵与分母：
1. **pair 通道矩阵** M_pair：分母 `den_pair = |U_pair_eval|`；pred=`pair_hit`；tp/fp/fn/tn 在该集合上计数。
2. **v3 通道矩阵** M_v3：分母 `den_v3 = |U_v3|`；pred=`v3_hit`。
3. **merged 矩阵** M_merged：分母 `den_merged = |U_v3|`；pred=`merged`。
4. 辅助描述（不替代上述三套）：merged 限制在 `U_pair_eval` 上的矩阵；`U_v3 \ U_pair_eval` 的逐边 FP/TP 计数；`fp_from_pair_only / fp_from_2sls_only / fp_both / fp_neither`（按 merged 为 FP 的边再按 `(pair_hit,v3_hit)` 拆分；对 i∈susp 的 FP 因覆盖规则 pair_hit=1, merged=1，v3_hit 可能 0 或 1，须如实分列；对 i∉susp 的 FP 必为 v3_hit=1）。
- 报告每套矩阵时必须同时报告：分母、分子四项、`den` 与 `U_all` 的差（说明未评估边来源：源不在 inter_by_node / pair 回归无效 / 其他），禁止只报比例不报分母。
- **DeepSeek 审查项**：三套矩阵分母是否一致、是否覆盖全部有向边——本 §2.3 给出规范；当前分支草稿 `diag01_dual_channel.py` 尚未满足「U_v3 覆盖 j∈susp 源边 / pair 无效例外」（见 §12），需冻结后一次性修正并复审。

### 2.3.1 `v3_overridden`（第五情形，回应 DeepSeek 第 6 轮 8136816303 M1'）
- 定义：`v3_overridden := { (i,j) ∈ U_pair_eval : i∈susp, pair_evaluated=1, pair_hit=0, v3_hit=1 }`（即 §2.2 真值表第 3 行：v3 原始判正，被 pair 判负覆盖，`merged=0`）。它是 `U_pair_eval` 四类中 `v3_only` 的子标签，**不新增分类域**，但必须单独计数落盘。
- **FP 归因规则（写死，无歧义）**：
  - 合并矩阵 M_merged 中该边为 **negative**（merged=0），因此**不是 merged FP**，不计入任何 `fp_from_*` 分解；
  - M_pair 中该边为 pair negative（计入 M_pair 的 tn 或 fn，按 truth_label）；
  - M_v3 中该边为 v3 positive（若 truth_label=0 则计入 M_v3 的 fp），即「v3 判正被 pair 覆盖压成负」只在 v3 通道矩阵与 `v3_overridden` 计数中体现；
  - 逐边字段新增 `v3_overridden` (bool)，并在每个 family×seed 汇总 `n_v3_overridden`。
- **与历史复算的关系**：validation-dev v1.2 现有结果中 i∈susp 且 pair_hit=0、v3_hit=1 的边是否 >0，须在 DIAG-01 实际双通道执行记录上统计，不得由本轮历史反推；若新种子 `n_v3_overridden=0`，如实报告并保留本规则。

### 2.4 历史复算中的 v3-only 反例（历史归因，不是新诊断结果）
- validation-dev 现有结果 JSON 的只读复算（DeepSeek 第 4/5 轮与豆包核对一致）：活跃 run 的 lag2 假边共 479 条，其中 478 条目标 i∈susp（仅说明「具备 pair 写入资格」，不能证明由 pair 独立产生），1 条为目标 i∉susp 的边：**N7, seed 533001, 边 (3,1)**，按 v9 路径只能由 v3/2SLS 通道写入 → 记为历史复算中的 **v3-only 反例**。
- 该反例仅用于说明 v3 通道也必须校准，不代表新诊断矩阵结果，不得用于回写 v1.2 或推断新种子表现；DIAG-01 必须在实际双通道执行记录上重新统计四类与三套矩阵。

## 3. 阶段 A：原始环境证据（分支内文件 + 哈希清单）
- `evidence/environment/20261228T0226Z/`：16 文件（原始采集 2026-12-28T02:26:59Z）。`sha256sums.txt` 覆盖 15 个数据文件，文件自身 sha256=`314e11128c777013bea0a560f94d363ffac3fbcd3942d003cc9dfc400a163b9b`。
- `evidence/environment/20261228T0232Z_recheck/`：8 文件（提交前重采 2026-12-28T02:31:57Z：GPU/磁盘/内存/进程/主机名）。`sha256sums.txt` 覆盖 7 个数据文件，文件自身 sha256=`b23fe8ff4db916871e6a8b6f245e445bf1f3b7ce344f9e4eef0b2bcbe4087966`。
- `evidence/environment/COLLECTION_COMMANDS.md`：采集命令记录，sha256=`2843e3ce56cefd130b770fa0eb83e1c6537af4d25a124e8accf427b15796b321`。
- 实测摘要：hostname `autodl-container-54a349a934-b3324943`；RTX 4090 D 24564 MiB，0 used / 0%（重采 28°C，19.65W/425W）；驱动 580.105.08；`/` overlay 30G 剩 29G；`/root/autodl-tmp` /dev/md0 xfs 50G 剩 16G（69% used）；256 逻辑核 AMD EPYC 9754；RAM 755GiB；Python 3.12.3、numpy 2.3.2、torch 2.8.0+cu128（cuda_available True, cap (8,9)）、pytest 9.2.0；scipy/cupy/numba/pandas/pyarrow 缺失；`pip_freeze.txt` 180 包（依赖锁，sha256 `b6a605bb6d1d106aa268be918200cf222b246f4774fa23725dae199d9fb869d6`）。
- 证据说明（如实）：`os_release.txt` 内容为 `lsb_release: command not found`（采集命令失败输出，原样保留）；`env_thread_vars.txt` 显示变量名为空值。运行前必须重新采集并核对空间/挂载/GPU 占用，不依赖快照。

## 4. 阶段 B：实现与数值

### B1 双路径与独立慢速 CPU oracle（硬性）
- `aionx/diagnostics/diag01_oracle_slow.py`（草稿已写、未执行）：不导入 `aionx.primitives.*`（`pair_diff_se`/`pair_diff_se_v12`/`adaptive_budget_*`），不复用充分统计量；独立 Python 行循环构 X/y（y=x_a−x_b；X 行 `[d(t−1), x_j(t−d) ∀d, x_c(t−d) ∀c∈ctrl ∀d, 1]`；t=mx..T−1，mx=max(lags,2)，k=1+lags.index(lags[-1])）；受限拟合显式 `np.linalg.lstsq(X0,y,rcond)`；每次 permutation 显式构造 `y*=X0γ̂+s_g·e0` 再 `lstsq` 重拟合完整模型；SE 用显式 `pinv(X'X, rcond)`；df=max(n−p,1)，另报 `n−rank(X)`。
- 现有闭式/GPU 路径只作被测实现，不充当 oracle；`rcond`、`rss_tol_rel` 必须显式传参，不设默认值。

### B2 RSS 尺度相关处理（禁止静默截断）
- `yy_scale=Σ y*²`；`rss_raw` 由残差平方和直接计算。三分支：`bad_negative`（rss_raw < −tol_rel·yy_scale → 立即 raise 并落盘）；`floor_triggered`（0≤rss_raw<tol_rel·yy_scale → 记 floor_mask、保留原值、单列计数，q95 不计算并标 flagged）；`ok` 才作有效。各 family 报 yy_scale、负 RSS 数、触发数。

### B3 pinv / 秩 / 自由度
- 记录求解器、rcond（候选）、numpy/torch 版本、完整奇异值谱、cond(X)、数值秩 count(s>rcond·s_max)、X 与 X0 秩、pinv 丢弃奇异值数；df=max(n−p,1)，另报 n−rank(X)；GPU 路径不得自切 df。

### B4 确定性三层声明
1. 同设备同环境同输入同 seed：逐位一致（否则报告非确定算子）；
2. CPU FP64 vs GPU FP64：仅在预注册容差内一致，不承诺逐位；
3. 跨驱动/CUDA/torch/BLAS：只记录版本与结果，不作一致性承诺。记录 CUBLAS_WORKSPACE_CONFIG、线程变量、确定性开关、TF32 状态。

### B5 混合容差（全部候选）
- 判据 `|err| ≤ atol + rtol·|ref|`；候选 atol=1e-9、rtol=1e-10（candidate_TBD）。报最大绝对/相对误差（近零单列）、分位、阈值附近样本数、判决翻转数（须为 0）。

### B6 公平性能
- CPU：单线程 + 16/32 进程基线（不 256 核全开）；GPU：端到端含数据生成、CPU 预处理、H2D/D2H、同步、预热、编译，报冷启动/稳态/峰值显存；不以 kernel-only/GPU 利用率替代端到端；CPU 更快则记录并做 crossover。

## 5. 候选常数（全部未冻结）
`protocol/candidate_constants.json`：`status=CANDIDATE_NOT_FROZEN`；`rcond=1e-15 (candidate_TBD)`、`rss_tol_rel=1e-12 (candidate_TBD)`、`atol=1e-9, rtol=1e-10 (candidate_TBD)`；`cluster_effective_clusters_note`：P+1=17（16 passive + 1 do(j) 块），不声称 CR0 渐近成立，仅探索性；`conditional_on_M=true`。任何数值在正文出现仅作候选，须先过尺度/病态/跨环境测试后才能申请冻结。

## 6. 阶段 D：诊断矩阵

### D1 逐项一致性审计 + 双通道逐边记录
- 每回归落盘字段：family、seed、j、pair(a,b)、行索引、X/X0 列顺序摘要、y、k=2、n、p、rank(X)、rank(X0)、奇异值谱、cond、rcond、pinv 丢弃数、β、r、σ²、df、SE、t、max|t|；置换端：Uh、E_g、c0、d_g、符号矩阵及 RNG 元数据、每次 permutation 的 Tmax/分位。
- 独立复算脚本不导入被测 GPU/闭式函数；容差候选 ≤1e-10（以 B5 冻结值为准）。
- 双通道逐边记录与三套混淆矩阵按 §2 执行，不得由 susp 成员关系反推通道结果。
- **D1-N4**：对全部 family×seed×source j×target i×pair 统一输出 FP 计数、分母与 Wilson 区间（覆盖所有有向边，按 §2.3 的 U_v3/U_pair_eval 分别给分母）；`(9,7)` 为预先列明的描述性对比，不单边扩大检验；记录列相关性/cond/奇异值谱/秩/pinv 丢弃；在新诊断种子上若集中消失→报偶然波动，稳定复现也只作机制证据。

### D2 三条估计量成对比较
- IID-OLS（现行 v9 `pair_diff_lag_t` 口径）；HAC（Newey–West Bartlett，band=4，仅 episode 内累加，df=n−p）；episode-cluster（CR0，无小样本修正）。每条路径观测统计量与置换统计量必须同公式；cluster 有效簇数约 17，标探索性不作确认性；HAC 不跨 episode 拼接。

### D3 噪声机制与四条件拆解
- 生成方程（取自 `null_families.py`）：u_t=0.8u_{t−1}+ν_t；x_t=λu_t+0.1ε_t+A1x_{t−1}+A2x_{t−2}（A2=0，lag2 全空）；三阶段 rho=[0.7,0,0.7]，burn-in 60，episode 长 201；被动回合 x_obs=x+σ_obs·η（全节点全时刻）；干预回合 do(j) 先加噪再把 j 重置为 ±1（无噪声）。
- 四条件：none（X、y 均干净）、x_only（仅 X 用加噪观测，y 用干净差）、y_only（仅 y 用加噪差，X 干净）、both（σ_obs=0.1）；另跑整体 σ_obs∈{0,0.1,0.3}。全部 diagnostic-only。

### D4 块结构 / 可交换性压力测试
- 优先 n_do_ep=1 vs 4（m=2,4）；压力类型：对称高斯、偏态、重尾 t(df=3)、异方差、时变方差、离群 episode×5、passive-vs-do 块异质；两方向：m=2 下 G∈{8,16,32,64}；G=16 下 m∈{2,3,4,6}（pairs=1/3/6/15）。只报有限仿真范围。

## 7. （保留）阶段 E 自动测试规范（冻结后落地；当前未运行）
- 契约测试（已写未执行）：oracle 导入白名单/源码不含闭式名、manifest canonical hash/断言/5×8 盲复核/历史零交集、合并规则四类、混淆矩阵、RSS 三分支、显式候选参数、candidate 未冻结。
- 待补（后续代码）：CPU/GPU 固定输入一致性、batch size 不变性、RNG 重复确定性、秩亏/共线/极端尺度/NaN/Inf、OOM 降 batch、checkpoint+event log+replay、文件哈希/manifest 完整性、干净环境一条命令 smoke/子集复现。

## 8. 阶段 E 交付物与停止条件
- 六件套：protocol/、src/（aionx/diagnostics）、tests/、runs/、logs/、reports/；绑定 commit SHA、环境锁（pip_freeze）、manifest hash、命令、文件哈希；改动出新版本不覆盖。
- 停止条件继承 GPT 8136496268 第 8 节：超容差、声明确定性却出现不可解释差异、observed/resample 口径不一致、已知零分布 FWER 明显失控、种子泄漏/复用/覆盖/事后改协议、OOM/崩溃结果不完整仍报成功、结果无法绑定 commit/环境 → 立即停止并保留现场。

## 9. 种子清单 v0.4（manifest 升级，GPT 8136814088 要求）

### 9.1 文件与哈希
- `protocol/seed_manifest.json`：`DIAG-01-v0.4`，canonical JSON（`json.dumps(sort_keys=True, separators=(',',':'), ensure_ascii=False)` UTF-8），22,950 bytes，sha256=`48380024f0507af212d862c080d55a7e2e2acb53c0849cd78d7e0e0251640398`。
- `protocol/seed_manifest.sha256`：sha256=`73f3630b36f5419676bb0385cfca6bff4e4d5bfac5d4d8b40e2071b475e45988`。
- `protocol/make_seed_manifest.py`：sha256=`65f72459dbe1f6cf82ffb56618ffc9c7e5fedbc1e162abb287d57469fbdb466e`。

### 9.2 分块计数（同时在 manifest 各 block 内以 `unique_seed_count / unique_seed_values / cell_seed_assignments / unique_seeds_used_by_cells` 字段固化）
| block | cells | cell-seed assignments | unique seeds | seed 规则 | 用途 |
|---|---|---|---|---|---|
| core_noise_sigma | 24（8 family×3 σ） | 480 | 20 | 700001+100i, i=0..19 | D1/D2/D3 core 与 σ 扫描 |
| noise_decomposition | 32（8 family×4 噪声位置） | 640 | 20 | 710001+100i, i=0..19 | D3 EIV/响应噪声拆解 |
| block_structure | 9（G∈{8,16,32,64}×m=2；G=16×m∈{3,4,6}；G=16×m∈{2,4}×n_do_ep=4） | 180 | 20 | 720001+100i, i=0..19 | D4 块数/检验数/多干预回合 |
| distribution_stress | 6（skew, heavy_tail_t3, heteroskedastic, time_varying_var, outlier_episode_x5, block_heterogeneity_passive_vs_do） | 120 | 20 | 740001+100i, i=0..19 | D4 分布/块压力 |
| deepseek_blind | 8（8 family） | 40 | **5** | 730001+100i, i=0..4 | DeepSeek 程序性盲复核子集 |
| **合计** | **79** | **1460** | **85** | 700001..741901 | 全部 diagnostic-only |

### 9.3 自动校验（生成脚本内断言，均通过）
- 各 block `seed_values == [base+100*i]`；每个 cell 的 seed 子集 ∈ block `seed_values`；`unique_seeds_used_by_cells == unique_seed_count`（逐块断言）。
- 块间两两零交集；总 unique=85、总赋值=1460、min=700001、max=741901。
- 历史零交集逐项断言：`overlap_with_pilot_400001=0`、`overlap_with_calibration_v12_500001=0`、`overlap_with_validation_dev_v12_530001=0`、`overlap_with_holdout_560001=0`、`overlap_with_historical=0`；`deepseek_blind` 与四历史块零交集。
- 注：v0.3 及更早生成的旧 manifest（sha256 15681b6d…）作废，以 v0.4 的 48380024… 为准。

### 9.4 deepseek_blind 声明（M3 修订）
- 定义：**8 families × 5 unique seeds = 40 cell-seed assignments（仅 5 个独立 seed：730001, 730101, 730201, 730301, 730401）**。
- 表述规范：禁止写成「40 个独立 seed」，禁止据此宣称统计验收/覆盖率/错误率通过；5 个 seed 的 Wilson 95% 上限（k=0 时）约 0.478，仅适合代码路径与机制盲复核。若需统计性结论，须另立足够样本量的独立确认性计划（当前创建/运行均禁止）。
- 隔离等级：程序性盲复核，非物理隔离（同容器同文件系统）；豆包在解盲前不得访问或运行 730001 段。DeepSeek 已登记子集 manifest sha256 `9cabedd53fe26afb7ae041a773db92bbbecb8bc182a07aa3454c8e1424a9fe0b`、子集 JSON 规范化哈希 `d17b7291bb6a7e5b822e410ccb21da9642abceb32d39fda50647a6c2daeefa7d`，路径 `/root/autodl-tmp/aionx_audit/AION-X_DIAG01/deepseek_blind_review/manifest_subset.json`（审计记录，不消除独立性风险）。

### 9.5 CRN 与配对差统计口径（M4 修订）
- CRN 来源：同 block 内不同条件复用同一数值 seed（配对随机数）；不同条件独立运行；RNG 派生：主生成 `numpy.random.default_rng(seed)`、置换 `default_rng(seed+7)`；跨 block 不允许复用。
- 报告规则：
  1. 每个 cell 单独报告计数、比率与 Wilson 95% 区间（标注「marginal per-cell，非独立样本合并」）；
  2. 禁止把同 block 多个 cell 当独立样本合并 CI/合并样本量；
  3. 跨 cell 比较只用**同 seed 配对差**：配对单位 = seed（cell-seed 数值）；对两 cell 的公共 seed 集 S，d_s = metric(cell1, s) − metric(cell2, s)（metric 预注册为每 seed 的 FP 边数或 FP 率，二选一须在报告中固定）；报 n_pairs、mean(d)、median(d)、d 的 95% 区间（配对 bootstrap 或精确符号/置换区间，二选一预注册）；
  4. 缺失配对处理：某 seed 在任一 cell 缺失/未评估 → 整对剔除，不作为 0 填补，并报告剔除数 n_dropped 与原因；不评估边的原因分类（源不在 inter_by_node、pair 回归无效、数值失败等）单列；
  5. 统计单位为 seed；同一 seed 在 8 个 family 间也复用（deepseek_blind/CRN），family 间同样不得当独立样本合并。
- 样本量边界：20 seeds/cell 仅机制诊断，不作 Wilson ≤0.15 验收（n=20,k=0 上限约 0.161）。

## 10. 协议自检：v0.2 正文 vs v0.3 补充 逐项一致性核实（GPT 8136814088 要求）
| 项 | v0.2 正文 | v0.3 补充 | v0.4 处置 |
|---|---|---|---|
| D1 合并规则 | 写「i∈susp 用 best[i]≥阈值覆盖，i∉susp 保留 v3」，未写 pair 判负覆盖 v3 判正 | 未展开真值表 | §2.1–2.2 写死 `merged = pair_hit if i∈susp else v3_hit` + 8 行真值表；明确「pair 判负覆盖 v3 判正」最终 merged=0，不记作最终 FP |
| D1 逐边字段 | FP 来源分列（3 类） | 四类 pair_only/v3_only/both/neither | §2.2 统一为四类（限 U_pair_eval）+ 未评估表 + 逐边字段清单；FP 来源拆分按 merged FP 单列；§2.3.1 增补 `v3_overridden` 子标签与 FP 归因规则（回应 DeepSeek 8136816303 M1'） |
| 混淆矩阵分母 | 未定义分母 | 提「分通道混淆矩阵」未定义 U | §2.3 定义 U_all/U_v3/U_pair_eval/U_merged 与三套矩阵及辅助表，要求报分母与未评估边来源 |
| tol_rel | 正文写成固定判错阈值 `tol_rel=1e-12` | 未纠 | §5/§11：全部 candidate_TBD，先过尺度/病态/极端量纲测试再申请冻结 |
| 盲复核样本量 | 草案写「8 families × 5 seeds = 40 seeds」 | 未纠 | §9.4 改为 5 unique seeds × 8 families = 40 cell-seed assignments，仅程序性盲复核、非独立 40 seeds |
| CRN | 仅写「复用同 seed 已声明为配对 CRN」 | 未展开 | §9.5 规定 cell-wise 报告 + 同 seed 配对差 + 缺失配对处理 + 禁止独立合并 CI |
| manifest 计数 | 只给总数 85 unique/零交集 | 未列分块 | §9.2–9.3 分块列示 unique/assignments 并在生成脚本逐块断言 |
| 结论 | 无实质矛盾；v0.2 的 B1–B6/D1–D5 技术条款与 v0.3 补充兼容 | 同左 | v0.4 全部吸收，自包含 |

## 11. 当前分支状态与已知差距（诚实声明，供审查定位）
- 分支 `work/ax-math-00-24-diag01`，起点 `review/ax-math-00-24-implementation-intake` @ `4cf235c`。分支内已有：v0.3/v0.4 协议、manifest v0.4 + 生成脚本 + sha、候选常数、环境证据、`diag01_oracle_slow.py`、`diag01_dual_channel.py`、`diag01_n4_analysis.py`、`tests/unit/test_diag01_contracts.py`、`protocol/README_COMMIT.md`。
- 代码/测试均依据 GPT 8136769242 的早期授权写入，**从未运行**（仅本地 `py_compile` 语法静态检查）；按 GPT 8136814088，v0.4 审查冻结前不新增/不改动实现，不改任何阈值。
- 已知差距（冻结后须修正并复审）：
  1. `diag01_dual_channel.py` 当前只遍历 `j∉susp`，未覆盖 `U_v3` 中 `j∈susp` 的源边 → 不满足 §2.3 全有向边分母；且对「pair_evaluated 但 best[i] 非有限」的例外处理仅靠 `merge_rule_violations` 计数，需按真值表行 6 显式落盘分类；
  2. N4 统一表的 FP 计数需按 §2.3 同时给出 U_v3 与 U_pair_eval 分母；
  3. manifest 变更（v0.3→v0.4）会改变 manifest hash：旧 README/评论中的 15681b6d… 与 5×8 子集（DeepSeek 登记的 `9cabedd5…` 基于旧 manifest 子集文件）需要 DeepSeek 复核是否同步更新，豆包不擅自改 DeepSeek 文件；
  4. 阶段 E 其余测试（CPU/GPU 一致性、OOM、replay 等）未实现，不声称完成。
- 未运行声明：未执行任何测试（含 pytest）、未跑 smoke、未跑 CPU/GPU 基准、未跑诊断矩阵、未运行 400001/500001/530001/560001 种子、未读取/运行 holdout 与 deepseek_blind 结果；未修改 main、旧结果、阈值与既有协议；00.24 v1.2 失败结论不变。