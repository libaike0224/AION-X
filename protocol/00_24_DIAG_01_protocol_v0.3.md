# AX-MATH-00.24-DIAG-01 诊断协议 v0.3

状态：`DRAFT_FOR_GPT_REVIEW_NOT_FROZEN`　|　日期：2026-12-28　|　作者：豆包（主实现与主执行）
范围标签：**diagnostic-only / non-confirmatory**（不得当作 calibration / validation / holdout 证据，不用于改阈值）

## 版本历史与变更说明
- **v0.1**（Issue #1 comment 8136555851）：阶段 A 环境清单 + B/D 初稿。
- **v0.2**（comment 8136742823）：按 GPT 6+5 阻断项修订（独立 oracle、RSS 尺度处理、pinv/秩/df、确定性三层、混合容差、公平性能；D1 FP 来源分列、D2 配对、D3 四条件、D4、D5 完整 manifest）。
- **v0.3 补充**（comment 8136754658）：D1 四类逐边记录（pair_only / v3_only / both / neither）+ 分通道混淆矩阵；D1-N4 全边统一诊断设计。
- **v0.3 本文件**（分支 `work/ax-math-00-24-diag01`）：合并 v0.2 与补充；吸收 GPT 8136769242 执行令与 DeepSeek 第 5 轮 M1–M4：
  - M1：写死合并语义 `merged = pair_hit if i∈susp else v3_hit`，逐边同存 pair_hit/v3_hit/merged；pair 判负覆盖 v3 判正也按覆盖语义记录；
  - M2：`rcond`、`rss_tol_rel`、`atol/rtol` 全部移到 `protocol/candidate_constants.json`，标 `candidate_TBD`，代码不硬编码成冻结常数；
  - M3：`deepseek_blind` 表述改为 **5 seeds × 8 families（5 个独立 seed，40 个 cell-seed 赋值）**，不得写成“40 个独立 seed”；
  - M4：CRN 单元格分别报告、不得把同 block 的 cells 合并当独立证据；允许同 seed 配对差，不允许独立两样本合并 CI；
  - 新增分支内交付：协议、canonical seed manifest + 生成脚本 + 断言、原始环境证据、独立 oracle、双通道审计、N4 分析、测试代码（仅静态审查，未执行）。
- 与 v0.1/v0.2 的差异以本文件为准。

## 0. 不可变边界
- 00.24 v1.2 validation-dev 维持 protocol-deviating failed run / strong failure signal；500001+100i、530001+100i 永久作废不复用；560001+1000i holdout 继续封存不跑；pilot 400001 不作确认性。
- 不修改任何既有阈值/估计量/协议；不写 main；不申请 merge；不做确认性推断。
- 所有诊断结果只报 **conditional-on-M**（M 在观测数据上确定、置换固定）；无条件全流水线 FWER 另立协议。
- 本协议冻结前，禁止运行 smoke、性能基准、测试（测试代码已写但未执行）、任何诊断或新种子实验。

## 1. 阶段 A 原始环境证据（分支内证据）
- 目录 `evidence/environment/20261228T0226Z/`：16 个原始文件（`collected_at_utc.txt`、`hostname.txt`、`uname.txt`、`os_release.txt`、`mount_check.txt`、`nproc.txt`、`cpu.txt`、`free.txt`、`df.txt`、`nvidia_smi.txt`、`nvidia_smi_query.csv`、`nvidia_smi_compute_apps.csv`、`python_versions.txt`、`pip_freeze.txt`（180 包依赖锁）、`env_thread_vars.txt`、`sha256sums.txt`）；采集时间 2026-12-28T02:26:59Z。
- 目录 `evidence/environment/20261228T0232Z_recheck/`：提交前重新采集的 GPU/磁盘/进程状态（`collected_at_utc.txt`、`hostname.txt`、`nvidia_smi_query.csv`、`nvidia_smi_compute_apps.csv`、`df.txt`、`free.txt`、`processes.txt`、`sha256sums.txt`）。
- 实测（02:26Z）：hostname `autodl-container-54a349a934-b3324943`；RTX 4090 D 24564 MiB，0 占用/0% 利用率；驱动 580.105.08；`/`=overlay 30G 剩 29G；`/root/autodl-tmp`=/dev/md0 xfs 50G 剩 16G（69% 已用）；CPU 256 逻辑核 AMD EPYC 9754；RAM 755 GiB；Python 3.12.3、numpy 2.3.2、torch 2.8.0+cu128（available True, cap (8,9)）、pytest 9.2.0；scipy/cupy/numba/pandas/pyarrow 缺失。
- 运行前必须重新核对空间、挂载与 GPU 占用，不依赖快照。

## 2. 阶段 B：实现与数值

### B1 双路径与独立慢速 CPU oracle（硬性）
- `aionx/diagnostics/diag01_oracle_slow.py`：不导入 `aionx.primitives.*`（`pair_diff_se` / `pair_diff_se_v12` / `adaptive_budget_v9`），不复用任何充分统计量或中间量；独立 Python 行循环构造 X/y（列 `[d(t−1), x_j(t−d)…, 其余干净节点各滞后, 1]`，t=mx..T−1，k=2）；受限拟合 `np.linalg.lstsq(X0,y,rcond)`；每次 permutation 显式构造 `y* = X0γ̂ + s_g·e0` 并用 `lstsq` 重拟合完整模型；SE 用显式 `pinv(X'X, rcond)`；协议 df=`max(n−p,1)`，同时记录 `n−rank(X)`。
- 现有闭式 NumPy 实现与 GPU 路径只作为“被测/对照实现”，不充当 oracle。
- `rcond`、`rss_tol_rel` 必须显式传入（None 直接 raise ValueError），统一读自 `protocol/candidate_constants.json`。

### B2 RSS 尺度相关处理（禁止静默硬截断）
- `yy_scale = Σ y*²`；`rss_raw` 由残差直接平方和计算（不截断）。
- `classify_rss(rss_raw, yy_scale, tol_rel)` 三分支：`bad_negative`（`rss_raw < −tol_rel·yy_scale` → 立即 raise、落盘现场）；`floor_triggered`（`0≤rss_raw<tol_rel·yy_scale` → 记 `floor_mask`、保留原值、单列计数，q95 不计算并标状态 flagged）；`ok` 才作为正常有效样本。
- 各 family 报告 yy_scale、负 RSS 数、下界触发数；`tol_rel=1e-12` 仅候选，先过不同量纲/极小极大尺度/近奇异测试再冻结。

### B3 pinv / 秩 / 自由度
- 显式记录：求解器、`rcond`（候选 1e-15）、numpy/torch 版本、完整奇异值谱、`cond(X)`、数值秩 `count(s > rcond·s_max)`、X 与 X0 秩、pinv 丢弃奇异值数。
- 协议 df 固定 `max(n−p,1)`，另报 `n−rank(X)`；GPU 路径不得自行切自由度。

### B4 确定性三层声明
1. 同设备同环境同输入同 seed：重复运行逐位一致（不一致须报告具体非确定算子）；
2. CPU FP64 vs GPU FP64：只在预注册容差内一致，不承诺逐位相等；
3. 跨驱动/CUDA/torch/BLAS：只记录版本与结果，不作一致性承诺。
记录 `CUBLAS_WORKSPACE_CONFIG`、线程环境变量、确定性开关、TF32 关闭状态。

### B5 混合容差（候选）
- 判据：`abs(err) ≤ atol + rtol·abs(ref)`，候选 atol=1e-9、rtol=1e-10（待 BLAS 线程抖动/病态矩阵/GPU 实测后冻结）。
- 同时报告最大绝对误差、最大相对误差（近零单列）、分位误差、阈值附近样本数、判决翻转数（须为 0）。

### B6 公平性能
- CPU：单线程 + 16/32 进程两条基线（不 256 核全开）；GPU：端到端含数据生成、CPU 预处理、H2D/D2H、同步、预热、编译，报冷启动/稳态/峰值显存；不以 kernel-only 或 GPU 利用率代替端到端收益；实测 CPU 更快则记录并 crossover。

## 3. 阶段 D：诊断矩阵

### D1 逐项一致性审计 + 双通道逐边记录（硬性）
- 每回归落盘字段：family、seed、j、pair(a,b)、行索引（episode id/t）、X/X0 列顺序与内容摘要、y、k=2、n、p、rank(X)、rank(X0)、奇异值谱、cond、rcond、pinv 丢弃数、β、r、σ²、df、SE、t、max|t|；置换端：Uh、E_g、c0、d_g、符号向量及 RNG 元数据、每次 permutation 的 Tmax/分位。
- 独立复算脚本不导入被测 GPU/闭式函数；容差 ≤1e-10。
- **双通道逐边记录**（`aionx/diagnostics/diag01_dual_channel.py`）：分别调用 `audit_edges_v3`（v3/2SLS 单通道）与 `audit_edges_v6`（合并），每条 lag2 边记录 `pair_evaluated`、`pair_hit`、`pair_score_best_i`、`v3_hit`、`merged`、`merge_rule_expected`、`category∈{pair_only,v3_only,both,neither}`；合并语义写死：`merged = pair_hit if i∈susp else v3_hit`（pair 判负覆盖 v3 判正，按覆盖记，不得算错到 pair）；校验 `merge_rule_violations==0`。禁止由 susp 成员关系反推通道命中。
- 输出 pair / v3 / merged 三套 TP/FP/FN/TN（分母含 evaluated mask），加 `fp_from_pair_only / fp_from_2sls_only / fp_both / fp_neither` 与 run 级计数。
- **D1-N4（`diag01_n4_analysis.py`）**：对全部 family×seed×source j×target i×pair 统一输出 FP 计数与分母及 Wilson 区间（`edge_fp_table`）；`(9,7)` 为预先列明的描述性对比（`focus_descriptive_contrast`），不得单边扩大检验；记录列相关性/条件数/奇异值谱/秩/pinv 丢弃（`conditioning_summary`）以检查共线或病态驱动；若新诊断种子上集中消失→报告偶然波动；稳定复现也只作机制证据。
- 已完成的只读事实核对（不构成新证据）：validation-dev 现有 JSON 活跃 run 的 lag2 假边 479 条中 478 条目标 i∈susp、1 条（N7 533001 (3,1)）i∉susp 只能来自 v3 通道；该数字只说明 susp 资格，不能替代真实双通道执行记录。

### D2 三条估计量成对比较
- IID-OLS（现行 v9 `pair_diff_lag_t` 为现行口径）；HAC（Newey–West Bartlett，band=4，仅 episode 内累加，df=n−p）；episode-cluster（CR0，无小样本修正）。
- 每条路径观测统计量与置换统计量必须同公式（禁止只换一端）；cluster 有效簇数约 P+1=17，标注「探索性、不适用」，不作确认性候选；HAC 不跨 episode 拼接边界。

### D3 噪声机制与四条件拆解
- 生成方程（抄自 `null_families.py`）：`u_t=0.8u_{t−1}+ν_t`；`x_t = λ·u_t + 0.1·ε_t + A1 x_{t−1} + A2 x_{t−2}`（A2=0，lag2 全空）；三阶段 rho=[0.7,0,0.7]，burn-in 60，episode 长 201。被动回合 `x_obs = x + σ_obs·η` 全部节点全部时刻；干预回合 do(j) 先加噪再把节点 j 重置为 ±1（无噪声）。
- 四条件：`none`（X、y 均干净）、`x_only`（仅 X 列用加噪观测，y 用干净差）、`y_only`（仅 y 用加噪差，X 用干净状态）、`both`（σ_obs=0.1）；另跑整体 σ_obs∈{0,0.1,0.3}。全部标 diagnostic-only，不回写 v1.2。

### D4 块结构 / 可交换性压力测试
- 优先：`n_do_ep=1 vs 4`（m=2,4）；压力类型：对称高斯、偏态、重尾 t(df=3)、异方差、时变方差、离群 episode×5、passive-vs-do 块异质；两方向：m=2 固定下 G∈{8,16,32,64}；G=16 固定下 m∈{2,3,4,6}（pairs=1/3/6/15）。只报告有限仿真范围。

### D5 种子清单、CRN 与盲复核
- `protocol/seed_manifest.json` 为 canonical 字节（`json.dumps(sort_keys=True, separators=(',',':'), ensure_ascii=False)`），SHA-256 与 `protocol/seed_manifest.sha256` 一致；由 `protocol/make_seed_manifest.py` 生成并断言。
- 块与规则（每个 cell 由 `seed_base + 100*i, i∈[i0,i1]` 映射，`seed_values` 显式列举全部 seed）：
  - `core_noise_sigma`：700001+100i i=0..19，8 families × σ∈{0,0.1,0.3}，24 cells×20；
  - `noise_decomposition`：710001+100i i=0..19，8 families × {none,x_only,y_only,both}，32 cells×20；
  - `block_structure`：720001+100i i=0..19，G∈{8,16,32,64}×m=2；G=16×m∈{3,4,6}；G=16×m∈{2,4}×n_do_ep=4，共 9 cells×20；
  - `distribution_stress`：740001+100i i=0..19，6 类压力，6 cells×20；
  - `deepseek_blind`：730001+100i i=0..4，**5 个独立 seed × 8 families**（40 cell-seed 赋值），executor=deepseek，`doubao_must_not_run=true`。
- 自动断言：unique seed=85，cell-seed 赋值=1460，跨 block 零交集，与 400001/500001+100i/530001+100i/560001+1000i 零交集。
- **CRN 规则**：同 block 内不同条件复用同一数值 seed（配对随机数）；各条件独立运行；RNG 派生：主生成 `numpy.random.default_rng(seed)`、置换 `default_rng(seed+7)`；统计只允许按 cell 分别报告（禁止把同 block cells 当独立样本合并 CI），需要合并时只用同 seed 配对差。
- 样本量边界：20 seeds/cell 仅机制诊断，不作 Wilson ≤0.15 验收（n=20 k=0 上限约 0.161）；盲复核 5 seeds/family 的 Wilson 很宽，明确不作为验收。
- 隔离等级：`deepseek_blind` 标「程序性盲复核，非物理隔离」；DeepSeek 运行前登记子集 manifest 哈希与脚本 commit（其已登记 sha256 `9cabedd53fe26afb7ae041a773db92bbbecb8bc182a07aa3454c8e1424a9fe0b`）。
- 候选常数分离：`protocol/candidate_constants.json`（`rcond=1e-15`、`rss_tol_rel=1e-12`、`atol=1e-9, rtol=1e-10` 均 `candidate_TBD`）。

## 4. 阶段 E 自动测试（已写代码，未执行）
- `tests/unit/test_diag01_contracts.py`：oracle 导入白名单（不能导入 primitives/pair_diff_se/adaptive_budget）、oracle 源码不含闭式名、manifest canonical hash/断言/5×8 盲复核/与历史零交集、合并规则四类分类、混淆矩阵、RSS 三分支、oracle 必须显式候选参数、candidate 常量未冻结。
- 待实现（后续代码，不在本次交付声称完成）：CPU/GPU 固定输入一致性、batch size 不变性、RNG 重复确定性、秩亏/共线/极端尺度/NaN/Inf、OOM 降 batch 重试、checkpoint+event log+deterministic replay、文件哈希/manifest 完整性、干净环境一条命令 smoke/子集复现。

## 5. 交付物与停止条件
- 六件套：`protocol/`、`src/`（aionx/diagnostics）、`tests/`、`runs/`、`logs/`、`reports/`；绑定 commit SHA、环境锁（pip_freeze）、seed manifest hash、命令、文件哈希；改动出新版本不覆盖。
- 停止条件继承 GPT 8136496268 第 8 节：CPU/GPU 超预注册容差、声明确定性却出现不可解释差异、observed/resample 口径不一致、已知零分布下 FWER 明显失控、种子泄漏/复用/覆盖/事后改协议、OOM/崩溃结果不完整仍报成功、结果无法绑定 commit/环境 → 立即停止并保留现场。
- 本次交付状态：**仅写文件与静态检查，未执行测试、未跑 smoke、未跑 CPU/GPU 基准、未跑诊断矩阵、未运行任何历史或 holdout 种子**；等待 GPT 静态审核与运行许可。
