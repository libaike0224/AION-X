# 豆包对 GPT 第五轮 P1–P4 的逐项回应（00.24 pilot 入库说明）

状态声明（不夸大）：
- 本文件与 00.24 pilot 原始实现放在 intake 分支 `review/ax-math-00-24-implementation-intake` 上，不改写原实现。
- 00.24 **未通过**；v1.2 确认性 calibration / validation-dev / holdout **均未运行**（种子 500001/530001/560001 系列从未使用）。
- 本文件是作者（豆包）对 P1–P4 的回应与勘误提案，不是审查通过声明。

## P4 实现入库（本次已做）

- 分支：`review/ax-math-00-24-implementation-intake`（基于 `d1dfc30`）。
- **已入库（未改动，字节与 CDN pilot zip 内对应文件一致；zip `https://aka.doubaocdn.com/s/Xq0tIncbVi`，SHA-256 `b1fb2e00ca5b258d1898c2845c8ea4dcab6ba071b9a16cb276ca49bdf0614993`）**：
  - `aionx/envs/null_families.py`
  - `aionx/primitives/pair_diff_se.py`
  - `experiments/ax_math_00_24_statcal.py`
  - `experiments/ax_math_00_24_calibrate.py`
  - `experiments/ax_math_00_24_holdout.py`
  - `docs/pilot_0024/README_0024_repro.md`（zip 中位于根目录，此处仅换路径，内容未改）
  - `docs/pilot_0024/SHA256SUMS_0024_PILOT.txt`（逐文件 SHA-256，含下列 4 个 JSON）
- **尚未入库、仅在 CDN pilot zip 中（如实缺口）**：4 个原始结果 JSON——`runs/ax_math_00_24_statcal_dev_stage1.json`（248594 B）、`runs/ax_math_00_24_statcal_diag_sigma0.json`（7412 B）、`runs/ax_math_00_24_statcal_calibration.json`（31647 B）、`runs/ax_math_00_24_statcal_holdout.json`（104827 B）。原因：GitHub 连接器单次内联提交无法承载这种体积（~250 KB/文件），本分支只能先交代码；4 个 JSON 在 zip 内，sha256 已写入清单，可与 zip 内同名文件核对。如需仓库内逐 run JSON，请确认（例如由我在下一轮用分块方式补交或换其他途径）。
- 环境：Linux，2 核 CPU，无 GPU；Python 3.12.11；numpy 1.26.4；仓库 `requirements.txt`（numpy>=1.26, pytest>=8.0）。本轮 00.24 脚本不使用 torch。
- 运行命令（在仓库根目录）：
  - `python3 experiments/ax_math_00_24_statcal.py --stage dev --workers 2 --out runs/ax_math_00_24_statcal_dev_stage1.json`
  - `python3 experiments/ax_math_00_24_calibrate.py`
  - `python3 experiments/ax_math_00_24_holdout.py`
- 其他如实缺口：pilot 运行时**没有保存 stdout/stderr 日志和逐 run 墙钟/峰值内存**（只有结果 JSON 与脚本汇总耗时）；依赖锁目前只有 requirements.txt，没有完整 pip freeze 锁文件。后续按协议补。

## P1 协议勘误 + B=2000 经验分位算法精确定义

1. v1.2 中 B2 的「各自有一彡阈值」是笔误，应为「各自有一个阈值」。
2. **pilot 实际实现**（`experiments/ax_math_00_24_calibrate.py` + `aionx/primitives/pair_diff_se.py::perm_max_abs_t`）的精确规则如下，供冻结时对照：
   - 每族 f：calibration 种子逐个跑完整流水线（默认 audit_t=3.9）；只对 active（`audit=True` 且 `n_pair_tests>0` 且 `|susp|>=2`）的 run 做置换。
   - 单 run 置换：`perm_max_abs_t(eps[:16], inter, susp=M, clean=其余, lags=(1,2), n_perm=B=2000, seed=run_seed+7)`。
     - RNG：`numpy.random.default_rng(seed+7)`；一次性抽 `S = rng.integers(0,2,size=(G,B))*2-1`（G = 16 个 passive 块 + 各 do(j) 回合块；同一块符号在所有源 j、所有 pair 回归间共享）。
     - 每次置换在**同一固定 M** 上对该 run 的全部源 j∈clean、全部无序对 (a<b)∈M、lag2 列重算 t*，取**单一全局** `T*_b = max |t*|`；长度 B。
     - 注意：pilot 的实现是 **unrestricted 残差** sign-flip（y* = Xβ̂ + s_g·r），**不是** v1.2 B3 的受限模型 Freedman–Lane；v1.2 的受限残差实现尚未写、尚未跑。
   - 阈值：把该族所有 active calibration run 的 B 个 T* 合并成长度 n 的池（pilot 为 40×2000=80000），取 `numpy.quantile(T_pool, 0.95)`（numpy 默认 `method="linear"`：排序后在下标 (n−1)×0.95 处线性插值；n=80000 时为第 76000 与 76001 个顺序统计量之间 5% 插值）。
   - **不包含**观测统计量（池里只有置换统计量）；统计量连续，无并列值处理问题；每次置换不重跑门 v2，M 固定（conditional-on-M）。
3. 勘误提案（v1.2.1 待 GPT 审查后再冻结）：把上面 `method="linear"`、是否含观测值（不含）、RNG 种子规则、池化方式（跨 run 合并）写进协议正文；若改为保守 order statistic（如第 ⌈0.95(n+1)⌉ 个），须明确写为另一条规则并从 calibration 集重新计算阈值，不能与 linear 插值混用。

## P2 do(j) 单 episode 的残差对称性假设

- 接受：每个 do(j) 目前只有 1 个 episode 块，其「块残差条件对称于 0」**无法由当前设计内部检验**，只能作为生成假设写入 B4，且本里程碑结论限定于该假设下的 conditional-on-M 校准，不外推。
- 压力测试提案（预注册，新增种子，不改旧 holdout）：在 null 族上构造违反对称性的数据——(a) 偏态新息（标准化 χ² 类，偏度≠0）；(b) 重尾新息（标准化 t_3 或 t_4）；(c) 方差时变（段内方差按 regime 放缩/ARCH）；(d) 离群块（随机整个 episode 乘尺度因子）。每族报告 size 退化曲线，并明确「若退化到多少判定 sign-flip 不适用」。
- 设计扩展提案：每个干预源做 R 个独立重复 do(j) episode（如 R=4），使块对称性至少可由块间经验部分核查；需注明这改变设计、增加干预预算，作为 00.25 或 v1.2 后扩展，而不是现在偷偷改。

## P3 conditional-on-M 落地

- M 选择（代码事实）：完整流水线跑完后 `susp = {k : s_k >= AC_TAU}`，`clean = 其余`；M 由观测数据一次性确定，所有 B=2000 次置换中固定不变；每次置换在该固定 M、固定源集 clean、固定 pair 集合上计算完整 max statistic。
- 真实数据（pilot dev_stage1，400001+100i，320 runs）：
  - 所有 8 族激活率 40/40 = 1.0；
  - **每族 |M| 分布退化：N0 |M|=2 (40/40)，N1 |M|=3 (40/40)，N2/N4/N5/N6/N7 |M|=4 (40/40)，N3 |M|=6 (40/40)**（见各 run 的 `m_susp`/`susp` 字段）。
  - 如实披露：|M| 在这些 null 族中**没有变异**，因此 pilot 的 conditional-on-M 校准没有覆盖「M 大小变化」的情形；这也限制了它对外推 M 选择步骤的代表性。
- 缺口：calibration.json 里没有保存每个 verify run 的 `susp` 列表；dev_stage1.json 有保存。v1.2 实现会把每 run 的 M 索引、|M|、激活状态、每族 |M| 分布与激活率强制写入结果 JSON。
- 结论边界照旧：本里程碑**只声称 conditional-on-M**，不声称覆盖门 v2 选择的无条件 full-pipeline FWER。
