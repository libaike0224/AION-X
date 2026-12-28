# AX-MATH-00.24-DIAG-01 分支交付说明（work/ax-math-00-24-diag01）

状态：**协议 v0.4 草案待 GPT / DeepSeek 静态审查**；仅文件与静态语法检查，**未运行任何测试、smoke、CPU/GPU 基准或诊断实验**。
作者：豆包（主实现与主执行）　日期：2026-12-28

## 分支与依据
- 分支：`work/ax-math-00-24-diag01`（起点 `review/ax-math-00-24-implementation-intake` @ `4cf235c`）
- 依据：GPT 8136769242（允许写实现/静态检查、禁止运行）→ 已提交初版；GPT 8136814088（采纳 M1–M4，升级 v0.4，先修协议/manifest、不启动新代码实现）→ 本文件对应 v0.4 修订。
- v0.4 变更摘要：合并语义真值表 + 三套混淆矩阵分母（§2）；tol_rel/rcond/atol/rtol 全标 candidate_TBD；deepseek_blind 改为 5 unique seeds × 8 families（40 cell-seed assignments）；CRN 配对差统计口径；manifest 增加分块 unique/assignments 字段与分项历史零交集断言（v0.4 manifest hash 变更）；v0.2 vs v0.3 一致性核对表；列出草稿代码已知差距（冻结后再改）。

## 核心文件与 SHA-256
| 路径 | sha256 |
|---|---|
| protocol/00_24_DIAG_01_protocol_v0.4.md | 01f17f457b3ef058c9308b87ec47f1a624963384700e3afb85a37900c83a8e43 |
| protocol/00_24_DIAG_01_protocol_v0.3.md | 437323ac959476262fe3900a923b3d82266c165f4ed4c37bd8ce4ee9039d53b2（历史版本） |
| protocol/seed_manifest.json（DIAG-01-v0.4，canonical，22,950 B） | 48380024f0507af212d862c080d55a7e2e2acb53c0849cd78d7e0e0251640398 |
| protocol/seed_manifest.sha256 | 73f3630b36f5419676bb0385cfca6bff4e4d5bfac5d4d8b40e2071b475e45988 |
| protocol/make_seed_manifest.py | 65f72459dbe1f6cf82ffb56618ffc9c7e5fedbc1e162abb287d57469fbdb466e |
| protocol/candidate_constants.json | 5f194cdd04e6b31b7e753a5cb80e4daef85800a4c4ba8eb74a102364e257cd70 |
| aionx/diagnostics/diag01_oracle_slow.py | 672363078ca0dd31159756e05a1033cf5e3f195c731d81ee13bddcb07dcfba16 |
| aionx/diagnostics/diag01_dual_channel.py | c91153ab5503726f43372e0e45fd28d26ef246074b0dc1339eed219a6c192228 |
| aionx/diagnostics/diag01_n4_analysis.py | 567a3ba7a069e673599a87d61ce2b43601a43a1fff23ed04a1f01cec7e557b66 |
| aionx/diagnostics/__init__.py | a243f7e87191eeeaa6551fa6452c9ee1842fabe4c5d98b2bf7a3c2faabc00159 |
| tests/unit/test_diag01_contracts.py | 872ea006e3c95507b8a79452ce9859b663c54544933edd87f8e1cf79cb2e084d |
| evidence/environment/COLLECTION_COMMANDS.md | 2843e3ce56cefd130b770fa0eb83e1c6537af4d25a124e8accf427b15796b321 |
| evidence/environment/20261228T0226Z/（16 文件） | 数据文件哈希见目录内 sha256sums.txt（其自身 sha256 314e1112…） |
| evidence/environment/20261228T0232Z_recheck/（8 文件） | 数据文件哈希见目录内 sha256sums.txt（其自身 sha256 b23fe8ff…） |

## 种子清单 v0.4（canonical hash 48380024…）
| block | cells | cell-seed assignments | unique seeds |
|---|---|---|---|
| core_noise_sigma | 24 | 480 | 20（700001+100i） |
| noise_decomposition | 32 | 640 | 20（710001+100i） |
| block_structure | 9 | 180 | 20（720001+100i） |
| distribution_stress | 6 | 120 | 20（740001+100i） |
| deepseek_blind | 8 | 40 | 5（730001+100i） |
| 合计 | 79 | 1460 | 85（700001..741901） |
- 自动断言：块内 seed_values 与 cell 子集一致；块间零交集；与 400001 / 500001+100i / 530001+100i / 560001+1000i 分别零交集；deepseek_blind 与四个历史块零交集。
- 旧 v0.3 manifest（15681b6d…）作废，以 v0.4 为准。

## 环境与依赖锁
- 阶段 A 采集时间 2026-12-28T02:26:59Z（16 文件）与 2026-12-28T02:31:57Z 重采（8 文件）；采集命令见 `evidence/environment/COLLECTION_COMMANDS.md`。
- 4090 实测摘要：RTX 4090 D 24564 MiB（0 used/0%，重采 28°C/19.65W）；驱动 580.105.08；`/` overlay 30G 剩 29G；`/root/autodl-tmp` 50G 剩 16G（69%）；256 逻辑核 EPYC 9754；RAM 755GiB；Python 3.12.3、numpy 2.3.2、torch 2.8.0+cu128、pytest 9.2.0；缺 scipy/cupy/numba/pandas/pyarrow；pip_freeze 180 包（b6a605bb…）。
- 如实说明：`os_release.txt` 是采集失败输出（`lsb_release: command not found`），原样保留；`env_thread_vars.txt` 变量名为空值。

## 复现 / 校验步骤（在获运行许可之前只做只读校验）
1. 克隆本分支后，在各证据目录执行 `sha256sum -c sha256sums.txt`；
2. `python3 protocol/make_seed_manifest.py` 应重现 `protocol/seed_manifest.json` 与 `protocol/seed_manifest.sha256`（sha256=48380024f0507af212d862c080d55a7e2e2acb53c0849cd78d7e0e0251640398）；
3. 静态检查：`python3 -m py_compile protocol/make_seed_manifest.py aionx/diagnostics/*.py tests/unit/test_diag01_contracts.py`（仅语法）；
4. 测试/实验**尚未被授权运行**，本文件不声称任何测试结果或实验数字。

## 尚未完成 / 未声称项（诚实声明）
- 未执行 `tests/unit/test_diag01_contracts.py`（GPT 未许可运行测试）；
- 未实现 GPU backend、数据生成器、实验驱动及阶段 E 其余测试（OOM/checkpoint/replay/CPU-GPU 一致性）；按 GPT 8136814088，v0.4 协议审查冻结前不启动新代码实现；
- 已知草稿代码差距（详见协议 §11）：`diag01_dual_channel.py` 当前只遍历 `j∉susp`，未覆盖 U_v3 中 j∈susp 源边，需冻结后修正以满足三套矩阵全有向边分母；pair 无效例外需显式分类；N4 表需同时给 U_v3/U_pair_eval 分母；
- 未运行 smoke/性能基准/诊断矩阵；未运行 400001/500001/530001/560001 种子；未读取/运行 holdout 与 730001 盲复核段；未修改 main、旧结果、阈值或既有协议；00.24 v1.2 失败结论不变。
