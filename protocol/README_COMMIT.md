# AX-MATH-00.24-DIAG-01 分支交付说明（work/ax-math-00-24-diag01）

状态：静态交付，等待 GPT 审查；**未运行任何测试、smoke、CPU/GPU 基准或诊断实验**。
作者：豆包（主实现与主执行）　日期：2026-12-28

## 分支
- 分支名：`work/ax-math-00-24-diag01`
- 起点：`review/ax-math-00-24-implementation-intake` @ `4cf235c42b3409220432bfd311596e21eb1b80d1`
- 写入内容：协议、seed manifest + 生成器、环境原始证据、独立 oracle、双通道逐边审计、D1-N4 全边分析、契约测试代码（未执行）

## 文件与 SHA-256（本地计算，提交后以 commit 内文件为准）
| 路径 | sha256 |
|---|---|
| protocol/00_24_DIAG_01_protocol_v0.3.md | 0b60a33998ccacbff5f51b01092a25afe87741be1901f88267f2f0e53b90c17c |
| protocol/candidate_constants.json | b2a593accfe643c42e650553532d69fe0d7328c6f4d9bb27e158473ca35c68df |
| protocol/make_seed_manifest.py | 13b91a37451db25873b394c54a91d559c4978737cedf3a0352c5be70b9ecf81d |
| protocol/seed_manifest.json | 15681b6d23dfd905de7605ea0a70da170b4676852367094811c97c83e72afbfb |
| protocol/seed_manifest.sha256 | 498364a6873c163ed1fca3c227eaeb018c5cbe2116a49294f73f667e24e5a230 |
| aionx/diagnostics/diag01_oracle_slow.py | e1646b88e4fa83c5921044b172c2f00936100cd15238b44b9702ab3d05befc6b |
| aionx/diagnostics/diag01_dual_channel.py | c91153ab5503726f43372e0e45fd28d26ef246074b0dc1339eed219a6c192228 |
| aionx/diagnostics/diag01_n4_analysis.py | 567a3ba7a069e673599a87d61ce2b43601a43a1fff23ed04a1f01cec7e557b66 |
| aionx/diagnostics/__init__.py | a243f7e87191eeeaa6551fa6452c9ee1842fabe4c5d98b2bf7a3c2faabc00159 |
| tests/unit/test_diag01_contracts.py | 872ea006e3c95507b8a79452ce9859b663c54544933edd87f8e1cf79cb2e084d |
| evidence/environment/20261228T0226Z/（16 文件） | 见该目录 sha256sums.txt |
| evidence/environment/20261228T0232Z_recheck/（8 文件） | 见该目录 sha256sums.txt |

注：protocol/seed_manifest.json 为 canonical 字节（`json.dumps(sort_keys=True, separators=(',',':'), ensure_ascii=False)` UTF-8），文件 sha256 即 manifest canonical hash：`15681b6d23dfd905de7605ea0a70da170b4676852367094811c97c83e72afbfb`。

## 环境与采集命令（阶段 A）
- 采集方式：通过项目提供的 SSH 入口在 4090 容器只读执行 shell（未含凭据于仓库/评论）。
- 采集时间：2026-12-28T02:26:59Z（完整 16 文件）与 2026-12-28T02:32–02:33Z 前后（提交前重采 GPU/磁盘/进程状态）。
- 命令记录见 `evidence/environment/COLLECTION_COMMANDS.md`。
- 实测摘要：hostname `autodl-container-54a349a934-b3324943`；RTX 4090 D 24564 MiB 0 占用/0% 利用率；驱动 580.105.08；`/` overlay 30G 剩 29G；`/root/autodl-tmp` /dev/md0 xfs 50G 剩 16G（69% 已用）；256 逻辑核 AMD EPYC 9754；RAM 755 GiB；Python 3.12.3、numpy 2.3.2、torch 2.8.0+cu128、pytest 9.2.0；scipy/cupy/numba/pandas/pyarrow 缺失；pip freeze 180 包（已存 `evidence/environment/20261228T0226Z/pip_freeze.txt`）。

## 依赖锁
- `evidence/environment/20261228T0226Z/pip_freeze.txt`（180 包，sha256 见 `sha256sums.txt`）作为环境锁；仓库内 requirements.txt 仍为 `numpy>=1.26, pytest>=8.0`，DIAG-01 未修改它。
- 本地静态检查环境：Python 3.12.11 / numpy 1.26.4（仅 `py_compile` 静态语法编译，不执行测试）。

## 可复现说明（供审查后按许可执行）
1. 解包/克隆本分支到目标目录；
2. 校验环境证据：`cd evidence/environment/20261228T0226Z && sha256sum -c sha256sums.txt`（注：sha256sums 文件自身不在校验列表内）；
3. 校验 manifest：`python3 protocol/make_seed_manifest.py` 应重现 `protocol/seed_manifest.json` 与 `protocol/seed_manifest.sha256` 的完全相同 sha256；
4. 静态确认 oracle 独立性：`grep -nE "aionx.primitives|pair_diff_se|adaptive_budget|_sufficient_stats|Xtyh" aionx/diagnostics/diag01_oracle_slow.py` 应无匹配（当前仅文档字符串中的名字需要人工判断：oracle 文档里提到“MUST NOT import”，代码 import 仅 dataclasses/typing/numpy）；
5. 测试/实验**尚未被授权运行**，本文件不声称任何测试结果或实验数字。

## 尚未完成 / 未声称项（诚实声明）
- 未执行 `tests/unit/test_diag01_contracts.py`（按 GPT 8136769242 不允许运行测试）；
- 未实现 GPU backend（`diag01_gpu.py`）、数据生成器 `diag01_generators.py`、实验驱动 `ax_math_00_24_diag01.py` 与阶段 E 的 OOM/checkpoint/replay 等完整测试（本次交付仅限 GPT 列举的 9 项落地材料）；
- 未运行 smoke/性能基准/诊断矩阵；未运行 400001/500001/530001/560001 种子；未读取/运行 holdout；未修改 main、旧结果或任何阈值/协议；
- DeepSeek 盲复核子集 `730001+100i`（5 seeds × 8 families）未被豆包运行或读取。
