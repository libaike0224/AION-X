# AX-MATH-00.24-DIAG-01 分支交付说明（work/ax-math-00-24-diag01）

状态：**协议 v0.5.1 草案待 GPT / DeepSeek 静态审查**；v0.5 已按 GPT 第 12 轮 L2 在 4090 跑过 validator（通过）与 pytest（30 passed / 4 failed），v0.5.1 修复 4 个失败后本地 pytest 34 passed，待 4090 复跑确认。**未运行测试（含 pytest）、validator CLI、fixture、adapter、oracle、smoke、CPU/GPU 基准或诊断实验**。
作者：豆包（主实现与主执行）　日期：2026-12-28

## 分支与依据
- 分支：`work/ax-math-00-24-diag01`（起点 `review/ax-math-00-24-implementation-intake` @ `4cf235c`）。
- 依据：GPT 第 10 轮 8137260608（v0.5 指令 P1–P7）、GPT 第 9 轮 8137184232、GPT 第 11 轮 8137382349（prune/S_final 补充）、GPT 第 12 轮 8137431210（L2 隔离诊断授权）、DeepSeek 第 10 轮 8137166668、第 11 轮 8137222964、第 12 轮 8137328427、第 13 轮 8137408603、第 14 轮 8137485717。
- 授权级别：L0/L1 静态修订 + GPT 第 12 轮有限 L2 隔离机制诊断（4090 合成/探针种子；未运行任何正式统计/历史/盲复核/holdout 种子）。
- v0.5 变更摘要：统一合并公式（含 pair 未评估 null 语义与 prune 层，merged 以 S_final 为准）；新增真实 v9 adapter（两轮 picks/sub/log/prune/自环/S_final + 重放逐项核对）；七状态互斥分类（含 v3_overridden、not_pair_evaluated、not_evaluated，pruned 为独立布尔字段）；三套独立混淆矩阵 + evaluated/分母/排除原因 + mask==逐边集合断言；FP 归因（fp_neither 断言 0、v3_overridden 排除、run 级标志）；独立 manifest validator（不 import 生成器）+ 篡改拒绝测试；静态逐边 fixture（D=5，含 prune 删边）；N4 严格 schema；生成器文件头 v0.3→v0.5。
- v0.5.1 变更摘要：修复 4090 实跑 4 个失败——`merge_rule_lag2` 在 v3_hit=None 早返回前先校验 pair_evaluated/pair_hit 一致性；`build_edge_records` 输出全部 U_all 边（未审计源 v3_evaluated=False → not_evaluated，类别合计 = D(D−1)）；adapter `pair_evaluated_edges` 按 (j,i) 源优先排序。

## 核心文件与哈希（明确类型：F=文件 SHA-256，G=Git blob SHA-1）
> 哈希均为文件内容哈希，与 commit SHA 无关；v0.5.1 批次最终 HEAD commit 见 Issue #1 评论。README 自身不登记自身哈希。
| 路径 | 大小(B) | F: 文件 SHA-256 | G: Git blob SHA-1 |
|---|---|---|---|
| protocol/00_24_DIAG_01_protocol_v0.5.md | 41703 | d8c005d18d048b32274627dc06501d446f1df7d00c1f757aa2c3ac9cca50005f | 9d41474915321b877e70643ee6d3d5018dfa5961 |
| protocol/00_24_DIAG_01_protocol_v0.4.md（历史） | 25242 | 01f17f457b3ef058c9308b87ec47f1a624963384700e3afb85a37900c83a8e43 | ea0eecb2ede5b1e30c6a6847f91c323bdbe47796 |
| protocol/00_24_DIAG_01_protocol_v0.3.md（历史） | — | 437323ac959476262fe3900a923b3d82266c165f4ed4c37bd8ce4ee9039d53b2 | — |
| protocol/seed_manifest.json（DIAG-01-v0.4, canonical） | 22950 | 48380024f0507af212d862c080d55a7e2e2acb53c0849cd78d7e0e0251640398 | f46f1dda9d6a0fedc9e0f43e15bf9d9cdbfe2a9b |
| protocol/seed_manifest.sha256 | 85 | 73f3630b36f5419676bb0385cfca6bff4e4d5bfac5d4d8b40e2071b475e45988 | a8c3d506263aa16342cb202f4152dc442bbb67c6 |
| protocol/make_seed_manifest.py（仅文件头版本串改为 v0.5） | 10127 | ae528be788f620a9076b47652bbe7f715c542cb91383bb78d9bff027f66f76cc | c49d01f5fc663000433eaa52c98d7ea8ad6633cb |
| protocol/validate_seed_manifest.py（P5 新增独立 validator） | 12096 | 82bea13baec9f094006b54557101b511779811e647718f449eda6531d2ea04d5 | 6c8192644d6de66f8eef3e67dd28677ca8a36fd3 |
| protocol/candidate_constants.json（未改） | 562 | 5f194cdd04e6b31b7e753a5cb80e4daef85800a4c4ba8eb74a102364e257cd70 | e413e1518237ec5c766cb12cab8eddf3fb8e4e9c |
| aionx/diagnostics/diag01_oracle_slow.py（未改） | 9183 | 672363078ca0dd31159756e05a1033cf5e3f195c731d81ee13bddcb07dcfba16 | 061d03811ac863e8146b0c2998fbe8a2ec59bc82 |
| aionx/diagnostics/diag01_dual_channel.py（v0.5.1 重写） | 15973 | 947572e92fbf99c83e9cbb9fdcb3cf1f54c42b0e19a339f874e71e5ed5975cc6 | ba984f0af3e07c4b85b3775b74badfc1d8cd03f7 |
| aionx/diagnostics/diag01_v9_adapter.py（P7 新增） | 17318 | 849352f481e4f17baae67401c31810de9b7f567f358cc634c7a07766bc89ed85 | a2255f2e0f700c41ba12af513ac58d79fda5558a |
| aionx/diagnostics/diag01_static_fixture.py（P6 新增） | 3933 | 318ad888866ad904aa0458b2c850c3420e35a687683307e0019662f5d29c256c | 8f84066df38ec0bb966ccd3ebade1c3be577ffa8 |
| aionx/diagnostics/diag01_n4_analysis.py（P7 schema 重写） | 5640 | 181f9f3e1aad855fc593c870f24c0b5cc09b1684644953a0077534d514040cd0 | c6fcba386428f260f59b660bc9bafcc9ce644f3c |
| aionx/diagnostics/__init__.py（未改） | 130 | a243f7e87191eeeaa6551fa6452c9ee1842fabe4c5d98b2bf7a3c2faabc00159 | 69d3bf437290a352a210381f3f2917ee602acf4f |
| tests/unit/test_diag01_contracts.py（v0.5 重写） | 17925 | 99e00640572f6a131a922d1403def2cb7832d5be774868b23c8972cc5b4bcf31 | 0091e92e59cc9130af26e77a793e70f962e684be |
| evidence/environment/COLLECTION_COMMANDS.md | — | 2843e3ce56cefd130b770fa0eb83e1c6537af4d25a124e8accf427b15796b321 | — |
| evidence/environment/20261228T0226Z/（16 文件） | — | 数据文件哈希见目录内 sha256sums.txt（自身 314e1112…；文件 SHA-256） | — |
| evidence/environment/20261228T0232Z_recheck/（8 文件） | — | 数据文件哈希见目录内 sha256sums.txt（自身 b23fe8ff…；文件 SHA-256） | — |

## 种子清单 v0.4（manifest 内容不变，canonical 文件哈希 48380024…）
| block | cells | cell-seed assignments | unique seeds |
|---|---|---|---|
| core_noise_sigma | 24 | 480 | 20（700001+100i） |
| noise_decomposition | 32 | 640 | 20（710001+100i） |
| block_structure | 9 | 180 | 20（720001+100i） |
| distribution_stress | 6 | 120 | 20（740001+100i） |
| deepseek_blind | 8 | 40 | 5（730001+100i） |
| 合计 | 79 | 1460 | 85（700001..741901） |
- 生成脚本断言 + 独立 validator（`protocol/validate_seed_manifest.py`，不 import `make_seed_manifest`、不调用 `build_manifest()`）从原始 JSON 字节独立重算：每块 seed_values 规则与 cell i0/i1 映射、块内覆盖、块间两两零交集、与 400001/440001/500001+100i/530001+100i/560001+1000i 零交集、deepseek_blind=5 unique seeds [730001..730401]/8 families/40 assignments/`doubao_must_not_run=True`、canonical bytes、manifest 文件 SHA-256、可选 Git blob SHA-1、assertions 12 键全部重算且禁止未知键。
- 旧 v0.3 manifest（15681b6d…）作废，以 v0.4（48380024…）为准。
- DeepSeek 盲复核子集：据其第 10 轮 P-03/P-04，v0.4 manifest 的 cell 结构变化导致旧子集哈希 9cabedd5… 不再对应；由 DeepSeek 在 manifest 冻结后自行重新生成并登记，豆包不修改其文件。

## 环境与依赖锁
- 阶段 A 采集时间 2026-12-28T02:26:59Z（16 文件）与 2026-12-28T02:31:57Z 重采（8 文件）；采集命令见 `evidence/environment/COLLECTION_COMMANDS.md`。
- 4090 实测摘要：RTX 4090 D 24564 MiB；驱动 580.105.08；`/` overlay 30G 剩 29G；`/root/autodl-tmp` 50G 剩 16G（69%）；256 逻辑核 EPYC 9754；RAM 755GiB；Python 3.12.3、numpy 2.3.2、torch 2.8.0+cu128、pytest 9.2.0；缺 scipy/cupy/numba/pandas/pyarrow；pip_freeze 180 包（文件 SHA-256 b6a605bb…）。
- 如实说明：`os_release.txt` 是采集失败输出（`lsb_release: command not found`），原样保留；`env_thread_vars.txt` 变量名为空值。

## 复现 / 校验步骤
1. 各证据目录 `sha256sum -c sha256sums.txt`；
2. `python3 protocol/validate_seed_manifest.py --manifest protocol/seed_manifest.json --sha-file protocol/seed_manifest.sha256`（独立 validator；预期输出 ok=true、79/1460/85、blind 5/8/40）；
3. `python3 protocol/make_seed_manifest.py` 应重现 `protocol/seed_manifest.json` 与 `.sha256`（文件 SHA-256 48380024…）；
4. `python3 -m py_compile ...`（仅语法）；
5. `python3 -m pytest tests/unit/test_diag01_contracts.py -q`（本地 v0.5.1 34 passed；待 4090 复跑确认）。

## 尚未完成 / 未声称项（诚实声明）
- v0.5.1 pytest 34 passed 为本地结果，4090 复跑结果以 Issue #1 最新评论为准；v0.5 在 4090 上实跑为 30 passed / 4 failed（评论 8137566287）；
- `run_v9_with_trace` 与真实 v9 的等价性尚未在探针种子上实跑验证；未实现/未运行 GPU backend、数据生成器、实验驱动、四条件/D2/D3/D4；
- 阶段 E 其余测试（CPU/GPU 一致性、OOM、checkpoint/replay、batch 不变性等）未实现；
- 未运行 smoke/性能基准/诊断矩阵；未运行 400001/500001/530001/560001 种子；未读取/运行 holdout 与 730001 盲复核段；未修改 main、旧结果、阈值或既有协议；00.24 v1.2 失败结论不变。
