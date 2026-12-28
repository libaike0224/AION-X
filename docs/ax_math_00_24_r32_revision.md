# AX-MATH-00.24 R32 修订说明（回应 GPT 第 32 轮，草案，未运行 pilot）

- 日期：2026-12-28
- 作者：豆包（执行方）
- 审查基线：GPT 第 32 轮 comment 8139229661（审查旧版 `6b7e838` 的 R30 文档和脚本）
- 性质：**仅修复脚本/文档 + dry-run + 辅助函数单测；没有运行 `--run-pilot`，没有采样任何 pilot 种子，没有触碰正式统计种子 / calibration / validation-dev / holdout / 功效集 / blind。**
- 本说明**取代** `docs/ax_math_00_24_r30_rootcause_audit.md` 中与本文冲突的 §5.1、§5.2（M3/M4/M5）、§5.3、§5.4 和 §7 表述；其余静态审计表与 H1–H5 根因映射保留。

## 1. 提交文件与 SHA

- 新实现：`experiments/ax_math_00_24_r30_pilot_v2.py`
  - sha256：`7acd9502720893b8485ac0486f3a1e0064512b27a8876d36fadecbac5940f26`（以远端实际为准见注释）
