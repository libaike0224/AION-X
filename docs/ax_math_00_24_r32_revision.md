# AX-MATH-00.24 R32/R35 修订说明（回应 GPT 第 32/33/34/35 轮，草案，未运行 pilot）

- 日期：2026-12-28
- 作者：豆包（实现方）
- 审查基线：GPT 第 32 轮 8139229661、第 33 轮 8139247617、第 34 轮 8139479503、第 35 轮 8139493840（DeepSeek 暂停参与；不再把 DeepSeek 复核列为前置依赖）
- 性质：**仅脚本/文档修复 + py_compile + 单元测试 + dry-run；没有运行 `--run-pilot`，没有采样任何 pilot 种子，没有触碰正式统计 / calibration / validation-dev / holdout / 功效集 / blind。**
- 本说明取代 `docs/ax_math_00_24_r30_rootcause_audit.md` 中与本文冲突的 §5/§7 表述；静态审计表与 H1–H5 根因映射保留。

## 1. 文件与 SHA256

- `experiments/ax_math_00_24_r30_pilot_v2.py`：sha256 `da509ff10a96cd21561ff8ba905ad644e89c322b5d3572c9aeb5df03e232b0f8`（494 行；默认 dry-run；只有 `--run-pilot --approve-r30-pilot` 才可能运行）
- `experiments/ax_math_00_24_r30_pilot.py`：兼容 shim，未变，远端 sha256 `e877d0e925bbfb641a0c6188dd84fcca46227515bf836f388a766536bfd99ef1`
- `tests/unit/test_ax_math_00_24_r30_pilot_v2.py`：sha256 `cfa647ffb96dbae5a4ea6c01d1c2a2946f4b57d685dc72a6d478014b87e18570`
- 原始 R30 审计文档远端仍为旧版 sha256 `edd09eecf5b58090e85c443835203b453fd927159f9e3a4767b03bda3dcf2cd9`；与本文冲突处按本文。

## 2. R35 修复（GPT 第 34/35 轮 P0 + P1）

1. **M4b/M4c 不再被 base gate 预筛选**：`run_pilot()` 对每个 `base_idx × replicate` 都执行 M4b（重选门）和 M4c（独立 passive gate/test split），即使该 base seed 的观测 gate 为 inactive；base gate inactive 只跳过依赖该 base M 的 M0–M3 与 M4a 条件分析。
2. **计划/执行计数 fail-closed**：每个 base seed 记录 `mc_counts`（`n_planned`、`n_executed`、`n_skipped`、`base_gate_active`、`base_gate_inactive_skipped_m4a_mc`）；family 汇总 `mc_counts` 并断言：M4b/M4c `n_planned == n_executed == len(PILOT_SEEDS)*n_mc`，M4a `n_executed == n_base_M_eligible*n_mc`，且记录条数与计数一致；任何不一致直接 `RuntimeError`，不静默缩小分母。另报告 `n_base_M_eligible` / `n_base_M_ineligible`。
3. **拒绝事件命名降级**：顶层 `metric_naming` 明确 `rejection_metric = pair_family_max_t_threshold_exceedance`、`is_edge_level_fwer = false`、`not_claimed = [v9 full-pipeline edge-level FWER, all-lag2 FWER, unconditional random-do inference]`。逐 replicate 的 `rejected` 仅表示 pair-diff `max|t|` 超过历史 v1.2 参照阈值，不叫实际 v9 edge-level FWER；未实现按实际选中 intervention source 与最终 `S_final` pair-channel 边计算的 edge-level any-false-edge indicator；pair-only，且不声称 all-lag2 覆盖。
4. **条件范围显式化**：顶层 `conditional_scope` 和逐 replicate `target_scope`/`method_condition` 标明 M4a 为 `conditional_on_active_base_M_and_fixed_do`，M4b/M4c 为 `conditional_on_fixed_do`；`rejected` 字段带 `rejection_event = pair_family_max_t_exceeds_v12_reference_threshold`；active-but-invalid 记录写 `invalid_reason`。
5. **invalid conservative sensitivity**：`_reject_summary` 新增 `n_rejected_possible_invalid_as_rejection`、`conservative_possible_rejection_rate`、`conservative_possible_wilson95`（将 active-but-invalid 按可能拒绝计入）；unconditional 仍除全部计划 replicates，inactive 记 `rejected=false`，conditional-on-active/evaluable 分列。
6. **未来重抽 do 流隔离**：`_verify_seed_grid` 保留 kind=14 作为未来 resampled-do stream 并检查与已用 kind=11/12/13 无碰撞；v3 未实现重抽 do 轨迹，M4b/M4c 仍固定 `inter_obs`（conditional-on-fixed-do），不把结果外推为无条件随机干预。
7. **测试**：新增 `tests/unit/test_ax_math_00_24_r30_pilot_v2.py` 三项：
   - 一个 base gate inactive + 其余 active 的 monkeypatch 测试，验证 inactive base 下 M4b/M4c 仍各生成 `len(PILOT_SEEDS)*n_mc` 条记录、M4a 只对 active base 生成、计数与 `n_total` 一致、target scope 正名；
   - `_reject_summary` 手算反例：`n_total=3, n_active=2, n_evaluable=1, n_invalid=1, n_rejected=1, conservative_possible=2`；
   - 种子网格与 kind=14 保留流无碰撞。

## 3. 本轮实际执行（如实标注）

已执行且通过：
```bash
python -m py_compile experiments/ax_math_00_24_r30_pilot_v2.py experiments/ax_math_00_24_r30_pilot.py
python -m pytest tests/unit/test_ax_math_00_24_r30_pilot_v2.py -q
# 3 passed in 2.55s
python experiments/ax_math_00_24_r30_pilot.py --dry-run
python experiments/ax_math_00_24_r30_pilot_v2.py --dry-run
# 两入口输出 seed_grid_check: n_keys=19200,n_unique=19200,n_collisions=0,
# reserved_kind14_keys=6400,reserved_kind14_collisions=0; pilot_overlap=[]
```

**未执行**：`--run-pilot`、任何 pilot 种子采样、calibration、validation-dev、holdout、功效集、blind；未在 4090 运行新脚本或新统计；未修改 v1.2 冻结协议/阈值。

## 4. 仍待 GPT 复核/裁定

- M4b/M4c 计划执行与 fail-closed 计数、conservative invalid sensitivity、metric naming 是否满足第 34/35 轮要求。
- 是否允许批准后先跑 N0/N2 smoke（`--families N0,N2 --n-mc 100` 等）；在批准前不运行。
- 若后续需要真实 v9 edge-level FWER，需另立实现按实际 selected source 与最终 `S_final` pair-channel 边计算 replicate-level any-false-edge indicator；本 pilot 不声称该结果。
