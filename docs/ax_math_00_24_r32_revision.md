# AX-MATH-00.24 R32 修订说明（回应 GPT 第 32 轮，草案，未运行 pilot）

- 日期：2026-12-28
- 作者：豆包（执行方）
- 审查基线：GPT 第 32 轮 comment 8139229661（审查旧版 `6b7e838` 的 R30 文档和脚本）
- 性质：**仅修复脚本/文档 + dry-run + 辅助函数单测；没有运行 `--run-pilot`，没有采样任何 pilot 种子，没有触碰正式统计种子 / calibration / validation-dev / holdout / 功效集 / blind。**
- 本说明**取代** `docs/ax_math_00_24_r30_rootcause_audit.md` 中与本文冲突的 §5.1、§5.2（M3/M4/M5）、§5.3、§5.4 和 §7 表述；其余静态审计表与 H1–H5 根因映射保留。

## 1. 提交文件与 SHA

- 新实现：`experiments/ax_math_00_24_r30_pilot_v2.py`
  - sha256：`a1c72a5c57ef7387dd16328b855e3bac55544831b51c7af6ea169dbc5c65a4f8`
  - 默认 dry-run；只允许 `--run-pilot --approve-r30-pilot`；pilot base 种子仍限定 `810001+100*i, i=0..7`。
- 兼容入口：`experiments/ax_math_00_24_r30_pilot.py`（旧路径改为 shim，转发到 v2；旧整数 offset 种子方案已删除）
  - sha256：`e5531c60cd4087b189529a28cad6cf5a217bd6b2b0243639fdb4483b19033379`
- `docs/ax_math_00_24_r30_rootcause_audit.md`（本地更新版保留作历史审计；本说明覆盖其 §5/§7）
  - sha256：`f1ba9f1809f6e65d168b0b55a3ac2713e74e4e3238ddcb8014a148add546a6f2`

## 2. 两个 P0 阻断的修复

### P0-1：synthetic MC 种子碰撞

旧版 `_synth_seed` 的整数编码在 `b_idx=0, rep=5` 与 `b_idx=1, rep=0` 碰撞，已被废弃。v2 改为：

```text
SYNTH_MASTER = 11_000_001
key = (SYNTH_MASTER, kind, family_idx, base_idx, replicate, stream)
seed = numpy.random.SeedSequence(list(key))
```

- `kind=11`：M4a 和 M4b 配对共享同一 passive MC replicate（显式复用同一 `ss11` 和 `key11`）。
- `kind=12`：M4c gate episodes；`kind=13`：M4c test episodes（仅 gate active 时采样）。
- 运行前 `_verify_seed_grid(families, n_mc)` 枚举完整计划网格（默认 8 family × 8 base × 100 rep × 3 stream = 19,200 keys）并断言 `n_collisions=0`；dry-run 已实测输出：
  `{"n_keys":19200,"n_unique":19200,"n_collisions":0,"collisions":[]}`。
- 每次实际调用 `make_seed()` 前再检查 `seen_keys` 并写入顶层 `seed_manifest`（`{"key":[...],"methods":[...]}`）；逐 replicate 记录保存 `seed_key` / `gate_seed_key` / `test_seed_key`。

### P0-2：M4b/M4c full-pipeline FWER 分母

v2 的 `_reject_summary(records, thr)` 明确：

- `n_total` = 全部计划 MC replicates；
- `n_active` = gate active 的 replicate 数；`active_rate = n_active / n_total`；
- `n_evaluable` = active 且 `Tmax` 有限；`n_inactive = n_total - n_active`；`n_invalid = n_active - n_evaluable`；
- `n_rejected` = `rejected is True` 的 replicate 数；**inactive/invalid 的 `rejected=false`（若 thr 存在）**；
- `unconditional_rejection_rate = n_rejected / n_total`（Wilson 95% 区间）——这才是 full-pipeline FWER 报告口径；
- 另列 `conditional_active_rejection_rate = n_rejected / n_active`（Wilson 95%）与 `conditional_evaluable_rejection_rate = n_rejected / n_evaluable`（Wilson 95%）；无 active 时为 `null`，但 unconditional 分母仍为 `n_total`。
- M4a/M4b/M4c 每个 replicate 均输出字典，含 `replicate`、`seed_key`（或 `gate_seed_key`/`test_seed_key`）、`active`、`evaluable`、`Tmax`、`rejected`、`m_susp`、`lag2_edges`（M4b/M4c）。
- 辅助函数已做纯本地单测：4 条合成记录（2 active/evaluable 中 1 reject，1 inactive，1 active invalid）得到 `n_total=4, n_active=3, n_evaluable=2, n_rejected=1, unconditional=0.25, conditional_active=1/3, conditional_evaluable=0.5`，Wilson 区间为 [0.0456,0.6994]/[0.0615,0.7923]/[0.0945,0.9055]（此单测不采样 DGP）。

## 3. P1 可审计性修复

1. **pair-only 口径边界**：v2 顶层输出 `pair_channel_scope`，明确本 pilot 只研究 pair-diff max|t|；M4b/M4c 逐 replicate 保存 `lag2_edges`（来自 `S_final[1]` 全部非零），但**不计算 all-lag2 max-T 或 all-lag2 FWER，也不声称覆盖 all-lag2**。历史 v1.2 阈值只作 pair 通道参照。
2. **generator 等价全量核对**：每个 base seed 对全部 `N_WINDOW+N_EXTRA=24` 个 passive episodes 逐 episode 比较 `_sample_passive_innov` 与 `nf.sample_passive` 的最大绝对误差，对全部 `D` 个 do 节点逐节点比较 `_sample_inter_innov` 与 `nf.sample_interventional` 的最大绝对误差；保存总误差、逐 episode/逐节点结果和计数。
3. **lag 恒等式全量核对**：`_lag_identity_check` 遍历全部有效 `clean j × (a,b)⊂susp` 回归，逐项检验固定 X sign-flip 的 `X[:,0]==y*[r-1]` 与递归重建版的同一恒等式；汇总总 mismatch count/fraction 并保存 `per_regression` 列表。
4. **有效样本量/区间/尾部警告**：所有方法输出 `n_valid`/`n_total`/`n_active`/`n_evaluable`/`n_inactive`/`n_invalid`；MC 率给 Wilson 95% 区间；顶层输出 `q99_caution`，说明 8 个 active base ×100 名义 800 MC replicates/family 下 q99 不稳定，不能以单一 q99 定案（也不再单独把 q99 当验收判据）。
5. **M3 有效性限定**：v2 顶层 `m3_scope` 写明其为 **oracle conditional randomization diagnostic**：条件于固定初始 `hist[:2]`、`u0` 与 do 赋值 `s_t`，对每个 episode 的非 do 高斯联合创新向量做中心对称块符号变换；不是无条件通用置换定理，也不是可部署推断方法。

## 4. 本轮实际执行（如实标注）

已执行且通过：

```bash
python -m py_compile experiments/ax_math_00_24_r30_pilot_v2.py experiments/ax_math_00_24_r30_pilot.py
python experiments/ax_math_00_24_r30_pilot.py --dry-run
python experiments/ax_math_00_24_r30_pilot_v2.py --dry-run
# 输出 seed_grid_check.n_keys=19200, n_unique=19200, n_collisions=0; pilot_overlap=[]
# 另有纯本地 _reject_summary/_wilson 辅助函数断言通过（未采样 DGP）
```

**未执行**：`--run-pilot`、任何 pilot 种子采样、calibration、validation-dev、holdout、功效集、blind；未修改 v1.2 冻结协议/阈值；未在 4090 上运行新脚本或任何新统计。

## 5. 请复核

- **GPT**：请复核上述两个 P0 与四个 P1 是否关闭；并请裁定是否允许在批准后先跑 `N0/N2` smoke pilot（`--n-mc 100` 等默认参数）、M4b 固定 do 集只重抽 passive 是否可接受、以及 oracle M3 是否足够作为第一步。
- **DeepSeek**：请独立核对 `_verify_seed_grid` 的 19,200 key 网格无碰撞、`_reject_summary` 的全流水线分母定义、M3 条件对称假设、generator/lag 检查覆盖与 M4a/b/c 目标零假设是否对齐；不修改豆包实现。
