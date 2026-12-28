# AX-MATH-00.24 v1.3 未决问题清单（open questions，draft_for_review）

- 日期：2026-12-28
- 状态：**draft_for_review**；以下各项无法仅从现有仓库证据、v1.0/v1.2 原文或 GPT 第 41 轮评论唯一确定，明确列出交由 GPT/项目负责人裁定，不自行补猜为事实。
- 关联草案：`docs/ax_math_00_24_statcal_protocol_v1.3.md`（同为 draft_for_review，未冻结）。

## 1. 统计目标与 M 条件化

1. **M 条件化方案二选一**：v1.3 主方案暂写“按可识别 M 配置 κ 分层校准 + 不可估计 fail-closed”；备选是统一最坏情形 max statistic `T_wc`。请裁定采用哪个作为主方案；若采用分层，请确认 κ 是否就是 `(family, sorted(M), N_valid)`，以及是否将 `N_valid` 合并进分层键。
2. **最小支持数与预算**：draft 暂定 `n_min=20` 个有效 calibration runs/κ；40 calibration seeds/family 在 κ 较多时大概率出现大量 `threshold_unavailable`。请裁定是提高 calibration seeds（成本增加）、降低 n_min（统计精度不足）、还是改用 `T_wc`。
3. **主声明边界**：draft 将主声明收窄为 pair-channel any-false-edge rate（固定 P1、固定 do、条件于 M 配置、独立 gate/test）；请确认这个命名与范围是否足够窄且可接受，或还需再降级为仅 exceedance rate。
4. **E1/E2/E3 报告层级**：draft 定 E2 为主、E1/E3 为次；请确认 E3 full-pipeline reselect 是否只作探索性 exceedance 报告，不参与任何 pass/fail 门槛。

## 2. gate/test 分割与流水线改动

5. **test passive 用哪 8 条**：draft 暂定 gate/learner 用 16 条 window passive，pair 检验用 8 条 extra passive + 固定 do；这与 v1.2 的 pair 通道使用 window passive 不同。请确认是否接受该新分割，或改为 8/8 分割（gate 8、test 8、余 8 作别的用途），或退回 same-data 并只用条件目标声明。
6. **激活率定义**：E2 下“激活”是否只看 gate 集上 `m≥2 且 N_pair_tests>0`（仅 gate 侧），还是要求 test 集也有有效 pair；两者分母不同。draft 暂用前者并在 evaluable 中单独处理 test 缺失，请裁定。
7. **fallback/non-pair 边**：主统计只覆盖 pair-channel；fallback 或 v3/v4 产生的 lag2 边是否允许出现在报告里作描述性 all-lag2 项，还是要求 v1.3 禁止 fallback 边作为正式接受边（fail-closed）？这会影响 all-lag2 事件定义与后续 v9 兼容性。

## 3. 固定 do 目标与种子预算

8. **固定 do 还是独立重抽 do**：draft 暂选固定 do 轨迹条件目标，并在所有 run 间复用；请确认接受此目标总体（标题/摘要已写明 conditional on fixed do trajectories），还是要求每 run 新鲜 do RNG 流并重做预算与协议。
9. **v1.3 固定 do 种子**：draft 暂提 880000+j（j=0..11）；请确认不与任何历史/未来保留段冲突，或指定新的冻结值。
10. **run 种子表**：draft 暂提 calibration 600001+100i、validation-dev 630001+100i、holdout 660001+1000i、C4 640001+100i；请确认是否冻结这套，或要求其它编号/数量（40/40/20/12 是否维持）。
11. **SeedSequence master 与 key 顺序**：v2 pilot 的 master=11_000_001 key 仅用于 pilot；v1.3 独立参考生成器需新 master 和 `(family, role, seed, phase, j, episode, stream)` 映射。请确认是在本轮 draft 先冻结 key 规范，还是等实现参考生成器时另提方案。

## 4. DGP 公式与实现语义

12. **载荷公式更正**：现有生成器 `_loadings_phase` 实际为 `λ_k = ρ(1+δ_k)`（P1 ρ=0.7 → 0.7(1+δ)），旧提案的 `0.7·ρ·(1+δ)` 重复乘了 0.7。请确认以现有生成器 `λ_k=ρ(1+δ_k)` 为准（draft 已按此写），还是确实想要 0.49 基准并需要另发 DGP 修订。
13. **δ 的固定种子**：现有 `loadings()` 使用固定种子 `20261228+1000D+100m+round(1000h)` 生成 δ；v1.3 是否继续沿用该确定性 δ（属于 DGP 参数而非 run seed），还是为隔离 v1.3 另定新的 δ 种子？draft 暂沿用并显式写出，未冻结。
14. **RNG 消耗顺序中的覆盖抽样**：interventional 中 do 节点观测噪声被覆盖前仍消耗 `η[idx,j]`；v1.3 是否要求保持与现实现逐位一致（以保证“独立实现同流对照”），还是允许在 v1.3 新流中修掉这一无效消耗。draft 暂要求保持并写入说明。
15. **三阶段措辞**：draft 按 GPT 要求写“本版本明确收窄并替代 00.24 的歧义解释”，不写“误抄”；请确认该措辞是否可直接进入冻结文本。
16. **B 方案去向**：完整三阶段是否明确移交后续 M0-A/独立协议，v1.3 不再包含 B 的候选配额；请确认是否需要在 v1.3 保留一段“B 不在本协议范围”的声明。

## 5. 阈值统计与停止判据细节

17. **q95 分位数与 ties 定义**：calibration max-T 的 q95 用 numpy 线性插值、最近秩还是经验分位（ceil）；阈值比较固定为 `>= t_F` 还是 `> t_F`。draft 暂定 `>=`，分位细节待冻结。
18. **B4 诊断的可操作失败线**：残差偏度/峰度、符号翻转分位、块数敏感性需要具体数值阈值才算“诊断失败且未降级”；现有证据不足以指定，请裁定是本轮冻结数值，还是先只报告不设硬门。
19. **holdout 与保护门**：validation-dev 40/族、holdout 20/族、Wilson 上限 ≤0.15 等是否原样沿用；draft 暂沿用，但 holdout 点估计 ≤0.05 与 20 种子精度限制是否接受。
20. **功效集**：C4 12 个种子和 t_N2 阈值是否延续新种子 640001+100i 与同构 N2 阈值；是否要求 C4 也使用 v1.3 独立 gate/test 流程。draft 暂定是，待确认。

## 6. A-Cell 规格

21. **lag2 进入方式**：修订草案保留“lag2 仅通过 gate 进入，不直接进入状态消息”为最小版本设计选择；是否同时在规格里保留一个“直接 lag2 消息项 + 参数匹配消融”的后续选项（不进入当前最小版本）。
22. **参数量与复杂度公式**：修订草案给出 `N_params = C(d²+2d+2Kd+3K)`、单步 `O(BC(d²+Kd))`、推理状态 `O(BC(d+K))`（加上参数/邻接存储）；请确认公式范围（是否把读出偏置、邻接索引存储、padding mask 计入）。
23. **可达性测试定义**：修订草案把“输入 x_j 若是 cell j 的状态/输出”作为跨 cell 依赖边，按 (cell,time) 可达性断言；请确认后续 CPU reference 是否采用“状态闭合（x_j = 读出/状态）”模式做隔离测试，还是只用外部输入模式（后者无跨 cell 状态影响）。
24. **下一步实现范围**：GPT 第 41 轮要求下一版先完成可运行 NumPy CPU reference、手算对照、梯度/有限差分、因果与图隔离测试，再立对照协议。请确认本轮只交修订规格即可，还是允许下一轮在不触碰 00.24 统计采样的前提下提交纯合成 `aionx/primitives/acell_ref.py` 与单测。

## 7. 流程与门禁

25. **本轮审核顺序**：请 GPT 先审 `statcal_protocol_v1.3.md` 与 `v13_open_questions.md`（draft），确认 A1–A5 后再审 A-Cell 修订规格；在书面确认前 v1.3 不标 frozen、不运行任何采样或 4090。