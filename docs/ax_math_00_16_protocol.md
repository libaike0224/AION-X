# AX-MATH-00.16 预注册协议：拓扑压力测试（ABP-0.2L + EFP-0.1 搬进压力族）

冻结时间：2026-12-27（UTC+8），先于任何 dev / holdout 种子运行。
上游：AX-MATH-00.15（ABP-0.2 + EFP-0.1，在「单混杂对 / D=8 / L=1 / 3 阶段」切换基准上 dev 26/26×3、holdout 12/12×3 全完美）。

## 1. 目标

把 00.15 的主臂**原样**（只把「父边存在 / 未审计入边」的判断从 `S[0,i,j]` 泛化为「任意滞后 d 上存在 `S[d,i,j]`」，L=1 时与 v2 逐字段等价）搬进三个拓扑压力配置，回答：**机制在哪里失效、边界在哪个轴**。

## 2. 压力族（`aionx/envs/stress_confounded.py`）

生成器动力学：`x(t) = Σ_{d=1..L} A_d x(t−d) + Lmat·u(t) + ε(t)`，`ε~N(0,0.1²)`，潜变量 `u_p(t)=0.8u_p(t−1)+η_p(t)`，不可观测；混杂对 `(a,b)` 各配一个独立潜变量，载荷 ρ 同时加在两个汇节点上；所有图 DAG 且伴随矩阵谱半径 = 0.5（已断言）。自环 0.5（仅 lag1），交叉边 0.40（lag1），L=2 交叉边 0.25（仅 lag2）。干预：`do(x_node(t) ← ±1)` 持续整段。

| 配置 | 压力轴 | D | lags | 混杂对 | 阶段 |
|---|---|---|---|---|---|
| C1 | 多混杂对 + 大 D + 长链 | 12 | (1,) | (6,7) 与 (10,11) | P1(ρ=.7) → P2(0) → P3(.7) → P4(0)，结构各异 |
| C2 | 循环切换（回到旧拓扑） | 8 | (1,) | (6,7) | P1(G1,ρ=.7) → P2(G2,0) → P3(G3,.7) → P4(G1,0) |
| C3 | 滞后维度（二阶） | 8 | (1,2) | (6,7) | P1(ρ=.7) → P2(0) → P3(.7)；lag1 交叉 0.40 + lag2 交叉 0.25 |

## 3. 四条臂（同一常数；不加新阈值）

- `NO_ADAPT`：结构停在 STREAM_CTAA 的 P1 结果（消融对照）；
- `STREAM_CTAA`：OCD-0.1 流式切换 + `adapt_triggered_budget(B=D, all_nodes_selector)`；
- `STREAM_RCS_B2`：OCD-0.1 流式切换 + `adapt_triggered_budget(B=2, selector=None)`；
- `STREAM_ABP2_EFP`：OCD-0.1 流式切换 + `adapt_triggered_adaptive_v3`（ABP-0.2L，含 EFP-0.1，δ=10；**本里程碑主臂**）。

常数（冻结，与 00.15 相同）：NOISE=0.1，T_EP=200 步，N_WINDOW=16 回合，N_EXTRA=8，PHASE_OFFSET=1000，MONITOR_OFFSET=3000，N_MONITOR=16，STREAM_INTER_BASE=1500，STREAM_POOL=48 回合，α=0.02，log_threshold=0.8，B0=2，PRUNE_DELTA=10，AC_THRESHOLD=0.15，AC_TAU=0.2，COV_BONUS=2，TEMP=10，AUDIT_THRESHOLD=10。

## 4. 种子（冻结）

- canon（设计集，已用于设计校准）：101, 201, 301；
- dev（正式，全新）：90001 + 100·i，i=0..11（12 个：90001..91101）；
- holdout（正式，协议冻结前从未运行）：92001 + 1000·i，i=0..7（8 个：92001..99001）。

每个（配置 × 种子）跑 4 条臂，评三/四阶段：F1（fp/fn）、stage、picks、n_intervention、n_pruned、max_ac、检测步、post_switch_steps、监测段虚警与 max|z|、预算账本 total_steps / intervention_episodes。

## 5. 假设与预注册判据

**H16a（主臂在 C1/C2 仍完美）**：主臂 STREAM_ABP2_EFP 在 C1、C2 的 dev（12）与 holdout（8）上**所有阶段** F1 = 1.0（fp=0 且 fn=0），perfect 计数 = 分母。

**H16b（C3 = 滞后维度的门失效边界）**：C3 上（canon/dev/holdout）所有流式臂所有阶段的 `max_ac < 0.15`、`n_intervention = 0`（残差自相关门在 L=2 下永远关闭，适应性退化为纯被动）；C3 主臂平均 F1 < 1.0。

**H16c（相对基线省预算）**：在 C1+C2 的 dev 与 holdout 上，主臂平均总步数 < STREAM_CTAA 平均总步数，平均干预回合 < STREAM_CTAA 平均干预回合，且平均 F1 ≥ NO_ADAPT 与 STREAM_RCS_B2。

判据（全部通过则验收 `all_passed=true`）：

| 判据 | 内容 |
|---|---|
| C1 | 全量 pytest 通过（0 failed） |
| C2 | H16a 成立 |
| C3 | H16b 成立（边界复现：max_ac、n_intervention、C3 主臂 mean F1<1） |
| C4 | H16c 成立 |
| C5 | 压力环境确实需要适配：NO_ADAPT 在 C1、C2 的 dev+holdout 上至少各有一个阶段 mean F1 < 1.0；STREAM_CTAA 在 C1+C2 的 dev+holdout 上所有阶段 mean F1 = 1.0（全审计上界） |
| C6 | 变异审计：`runs/audit_mutation_report.json` 中 mutations_total = 全量项数（68 + 00.16 新增），all_caught = true |
| C7 | 验收脚本写出 `runs/ax_math_00_16_acceptance.json` 且 all_passed = true；C3 负结果与边界如实写入报告局限段 |

## 6. 设计探索披露（诚实记录：仅用 canon 101/201/301，dev/holdout 从未运行）

1. **C3 的 lag 感知损失**：00.11 的 `one_step_losses` 硬编码 `pred[1:]`（lag=1）；L=2 时 `pred[1]` 为 NaN → 检测器 `calibrate` 抛错。修复：00.16 实验脚本内实现滞后感知 `_one_step_losses / _baseline_losses / _scan_detection / _scan_monitor`（只统计 t ≥ max(lags)），单元测试断言 L=1 时与 00.11 逐位相同、L=2 时有限。这是实现口径修复，不改任何阈值。
2. **C2 的 P4 设计**：原型设计 P4 = 回到 G1 且 ρ=0.7；canon 101/201/301 上 OCD-0.1 在 48 回合池内**检测不到**（两段都混杂 → 一步预测损失分布接近）；且原脚本对「未检测阶段」无账本记账会 KeyError。处理：实验脚本补上「未检测阶段：ledger 记 0、沿用旧结构对真值评估、used='none'、detected=false」；C2 的 P4 改为「回到 G1 且 ρ=0」。**「混杂开→混杂开的同尺度回切检测不到」记为 OCD-0.1 的已知边界，写入报告局限段。**
3. **C3 的门失效**：canon 101 上同批数据 L=1 拟合 ac[6,7]=0.36 ≥ 0.15，L=2 拟合 ac[6,7]=0.01 < 0.15（滞后2列吸收了潜变量持续性）。不修改 AC_THRESHOLD，不为此加新门；把该现象作为 **H16b 预注册预测**，由正式 dev+holdout 复现检验。

## 7. 预注册不做的事

不改任何阈值、不换指标、不删种子、不看 holdout 调参；C1–C7 失败则如实记失败并把原因写入报告；所有数字由 `experiments/ax_math_00_16_topology_stress.py` 当场真跑落盘 `runs/ax_math_00_16_results.json`。