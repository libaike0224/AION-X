# AX-MATH-00.18 预注册协议：审计器 v2（IV 深滞后审计）在拓扑压力族 C1/C2/C3 上的检验

冻结时间：2026-12-27（UTC+8），先于任何 dev / holdout 种子运行。
上游：AX-MATH-00.17（门 v2 在 C3 的混杂相按需开门；C3 pooled 主臂均值 F1 0.9412 vs 旧门 v3 0.8958；第二层边界按 H17d 预注册复现）。

## 1. 目标

00.17 在 C3（L=2 二阶滞后 + 混杂）上把边界定位到**审计器/EFP 对 lag2 边的识别**：
- 混杂相主臂残余 FP：伪 lag2 交叉边 6←5、7←5（审计 do(x5) 的全回归 ΔBIC 23.6/24.0 被接受）+ 被混杂节点被动 lag2 自环 6←6、7←7；FN：真 lag2 边 7←4（do(x4) 全回归 ΔBIC −3.1 被拒，且 EFP 剪掉）。

00.18 提出**审计器 v2**并预注册四件事：
1. L=1（C1/C2）逐位不退化；
2. C3 的混杂相 P1 上，混杂诱导的伪 lag2 交叉边（6←5、7←5）被清除（残差 FP 只剩被动 lag2 自环）；
3. C3 pooled（dev+holdout）主臂三阶段平均 F1 优于 00.17 主臂，且平均总步数不超过 CTAA 的 14800；
4. **负结果预注册**：审计器 v2 仍不能把 C3 修完美（被动 lag2 自环 + 功率边界），dev 与 holdout 均存在阶段 mean F1 < 0.99 且 perfect < 分母。

## 2. 审计器 v2 定义（`aionx/primitives/adaptive_budget_v5.py`）

对每个被审计源列 j 的持续随机化干预回合 do(x_j)（x_j(t) ← ±1 i.i.d.），对每个目标 i ≠ j：

- **d = 1（lag1 行）**：保持 00.8 原审计不变 —— 全回归（全部 2D 个滞后列 + 截距）OLS 的 ΔBIC_drop ≥ AUDIT_THRESHOLD（=10）。
  依据：do(x_j) 下 s_j(t−1) 独立于 t−1 之前的全部变量（含所有滞后列与潜变量 u(t)），lag1 列不存在内生共线溢出。
- **d ≥ 2（深滞后行，仅当 L ≥ 2）**：改用 **2SLS 工具变量审计**：
  - 结构方程：`x_i(t) = Σ_{d∈lags} a_d x_i(t−d) + Σ_{d∈lags} w_d s_j(t−d) + Σ_{k∈C} c_k x_k(t−1) + b + e(t)`
  - 控制集 `C = {k : k≠i,j, S_learner[0,i,k]=1 且 s_k < ac_tau}`（当前被动窗口拟合结构里、门 v2 可疑度低于 ac_tau 的 lag1 父节点——干净中介，用来挡间接因果路径）；
  - 工具集 `Z = {s_j(t−1), …, s_j(t−3L)} ∪ C ∪ {1}`（L=2 时为 s 的 lag 1..6）；持续 do 下 s 的任意滞后与 u(t)、ε(t) 独立 → 有效工具；被混杂目标自身滞后与 u(t) 相关 → 2SLS 一致；
  - 方差：经典 2SLS 协方差 `V = σ̂² A⁻¹ (X̂ᵀX̂) A⁻¹`，`A = X̂ᵀX̂`；`t_d = ŵ_d / se(ŵ_d)`；
  - 判据：`|t_d| ≥ AUDIT_T = 3.9` 才接受边 (d,i,j)。`3.9 = sqrt(AUDIT_THRESHOLD + log 200)`（ΔBIC≈t²−log n 的等价映射，n≈200），冻结。
  - 退化输入（样本不足/数值奇异）→ t=0（拒绝），不抛异常。

`adapt_triggered_adaptive_v5`（ABP-0.2L_g2 + 审计器 v2）：与 00.17 `adapt_triggered_adaptive_v4` 逐行相同（门 v2、条件 ii、疑点列扩张、EFP-0.1 δ=10、按源列选探针、预算 B0=2、审批阈值 10），**唯一区别**：`audit_edges` → `audit_edges_v2`。L=1 时 `audit_edges_v2` 与 `audit_edges` 逐位一致（单测 `test_audit_edges_v2_equals_v1_for_l1` 断言 S 与 log 完全相同），因此 C1/C2 与 00.17 主臂逐位相同（系统测试 `test_c1_canon101_l1_arms_identical` 断言）。

只吃学习器输出（S、残差可疑度 s、被动窗口）与干预回合，不接触真值图、潜变量或环境参数。

## 3. 环境、四臂、种子

- 环境：`aionx/envs/stress_confounded.py` 原样不变（C1 双混杂对 D=12 四阶段 / C2 循环切换 D=8 四阶段 / C3 L=2 D=8 三阶段）。
- 四臂：`NO_ADAPT`（消融）/ `STREAM_CTAA`（全节点审计 v1，B=D）/ `STREAM_ABP2_EFP_GATE2`（门 v2 + 审计器 v1 = 00.17 主臂，本里程碑对照）/ `STREAM_ABP2_EFP_GATE2_AUD2`（门 v2 + 审计器 v2，**本里程碑主臂**）。
- 常数：与 00.17 完全相同（NOISE=0.1，T_EP=200，N_WINDOW=16，N_EXTRA=8，PHASE_OFFSET=1000，MONITOR_OFFSET=3000，N_MONITOR=16，STREAM_INTER_BASE=1500，STREAM_POOL=48，α=0.02，log_threshold=0.8，B0=2，PRUNE_DELTA=10，AC_THRESHOLD=0.15，CC_THRESHOLD=0.15，AC_TAU=0.2，COV_BONUS=2，TEMP=10，AUDIT_THRESHOLD=10），另加 **AUDIT_T = 3.9**。
- 种子（全新，与 00.15/00.16/00.17 不重叠）：canon 101/201/301（设计集）；dev = 130001 + 100·i，i=0..11（130001..131101，12 个）；holdout = 140001 + 1000·i，i=0..7（140001..147001，8 个，协议冻结前从未运行）。

## 4. 假设与预注册判据

**H18a（L=1 逐位不退化）**：C1、C2 上 dev（12）与 holdout（8）所有阶段：主臂（GATE2_AUD2）与 00.17 主臂（GATE2）逐种子逐阶段记录完全相同（precision/recall/f1/fp/fn/stage/audit/picks/n_intervention 相等），且主臂全阶段 F1 = 1.0（perfect 计数 = 分母）；两臂总步数与干预回合完全相等。

**H18b（C3 P1 混杂伪 lag2 交叉边清除）**：C3 上 dev（12）与 holdout（8）所有种子的 P1：主臂最终结构 S 中不含 lag2 伪交叉边 6←5 与 7←5；且 P1 的 FP 集合 ⊆ {(1,6,6),(1,7,7)}（残余 FP 只能是两个被混杂节点的被动 lag2 自环）。

**H18c（C3 整体优于 00.17 主臂）**：C3 pooled（dev+holdout 组均值口径）：主臂三阶段平均 F1 > 00.17 主臂（GATE2）三阶段平均 F1；主臂平均总步数 ≤ 14800（= CTAA 步数）。

**H18d（剩余边界预测，负结果预注册）**：审计器 v2 仍不能把 C3 修完美 —— C3 主臂 dev 与 holdout 上均存在阶段 `mean F1 < 0.99` 且该阶段 perfect 计数 < 分母。

判据（全部通过则 `all_passed=true`）：

| 判据 | 内容 |
|---|---|
| C1 | 全量 pytest 通过（0 failed） |
| C2 | H18a 成立 |
| C3 | H18b 成立 |
| C4 | H18c 成立 |
| C5 | H18d 成立（剩余边界复现） |
| C6 | 变异审计：mutations_total = 全量项数（86 + 00.18 新增），all_caught = true，新增项全部 caught |
| C7 | 可重复（C2 canon 101/201 现场重跑逐位一致）；验收脚本写出 acceptance json 且 all_passed=true；C3 剩余边界与负结果如实写入报告 |

## 5. 预注册不做的事

不改 AC_THRESHOLD / CC_THRESHOLD / AUDIT_T / AC_TAU / B0 / PRUNE_DELTA / AUDIT_THRESHOLD；不改审计器 v2 的定义（lag1 ΔBIC、lag≥2 2SLS |t|≥3.9、控制集=干净 lag1 父节点、工具=s 的 lag 1..3L）；不在看到 dev/holdout 后加机制（如被动自环处理、功率补救）；不删种子；不看 holdout 调参；C1–C7 失败则如实记失败并写原因。

## 6. 设计探索披露（诚实记录：仅用 canon 101/201/301，dev/holdout 从未运行）

1. **问题诊断（canon 101 C3 P1，do 回合 200 步）**：
   - 旧审计（全回归 ΔBIC）：do(x5)→6：lag1 Δ=64.0（真）lag2 Δ=23.6（伪，被接受）；do(x5)→7：64.3 / 24.0（伪）；do(x4)→7：lag2 Δ=−3.1（真边被拒）；do(x7)→6：−0.9 / −5.3。
   - 系数诊断：目标 6 在 do(x5) 上对 [x6(t−1), x6(t−2), s(t−1), s(t−2)] 做 OLS 得 a1=1.274（真 0.5，被 u 上偏）、s(t−2) 系数 −0.319（偏差溢出到外生列）；do(x4)→7 得 a1=1.255、s(t−2)=0.403（上偏）。
   - 2SLS（工具 s lag 1..6，控制=自身滞后）：do(x5)→6：w1=0.363(t=4.4)、w2=−0.229(t=−1.0)；do(x5)→7：0.366(4.2)/−0.233(−1.0)；do(x4)→7：−0.003 / 0.399(t=6.6)。
2. **设计变体比较（canon 101 C3 三阶段，仅 lag2 网格）**：
   - 无干净中介控制（own lags=(1,2)，z=1..6）：tp=12 fp=5 fn=0；5 个 FP 全是经干净中介的间接因果路径（(1,3,2) 三阶段各一次，(2,4,2)/(3,7,2) 在 P2）。
   - 控制=被动结构 S[0,i,k]=1 且干净的 lag1 父节点（本方案）：tp=11 fp=0 fn=1（P3 (4,6) t=3.6 边界）；z=1..8 时 tp=12 fp=1 fn=0（(3,7,2) t=4.1 边界）。
   - 控制=全部干净节点 lag1：tp=10 fp=2 fn=2（工具变弱）。
   - 结论：选「own lags = lags（L=2 时 (1,2)）+ 干净 lag1 父节点控制 + z=1..3L（1..6）+ |t|≥3.9」。这是 canon 三阶段上的折中，不是从 dev/holdout 调出来的。
3. **阈值**：AUDIT_T = sqrt(10 + log 200) = 3.91 → 取 3.9（与 ΔBIC_drop=10 的等价映射），未用 canon 结果反推。
4. **canon 三种子端到端（门 v2 + 审计器 v2 vs 00.17 主臂）**：
   - C1：全阶段 1.0，两臂逐字段相同；C2：全阶段 1.0，两臂逐字段相同。
   - C3 P1：101 0.9500（fp=2 自环, fn=0）vs 0.8780（fp=4, fn=1）；201 0.9231（fp=2, fn=1[(1,7,4)]，round1 直接认证、未扩张审计列 4）vs 0.8780；301 0.9744（fp=1, fn=0）vs 0.9000。
   - C3 P2：1.0 三种子（被动）。
   - C3 P3：101 0.9231（fp=2 自环, fn=1[(1,6,4)]，IV |t|≈3.64<3.9）、201 0.9231、301 0.9474 —— 与 00.17 主臂相同（P3 上两臂结果一致）。
   - 残余边界（预注册为 H18d 的负结果来源）：① 被混杂节点被动 lag2 自环 6←6、7←7（自环不由 do(x_j) 审计，任何 j≠i 的干预都测不到，00.17 已记）；② 功效边界：0.25 权重的真 lag2 边在 1 条 200 步干预 + 潜变量噪声（sd≈1.2）下 2SLS 的 se≈0.07，|t| 常落在 3.0–3.9 之间（P3 6←4 t=3.64）。
5. 00.18 不在本轮处理被动自环与功效问题；留作 00.19 入口。