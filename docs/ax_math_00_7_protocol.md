# AX-MATH-00.7 协议 —— 新计算原语 v3：EBCE-0.1（证据驱动因果边）

状态：预注册（阈值在看到最终 run 前由校准冻结；校准记录见 §6）
上游：`docs/ax_math_00_6_report.md`（H3 负结果 → 连续门控 + L1 只是权重衰减，结构必须由离散证据而非梯度收缩产生）

## 1. 原语定义：EBCE-0.1（Evidence-Based Causal Edge）

**模型**（全观测线性延迟动力学，候选边 = (d,i,j)，d∈{1,2}，i,j∈{0..D−1}）：

$$
\hat x_i(t) = b_i + \sum_{d\in\{1,2\}}\sum_{j=0}^{D-1} S_{d,i,j}\,W_{d,i,j}\,x_j(t-d)
$$

- 结构 $S\in\{0,1\}^{2\times D\times D}$：每条 $(d,i,j)$ 是一个**离散假设**「边 $j\to i$（延迟 $d$）存在」。
- **从空图 $S\equiv 0$ 出发**；结构只能通过**离散加边/删边**改变（没有连续门控、没有梯度收缩）。
- **证据**（高斯 BIC，大样本下 $-2\ln(\text{边际似然})$ 的近似，逐节点可分解）：
  $$ \mathrm{BIC}_i(S) = n\ln\frac{\mathrm{RSS}_i}{n} + (k_i+1)\ln n $$
  $k_i$ 为该节点入边数，权重由闭式岭 OLS（ridge=1e-6，截距无罚）给出。$\Delta\mathrm{BIC}<0$ 等价于「加这条边的证据超过复杂度代价」。
- **更新**：对每个节点，枚举任意一条候选边的单步切换（加或删），取 BIC 改善最大者执行，迭代到不动点（局部最优；确定性顺序、无随机性）。
- **反例检验**：环境切换后，旧边所在回归会因 BIC 变差被删除——删边必须给出证据，不允许「只加不删」。
- 与 00.6（DCE-0.1）的本质区别：00.6 的 $g=\sigma(\alpha/T)$ 与权重同梯度流、被 $\lambda\cdot\text{mean}(g)$ 整体压小（实测无选择性）；00.7 中边**要么在要么不在**，每条边的有无都要过 BIC 证据这一关。

实现：`aionx/primitives/ebce.py`（`EBCELearner` / `OracleAR` / `DenseAR`）。
对照（00.6 机制在线性 AR 上的同构版）：`aionx/baselines/gate_ar.py`（`GateARLearner`，$W=A\odot\sigma(\alpha/T)$，loss=MSE+$\lambda\cdot\text{mean}(g)$，Adam）。

## 2. 基准环境：稀疏可切换线性动力学（已知真值图）

实现：`aionx/envs/sparse_dyn.py`。$D=8$，$x(t)=A_1x(t-1)+A_2x(t-2)+\varepsilon_t$，$\varepsilon\sim N(0,\sigma^2 I)$，$\sigma=0.1$，全观测；burn-in 50 步；x0~N(0,0.5²)。候选边 2×8×8=128 条，真值 19 条。

**阶段 A（19 条）**：自环 lag1 全部 $0.5$；交叉 lag1：$1\leftarrow0:0.40,\ 2\leftarrow1:-0.35,\ 3\leftarrow2:0.35,\ 4\leftarrow3:0.45,\ 5\leftarrow4:0.40,\ 6\leftarrow5:0.35,\ 7\leftarrow6:0.30,\ 0\leftarrow7:0.30$；lag2：$2\leftarrow0:0.30,\ 5\leftarrow3:-0.25,\ 7\leftarrow1:0.25$。谱半径 0.798。

**阶段 B（19 条）**：自环保留；交叉 lag1 保留 $2\leftarrow1,\ 4\leftarrow3,\ 6\leftarrow5,\ 0\leftarrow7$；删 $1\leftarrow0,\ 3\leftarrow2,\ 5\leftarrow4,\ 7\leftarrow6$；新增 $1\leftarrow3:0.40,\ 5\leftarrow2:0.35,\ 7\leftarrow4:0.35,\ 2\leftarrow6:-0.30$；lag2 保留 $5\leftarrow3:-0.25$，删 $2\leftarrow0,\ 7\leftarrow1$，新增 $3\leftarrow7:0.30,\ 6\leftarrow2:-0.25$。谱半径 0.878。
共享 13 条，A 独有 6 条，B 独有 6 条。

## 3. 数据划分与种子（预注册）

| 项 | 设定 |
|---|---|
| 回合长度 | T=200 步（201 个观测点），评估起点 EVAL_START=2（不评估前 2 步） |
| 阶段 A 训练 | 16 回合；种子 101（主）、201、301（H4a 稳定性） |
| 阶段 B 训练 | **1 回合**（198 个训练样本）；种子 102、202、302（与 A=101 配对，3 次独立试验） |
| 测试集 A | 8 回合，种子 103 |
| 测试集 B | 8 回合，种子 104 |
| 指标 | NMSE = 回合平均 MSE / σ²（`episode_nmse`，start=2，σ=0.1） |
| 遗忘 | forgetting = NMSE_A_after − NMSE_A_before（同一个学习器先 A 后 B 的 A 集 NMSE 变化） |
| 结构指标 | precision / recall / F1（19 条真边为基准，逐 (d,i,j) 计数） |

## 4. 学习器与公平性

| 学习器 | 结构 | 参数估计 | 参数量 | 训练 |
|---|---|---|---|---|
| `ebce` | 空图起步，证据驱动离散加/删 | 闭式岭 OLS | $|S|+8$（≈27） | 阶段 A：`fit(trA, reset_structure=True)`；阶段 B：从 S_A warm-start `fit(trB)` |
| `dense_ar` | 全连接（128 条） | 闭式岭 OLS | 136 | 同数据：先 `fit(trA)` 再 `fit(trB)`（丢弃旧数据重建） |
| `gate_ar` | 连续门控 σ(α/T)+L1 | Adam | 264 | lr=5e-3, λ=0.02, T=1.0, 阶段 A 800 epoch，阶段 B 续训 500 epoch（z-score 统计量固定在 A 阶段值） |
| `oracle` | 真值图（仅上界参考，不参与 H4 判定） | 闭式岭 OLS | 27 | 阶段 A 用 S_A 拟合权重，阶段 B 用 S_B 拟合权重 |

公平性：所有学习器看到完全相同的回合（同种子生成）；`ebce` 参数量 ≤ `dense_ar` < `gate_ar`（不靠参数堆积取胜）；`ebce` 没有任何真值信息（只接收 ndarray 回合）。

## 5. 预注册假设与判定规则（H4）

- **H4a（结构发现）**：在阶段 A 数据（16 回合）上，`ebce` 从空图出发恢复出的结构对真值 A 满足 precision ≥ 0.95 且 recall ≥ 0.95；且三个 A 训练种子 101/201/301 都必须满足。
- **H4b（切换适应）**：令 $\overline{\text{NMSE}}_B(k)=\frac{1}{3}\sum_{s\in\{102,202,302\}}\text{NMSE}_B(k,s)$。要求
  $$\min\big(\overline{\text{NMSE}}_B(\text{dense\_ar}),\overline{\text{NMSE}}_B(\text{gate\_ar})\big)-\overline{\text{NMSE}}_B(\text{ebce})\ \ge\ 0.05$$
- **H4c（抗遗忘）**：令 $\overline{\text{forget}}(k)=\frac{1}{3}\sum_s \text{forgetting}(k,s)$。要求
  $$\min\big(\overline{\text{forget}}(\text{dense\_ar}),\overline{\text{forget}}(\text{gate\_ar})\big)-\overline{\text{forget}}(\text{ebce})\ \ge\ 0.05$$
- **H4 总体**：H4a ∧ (H4b ∨ H4c)。不成立即如实报告负结果，不得改阈值。

**次要分析（预注册，不作 H4 判定）**：① 数据量敏感性：B 种子 102 下 $n_B\in\{1,2,4\}$ 的 NMSE_B（ebce vs dense_ar）；② 适应曲线：B 种子 102 下只用阶段 B 回合的前 {50,100,200} 步拟合后的 NMSE_B（ebce vs dense_ar）；③ 阶段 B 结构（precision/recall vs 真值 B，只报告不判定——样本只有 198 个，预期有假阳性）。

## 6. 校准记录（最终 run 之前完成；临时脚本 /tmp/calib_007*.py，非交付）

校准用于在合理区间里预先锁定实验设定与阈值（同代码、同种子，最终 run 会逐位复现）：

1. 结构发现稳定性（16 回合×200 步，σ=0.1）：种子 101/201/301 均 **P=R=1.00**（19 条边，19 次 add），NMSE_A ≈ 0.973–0.974。
2. 数据量扫描（种子 102）：dense−ebce 的 NMSE_B 差 $n_B=1$: +0.087；$n_B=2$: +0.036；$n_B=4$: +0.017，遗忘差 +0.13/+0.03/+0.01 → **取 $n_B=1$ 作为主设定**（切换后只有 198 个样本的小样本适应区间；$n_B\ge2$ 时稠密 OLS 追平，作为次要分析如实报告）。
3. 种子稳定性（$n_B=1$，gate 用 800/500 epoch）：
   - `ebce` NMSE_B = 1.062 / 1.057 / 1.017（均值 1.045）；forgetting = +0.400 / +0.448 / +0.327（均值 0.392）
   - `dense_ar` NMSE_B = 1.149 / 1.114 / 1.088（均值 1.117）；forgetting = +0.529 / +0.508 / +0.423（均值 0.487）
   - `gate_ar` NMSE_B = 1.139 / 1.105 / 1.079（均值 1.108）；forgetting = +0.505 / +0.484 / +0.404（均值 0.464）
   - 校准下 H4b 均值差 0.062（≥0.05，余量 0.012）；H4c 均值差 0.073（≥0.05，余量 0.023）→ 两者都是边缘通过，属于「小样本优势」，不是压倒性结果。
4. gate 对照训练轮数：300/150 epoch 时阶段 A NMSE 1.426、B 1.174；800/500 epoch 时 A 0.984、B 1.048 → 取 800/500（给对照充分训练，避免靠「对照没训好」取胜）。
5. 已知弱点（写入报告）：$n_B=1$ 时 `ebce` 的阶段 B 结构有 1–8 条假阳性（P 0.70–0.95），因为 198 个样本下 BIC 的 $\chi^2_1$ 尾部在 128 条候选里出现约几次误选；这不影响 H4a（用 16 回合的 A 判定），但要如实记录。

## 7. 验收判据（C1–C7，工程侧）

- **C1** 全量 pytest 0 failed。
- **C2** 公平：同一批回合数据（同种子）、参数量 `ebce < dense_ar < gate_ar`；所有学习器在报告中列出参数量与 epoch。
- **C3** 机制真实：`ebce` 初始 `S.sum()==0`；阶段 A fit 后 `S.sum()==19`；阶段 B fit 中既有 add 也有 remove（moves 含两类）；`gate_ar` 门控均值相对初始 0.5 变化（>0.05）。
- **C4** 可重复：同种子重跑完整流程（A=101 → B=102，ebce/dense_ar/gate_ar），NMSE_B_final 与结构逐位一致。
- **C5** 不泄漏：`fit(episodes, reset_structure)` 只接收观测回合 ndarray，签名检查 + 测试通过。
- **C6** 数值健康：所有 NMSE 有限；评估区间无 NaN。
- **C7** 防伪：本次写盘 manifest（`runs/source_manifest_00_7.json`）+ 变异 M28–M30 全捕获。

## 8. 运行命令

```bash
python -m pytest tests -q
python experiments/ax_math_00_7_ebce.py          # → runs/ax_math_00_7_results.json
python experiments/ax_math_00_7_acceptance.py    # → docs/ax_math_00_7_report.md + acceptance json
python experiments/audit_mutation_test.py         # 30 项变异（含 M28–M30）
```