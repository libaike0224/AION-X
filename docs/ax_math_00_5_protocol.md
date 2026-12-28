# AX-MATH-00.5 预注册协议（原理验收：反例与混淆检验 → 是否值得继续发展）

> 本协议在 00.5 验收运行之前写定。判定规则、阈值不得在看到结果后修改。
> 数据来自 00.3/00.4 已预注册并验收的结果 + 本次新跑的反例/混淆检验。

## 1. 目的

按蓝图「新计算原理挑战赛」五问 + 分层判定，对现有两个候选组件做最终裁决，并给出明确结论：
**它们是否通过原理验收、是否值得继续发展、是否进入 M0-B。**

候选：

- **P1 = RGC-0.1**（参数–关系结构联合更新，00.3）
- **P2 = 主动实验机制**（期望信息增益驱动的干预选择，00.4）

## 2. 判定条件（每个候选都须同时满足 G1 与 G2 才算通过）

### G1 独立贡献 / 优势（已有 00.3、00.4 预注册判据）

| 候选 | 对照 | 结论（已验收） |
|---|---|---|
| P1 | joint vs frozen（同初始图、同 720 epoch） | ❌ 不通过：mean Δ = +0.0374，joint 更优 0/3 环境（H1 负结果） |
| P2 | active vs random / passive（B=30，15 runs/策略） | ✅ 通过：active acc 1.00 vs random 0.80 vs passive 0.07；p_true 0.999 vs 0.510 vs 0.032 |

### G2 混淆排除 / 反例存活（本次 00.5 新跑）

**P2 的固定对照**（其余设定与 00.4 完全一致：DT=0.2、σ=0.02、B=30、X0=(0.15,0)、5 真值 × 3 种子）：

- `always_probe`：每步固定 `do(x ← −1.0)`（非自适应、无后验，常量大振幅激励）；
- `fixed_cycle_pm`：每步交替 `do(x ← −1.0 / +1.0)`（非自适应，符号交替）。

判定规则（预注册）：

- 若 `always_probe` 的 MAP 正确率 ≥ active − 0.10 **且** p_true ≥ active − 0.10
  → 记为「优势可由更简单的固定策略解释」→ **G2 不通过**；
- 否则 → **G2 通过**（说明信息增益驱动的选择带来固定策略拿不到的优势）。

**P1 的稳健性反例搜索**（G1 已不通过，本项只用于判断"负结论是否稳健"）：

- oscillator，H=48，密度 0.25，12×60 epoch，k=4，seed ∈ {1, 2, 3}，各跑 joint 与 frozen（共 6 次训练）；
- 规则：三 seed 中 ≥2 个 Δ(=joint−frozen) > 0 → 「负结论稳健」；≥2 个 Δ < 0 → 「存在反例，H1 负结论不稳」。

## 3. 总体决策规则

- 任一候选 G1 ∧ G2 通过 → **「通过原理验收」**，可进入 M0-B 设计；
- 均未通过 → **「00.5 原理验收：没有候选通过」**；按蓝图不进入 M0-B，回到「新计算原语」重设计（并写明下一步候选方案）。

## 4. 评价指标（沿用 00.4）

MAP 正确率、p_true 均值、reached095 次数、平均达标步数、平均干预次数、用 MAP 规律预测未见测试回合的 NMSE（seed 5000+i，每真值 8 回合 × 50 步）。

## 5. 本次运行的模型/超参

- Part A（混淆检验）：5 策略（passive / random / active / always_probe / fixed_cycle_pm）× 15 runs，其余全部沿用 `docs/ax_math_00_4_protocol.md`；
- Part B（RGC 反例搜索）：沿用 `docs/ax_math_00_3_protocol.md` 的 RGC-0.1 设定，仅改变模型 random seed ∈ {1,2,3}；数据仍为 oscillator seed 101（train/val/test 种子 999/1499/1999）；
- 交叉核对：Part A 里 passive/random/active 的数字必须与 `runs/ax_math_00_4_results.json` 一致（验证 00.4 结果可复现）。

## 6. 运行命令

```bash
python -m pytest tests -q
python experiments/ax_math_00_5_falsification.py   # 反例/混淆检验 → runs/ax_math_00_5_results.json
python experiments/ax_math_00_5_acceptance.py      # pytest + 实验 + 判定 → 报告
python experiments/audit_mutation_test.py          # 24 项变异（含 00.5 新增 M23–M24）
```