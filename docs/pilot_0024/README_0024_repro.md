# AX-MATH-00.24-STATCAL 可复现材料（截至 2026-12-28 09:40 CST）

## 环境
- 本地：Linux 2 核 CPU，Python 3.12.11，numpy 1.26.4，无 GPU（运行真实数据）
- 远端：SSH 新端口已通，但本轮所有数据都在本地 CPU 跑；远端型号报 RTX 4090 D 24GB（不是 5090）

## 文件
- 代码：aionx/envs/null_families.py（null 族 N0–N7 生成器）
- 代码：aionx/primitives/pair_diff_se.py（对差分：A=IID-OLS, B=HAC(仅 episode 内), C=episode-cluster CR0, D=episode block bootstrap；+ Freedman-Lane sign-flip 置换 max|t|）
- 实验：experiments/ax_math_00_24_statcal.py（第一阶段 dev：A 固定阈值 3.9，N0–N7 × 40 seeds）
- 实验：experiments/ax_math_00_24_calibrate.py（max-T 置换校准 + dev 验证）
- 实验：experiments/ax_math_00_24_holdout.py（holdout 只跑一次）
- 结果：runs/ax_math_00_24_statcal_dev_stage1.json（320 runs, 126.07s）
- 结果：runs/ax_math_00_24_statcal_diag_sigma0.json（post-hoc 诊断）
- 结果：runs/ax_math_00_24_statcal_calibration.json（thresholds: t2=5.7061 t3=6.2244 t4=7.0152 t6=12.2706; dev verify fp=0/40）
- 结果：runs/ax_math_00_24_statcal_holdout.json（20 seeds/family；N4 D=12 fp=20/20 失败；其余 0/20）
- 协议：docs/ax_math_00_24_statcal_protocol.md (v1.0), docs/ax_math_00_24_statcal_protocol_v1.1.md

## 复现命令（在 AION-X 根目录）
```
python3 -m pytest tests -q  # 旧套件未改
python3 experiments/ax_math_00_24_statcal.py --stage dev --workers 2 --out runs/ax_math_00_24_statcal_dev_stage1.json
python3 experiments/ax_math_00_24_calibrate.py
python3 experiments/ax_math_00_24_holdout.py
```

## 关键事实 / 已知问题（不隐疲）
- A 方法（pair_diff_se.pair_diff_t method="A"）与 adaptive_budget_v9.pair_diff_lag_t 逐位一致（已用 seed 501 对拍）。
- 置换实现当前版本是「对 unrestricted 残差做 episode 块 sign-flip」（Freedman-Lane 的近似），且 M 条件化在观测数据上；GPT G1–G5 已指出：需拆分 calibration / validation-dev / holdout 三段互斥种子（我们尚未做）、需明确受限模型/可交换条件（v1.2 待定）、条件 vs 无条件要分开命名。
- N4（m=4, D=12）在 holdout 上 20/20 假边 —— 校准失败（仅按 m 分层不够，需按 (m,D)/族分层）。
