# RCD-002 生成器报告（RCD 线性 AR(2) 世界）

- 协议/规范：`docs/RCD_MATHEMATICAL_SPEC.md`、`docs/RCD_RESEARCH_CHARTER.md`
- 结果：`runs/rcd_002_validation.json`（14 项控制全过；测试 `tests/rcd/test_rcd_world.py` 17 passed）
- 状态：**生成器正确性验证完成；不是 C1 结果，不是模型结果，不触碰 00.24**。

## 1. 实现内容

- `rcd/world/linear_ar.py`：D=4、L=2 的线性 AR(2) 世界
  - `x(t+1)=A1 x(t)+A2 x(t-1)+B u(t)+w(t)`，`w~N(0,σ²I)`；观测可选子集 + 观测噪声；
  - 稳定化：对 `(A1,A2)` 联合缩放并二分，使伴随矩阵谱半径精确等于采样目标 ρ<1；
  - 机制 `ar1`（A2=0）/`ar2`/`ar2_novel`（仅 test，用于结构 OOD）；
  - 参数区域互斥：train ρ∈[0.35,0.50] σ∈[0.05,0.10]；validation ρ∈[0.55,0.68] σ∈[0.10,0.15]；test ρ∈[0.75,0.86] σ∈[0.15,0.25]；
  - 支持 `do(x_j=v)` 窗口干预（要求 start ≥ L−1），支持部分观测。
- `rcd/world/rng.py`：`SeedSequence([910000, split, mechanism, episode])` 派生六个独立命名流（params/init/process/observation/intervention/noise_probe），同一配置精确重放。
- `rcd/world/contracts.py`：observable 契约 + 禁字段检查；隐藏参数/机制/种子只存于 oracle。
- `rcd/world/controls.py`：无关干预零效应、零机制、时间错配、正控（lag2 边）、oracle vs naive。
- `rcd/world/manifest.py`：配置/探针哈希（RCD-005 骨架）。
- `experiments/rcd_002_validate.py`：测试 + 14 项控制 + 泄漏 + 分割 + 可重放验证。

## 2. 验证结果（实际运行）

- `pytest tests/rcd/test_rcd_world.py -q` → 17 passed。
- 实际谱半径：train/ar1 0.4106、train/ar2 0.4236、validation/ar2 0.6653、test/ar2_novel 0.8017。
- bitwise replay=true；observable leak-free=true；split radius/mechanism disjoint=true；
- oracle_mse < naive_mse（train/ar2, seed 2）：true-model MSE 3.581e-4，naive 2.861e-3；
- 时间错配使误差上升=true；无关干预效应严格 0=true；零机制=true；正控 lag2=true。
- 14 项检查全过（见 JSON）。

## 3. 边界

- 未实现原因扰动（数据不足/优化不足/分布漂移/部分可识别）与 oracle 等价类；未实现强基线（MLP/RNN/Transformer/SSM/符号/因果）；未跑 C1。
- 生成器是 RCD M0 的线性基础任务，不能外推为非线性/部分观测/结构突变/现实数据。
- C1 协议仍是草案（`docs/C1_EXPERIMENT_PROTOCOL.md`，未冻结），待独立复核后再冻结运行。
