# AION-X · AX-MATH-00.1 环境生成器

AION-X M0-A 的第一块工程交付：**环境交互层（Environment）**。

给学习器提供"未知动力学 + 隐藏参数 + 部分可观测 + 观测噪声 + 规则切换 + 干预接口"的合成环境；所有隐藏信息与观测通道严格隔离，仅独立评价层 B 可读审计接口。

## 运行环境

- Python ≥ 3.11
- NumPy ≥ 1.26
- pytest ≥ 8（仅测试需要）

```bash
pip install -r requirements.txt
```

## 运行命令

```bash
# 全量自动化测试（单元 + 系统）
python -m pytest tests -q

# 全量验收：跑测试 + 数值复核 + 生成 docs/test_report.md 与 runs/acceptance_report.json
python experiments/ax_math_00_1_acceptance.py

# 真伪审计（变异测试）：注入 14 个真实缺陷，验证测试套件能否抓到
python experiments/audit_mutation_test.py

# AX-MATH-00.2 固定结构基线：对照实验 + 验收报告
python experiments/ax_math_00_2_baselines.py    # 三环境 × 4 模型对照实验（约 3 分钟，CPU）
python experiments/ax_math_00_2_acceptance.py   # pytest + 对照实验 + 判据 → docs/ax_math_00_2_report.md
```

## 目录结构

```
AION-X/
├── aionx/envs/
│   ├── systems.py       # 3 个未知动力环境：阻尼振子 / 洛伦兹 / 带阻尼单摆（非多项式）
│   ├── integrators.py   # 固定步长 RK4
│   ├── switching.py     # 切换规则（时间触发 / 阈值触发）
│   ├── env.py           # DynamicalEnv：reset / step(action) / 审计接口
│   ├── learner_view.py  # LearnerView：学习器唯一可见入口（reset/step/public_spec）
│   └── generator.py     # EnvGenerator：同 seed 逐位一致的环境实例
├── tests/
│   ├── unit/            # 积分器、系统性质、噪声、干预接口
│   └── system/          # 可重复性、动作回放、环境切换、泄漏检查
├── experiments/
│   └── ax_math_00_1_acceptance.py   # 验收脚本
├── docs/
│   ├── protocol.md      # 预注册实验协议
│   └── test_report.md   # 验收测试报告（脚本生成）
└── runs/
    └── acceptance_report.json
```

## 接口速览

```python
from aionx.envs.generator import EnvGenerator
from aionx.envs.learner_view import LearnerView

inst = EnvGenerator(master_seed=0).make("oscillator", seed=7, noise_std=0.05)
view = LearnerView(inst.env)          # 学习器只拿得到这个视图
obs = view.reset()                    # Observation(t, step, y, observed_dims)
res = view.step()                     # passive
res = view.step({"u": 0.3})           # 控制输入
res = view.step({"do": {0: 0.5}})     # do-干预：把状态第 0 维设为 0.5

# 规则切换环境：第 100 步起动力学参数切换为另一组
sw = EnvGenerator(master_seed=0).make_switching(seed=11, kind="time", switch_step=100)
sw2 = EnvGenerator(master_seed=0).make_switching(seed=13, kind="threshold")

# 审计（只给独立评价层 B，不给学习器）
sw.env.events        # 切换事件日志
sw.env.audit_trace() # 全量真实状态轨迹
inst.meta            # 隐藏参数、初值、噪声种子
```

## 边界说明

- `learner_view.py` 用 `__slots__` + 闭包隔离，学习器拿不到环境对象；
- 观测只包含 `observed_dims` 指定的状态分量 + 高斯噪声；
- 切换时状态连续（同维状态空间内直接续推），不重置内部状态；
- 本里程碑不含基线模型与科学实验（属 AX-MATH-00.2 及以后）。