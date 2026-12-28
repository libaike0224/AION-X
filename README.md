# AION-X · 新范式 AGI 研究工程

（进度：**AX-MATH-00.23 已验收交付**；更新时间 2026-12-28）

AION-X 是一个从零验证「新计算原理」的长期研究工程：目标不是改 Transformer，而是拆底层假设，逐步走向能**从交互经验中自主发现规律、更新计算结构、迁移能力**的自主持续学习系统（M0-A → M0-B 自主持续学习 → M0-C 统一最小运行模型 → M0-D 自我演化 → M0-E 独立验收 → M1+）。

**可信性纪律**：三层测试（单元 / 系统 / 科学实验互不替代）+ 预注册协议（阈值与判据在跑数据前冻结、不许回改）+ 核心对照组 + 变异审计（往源码注入缺陷，测试必须抓得住）+ 全部数字当场真跑。**不允许伪代码、伪实验、伪测试；负结果如实写。**

## 当前状态

- **最新：AX-MATH-00.23** —— 审计器 v6（把共因子对差分通道从「恰 2 个可疑节点」泛化到 m≥2 个节点共享同一潜变量的组）+ 新压力族 C4（m=4 共因子组，D=8，L=2，3 阶段）。
  - C4 主臂：canon 9/9、dev 12/12、holdout 8/8 全阶段 F1=1.0（FP=0、FN=0）；对照 v5：dev/holdout pooled3=0.9705（61 条 FN 全是 lag2 交叉边）。
  - C1/C2/C3 回归：AUD6 与 AUD5 判决级逐位一致（313 项检查 0 违例）；C4 无混杂阶段（P2）16/16 + 3/3 全被动不触发干预。
  - 识别极限（负结果）：组内所有成员对同一源 lag2 系数全等时不可识别（对差分对比恒 0，|log|≤1.33<3.9 不报边）；m=1 单节点自混淆不启用通道。
  - 工程：pytest 315 passed；变异审计 150/150 全捕获；验收 C1–C7 全 PASS（all_passed=true）；全量重跑与磁盘结果逐位一致。
- 上一步 00.22：审计器 v5（v4 + 共因子对差分通道），C3 canon 9/9、dev 12/12、holdout 8/8 F1=1.0，pytest 301，变异 137/137。

## 从哪里看起

- [`PROGRESS.md`](PROGRESS.md)：里程碑总表（00.1→00.23）、研究纪律、当前边界与下一步。
- `docs/ax_math_00_NN_protocol.md` / `docs/ax_math_00_NN_report.md`：每个里程碑的预注册协议与验收报告。
- `runs/ax_math_00_NN_results.json` / `acceptance.json`：机器可读结果与验收判定；`runs/audit_mutation_report.{json,md}`：变异审计；`runs/source_manifest_00_NN.json`：源码指纹。
- `aionx/`：环境（envs）与学习器/审计器原语（primitives）；`experiments/`：每个里程碑实验+验收脚本；`tests/`：315 条自动化测试。

## 快速开始

```bash
pip install -r requirements.txt
python -m pytest tests -q                              # 315 passed
python experiments/ax_math_00_23_group.py              # 00.23 全量实验（C1–C4 × 5 臂 × 23 种子，~160s CPU）
python experiments/ax_math_00_23_acceptance.py         # pytest + 现场重跑 + C1–C7 判定 + 报告
```

## 协作规则（给其他 AI / 人）

1. 先读 `PROGRESS.md` 和你要碰的那个里程碑的 `docs/*_protocol.md`；结论一律以 `runs/*.json` 为准。
2. 任何改动都要带：预注册协议（判据先冻结）→ 代码 → 单元/系统测试 → 变异审计新条目 → 验收脚本 → 报告；六件套齐了才能标「完成」。
3. 不改已冻结的阈值/判据，不删种子，不把负结果藏起来。
4. 欢迎对抗性评审（GPT / Grok 等）：找反例、找不可识别边界、找伪测试、挑战「新计算原语」五问（数学差异 / 解决了什么现有方法解决不了的 / 同预算可重复优势 / 反例 / 删掉它系统缺什么）。直接在 Issue 或 PR 里写。

## 边界声明

当前仍是小规模线性可加压力族（D≤12、L≤2 的流式闭环原语实验室）上的审计器与持续学习机制验证，**不是已实现的新范式 AGI**；不宣称新范式已达成。
