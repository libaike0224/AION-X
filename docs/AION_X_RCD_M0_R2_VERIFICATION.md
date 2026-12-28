# RCD-M0 R2 测试结构修复复核（豆包，协作方复核）

- 复核分支：`research/rcd-m0-test-layout-r2`
- 提交：`9753faac929a3ec331a0ef72952275349c02a028`
- 原修复基线：`research/rcd-m0-adversarial-fixes-r1` @ `bf0da5d`（P0 已在 R1 复核通过）
- 身份：协作方复核；不是独立第三方验收，不是 RCD-M0 通过，不是 C1 通过。

## 1. 实际结果

### 1.1 定向测试

```bash
python3 -m pytest -q tests/rcd/test_rcd_dynamics.py
```

结果：**27 passed in 0.22s**（本机 CPU，2026-12-28）。

### 1.2 完整仓库测试（本轮补齐）

```bash
python3 -m pytest -q
```

结果：**475 passed in 11400.47s (3:10:00)**，退出码 0。原始输出保存于
`runs/rcd_m0_r2_full_pytest.txt`。运行期间本机时间出现 3 小时跳变；数字按实际日志记录，不改写。

### 1.3 布局修复核验

- `tests/rcd/test_rcd_dynamics.py` 存在，定向 27 项通过；
- 旧冲突路径 `tests/test_dynamics.py` 已删除；
- 仓库固有的 `tests/unit/test_dynamics.py` 保留，未再触发 pytest 模块名冲突；
- 完整 `pytest -q` 已收集并运行成功（475 passed），R1 的 `import file mismatch` 阻断已关闭。

### 1.4 新增测试核验

R2 新增的 `test_process_noise_stream_does_not_change_structure_or_coefficients` 已包含：
改变过程噪声后 `adjacency`、`coefficients` 不变，`latent_states` 改变。R1 的三项 P0 修复
（结构真值、learner/oracle 边界、收缩界）代码保持不变并通过 27 项定向测试。

## 2. 仍未完成的 RCD-M0 内容

R2 只关闭测试布局与过程噪声测试缺口；下列仍待完成，因此 **RCD-M0 仍未通过验收**：

1. 零耦合端到端消融；
2. 非祖先干预负控、祖先路径正控；
3. 历史—未来错配负控；
4. 机制/参数区域/干预组合隔离的数据划分 manifest；
5. 完整 RNG stream manifest 与统计独立性诊断；
6. learner/evaluator 进程隔离测试；
7. 强基线与公平预算账本（线性/MLP/RNN/SSM/Transformer/GN/TGN 等）。

训练未启动；00.24 正式统计数据/种子/阈值/holdout 未触碰；GPU/4090 未运行。

## 3. 复核结论

- R2 测试布局修复：**通过协作方复核**；
- R1 三项 P0：**通过复核**（见 `review/rcd-m0-generator-v1` 与 `review/rcd-m0-fixes-r1`）；
- 完整仓库测试：**475 passed**；
- **RCD-M0：仍未通过**，等待上述负控/划分/manifest/进程隔离/强基线完成后，再由独立环境复核。
