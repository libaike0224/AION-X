# DIAG-01 v0.5.1 L2 隔离探针归档（豆包）

- 日期：2026-12-28
- 分支/commit：`work/ax-math-00-24-diag01` @ `19cf6ffd15d25b72c8b83e3d49869119e3111d2a`
- 容器：`autodl-container-54a349a934-b3324943`，RTX 4090 D 24564 MiB，Python 3.12.3，numpy 2.3.2
- 设备事实：**NumPy CPU 路径，GPU 未使用**（`OMP_NUM_THREADS=1`）
- 探针种子：999011–999020（脚本内 assert 与全部历史/协议/holdout/blind 种子零交集）
- 配置：N0 等价 D=8, m=2, h=0, sigma_obs=0.1；16 passive + 8 do；T_EP=200；lags=(1,2)；audit_t=3.9；budget=2；prune_delta=10.0
- 命令：`cd /root/autodl-tmp/aionx_audit/doubao_v05_l2 && OMP_NUM_THREADS=1 python3 probe_v05_l2.py`

## 结果摘要
- pytest：34 passed in 1.16s（v0.5 上一轮 30 passed / 4 failed）
- 探针：10/10 verification 全 True；10/10 stage=expanded；560 条 U_v3 边 adapter merged vs 真实 S_final 0 不一致；merge_rule_violations 0；8/10 runs 发生 prune；总耗时 4.099s

## 文件与 SHA-256
- `probe_v05_l2.py`：81be093357af4911d32a6972093c99818ecd562158ebf12141af7ee03efd2881
- `probe_results.json`：ad8d3d15ba07c7f816001e274b3f6042b712ec3eb78c10bc784b4bd17857daa0（16882 B；4090 路径 `/root/autodl-tmp/aionx_audit/doubao_v05_l2/probe_results.json`）

## 声明
隔离机制诊断（合成 N0 等价数据 + 声明探针种子），不是 FWER/功效验证，不构成 G0 通过或 M0-A 恢复依据；未改协议/阈值/种子/manifest，未碰 holdout 与 730001 blind，未运行任何正式统计/历史种子。
