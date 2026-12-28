# AX-MATH-00.24-DIAG-01 v0.5.5 4090 performance experiments (synthetic / isolated)

**日期**: 2026-12-28  
**代码基线**: a27957469aec33d8c894e8d8316930526ce73e66 (clean codeload tarball on 4090)  
**证据位置**: /root/autodl-tmp/aionx_audit/perf_diag01_v055/ (outside repo; scripts + JSON)  
**性质**: 性能工程基准；合成输入或已授权隔离种子 999011-999020；不是统计实验，未用 holdout/blind。

## 1. Worker scalability (10 isolated seeds, subprocess waves, repeats=3)

| workers | wall median s | min s | max s | CPU% avg | maxRSS MB | rc0 |
|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 18.037 | 18.017 | 18.212 | 97.9 | 613.6 | true |
| 2 | 9.327 | 9.301 | 9.348 | 195.2 | 613.7 | true |
| 4 | 5.879 | 5.879 | 6.104 | 312.0 | 613.7 | true |
| 8 | 4.340 | 4.085 | 4.389 | 446.0 | 613.7 | true |
| 10 | 2.570 | 2.554 | 2.620 | 773.8 | 613.7 | true |
| 16 | 2.548 | 2.468 | 2.563 | 781.8 | 613.7 | true |

- 以 workers=1 为基准：10 workers = 7.02x, 16 workers = 7.08x (median wall); 10->16 基本无收益（10 seeds 只需 10 个任务，额外 worker 空转+共享宿主争用）。
- 串行开销含每个新进程 Python/torch import；因此 worker=1 的 18.037s 明显大于单进程跑全部 10 seeds 的 4.027s。
- raw: workers.json sha256 37ba2d2f3a696865fddda51daf73254ca1981d579bc4bd207471037b37d4cdee; bench_workers.py sha256 3f9bf7cc130e9c7195f57524f064e0ae9fde886ffc84586b9daee923d2446011。

## 2. Persistent forked pool (10 seeds, 10 workers, 3 repeats, imports once in parent before timed region)

- wall_s=[0.548, 0.638, 0.514], median 0.548s; all rc=0; 10/10 verification true (pool stdout).
- 注意：0.548s 不含父进程首次 import probe/torch 的时间（约 1.4-1.7s，之前串行单进程 18.037s 包含每个子进程 import）；即便加上一次 import，仍明显快于单进程 4.027s。
- pool_bench.py sha256 7bc31a391432c7bbf8a1d40d4ec4865d8b377e53e5941644ebe6199fb7960510。

## 3. CUDA batched OLS prototype (Route B; synthetic only, no production change)

Setting: n=200, p=3, ridge=1e-6, float64, torch 2.8.0+cu128, RTX 4090 D; synthetic input np.random.default_rng(20261228); warmup=3, trials=5; torch.set_num_threads(1). 
Speed columns are milliseconds (median for GPU columns; single timed run for numpy/torch CPU).

| batch | numpy CPU ms | torch CPU ms | CUDA H2D ms | CUDA kernel ms | CUDA e2e ms | max|dw| | max|db| | max|drss| | GPU peak MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.245 | 0.134 | 0.043 | 0.354 | 0.421 | 8.33e-17 | 0 | 0 | - |
| 16 | 0.501 | 0.201 | 0.058 | 0.333 | 0.416 | 8.33e-17 | 5.55e-17 | 5.68e-14 | - |
| 64 | 1.500 | 0.439 | 0.093 | 0.320 | 0.439 | 1.25e-16 | 1.11e-16 | 8.53e-14 | - |
| 256 | 5.361 | 1.296 | 0.230 | 0.398 | 0.653 | 8.33e-17 | 1.11e-16 | 8.53e-14 | - |
| 1024 | 21.370 | 4.895 | 0.632 | 0.714 | 1.375 | 1.94e-16 | 1.11e-16 | 8.53e-14 | 29.58 |

- 结论：batch=1 时 CUDA e2e 0.421ms 慢于 numpy CPU 0.245ms（小矩阵不适合搬 GPU）；batch=64 CUDA e2e 0.439ms vs numpy 1.500ms（3.4x）；batch=1024 CUDA e2e 1.375ms vs numpy 21.370ms（15.5x），权重/截距/RSS 最大绝对差 <= 2e-16 / 1.2e-16 / 8.6e-14。
- torch CPU batched 本身在中大批量也快于 numpy loop（batch=1024: 4.895ms vs 21.370ms，约 4.4x），可作为不依赖 GPU 的备选。
- 限制：当前诊断 D=8、T_EP=200 的小矩阵路径不直接改为 GPU；该原型仅证明批量张量路径在较大 batch 有收益，需按 GPT Route B 在独立实验分支继续做完整 CPU-GPU 一致性测试与容差审计后再谈集成。
- raw: torch_ols.json sha256 2b9f8e8f6652c21ef56a906245b9e3fc1b25b14bfa09e87f8b1489de4c31eaac; torch_ols_bench.py sha256 d60745c82a6cf2c70a218734fbbd0a2d687384992c78fcad574152ade6349e96。

## 4. Resource observations
- GPU idle after experiments: 0%, 0 MiB, 20.18 W.
- Host load earlier ~71 on 256 logical CPUs (shared host); 10 worker CPU avg 773.8% (about 7.7 cores busy), 16 workers 781.8% (limited by 10 tasks, not 16).
- Resource caution: 4090 container has no .git metadata; clean a279574 tarball used; performance scripts outside repo; no production code changed.
