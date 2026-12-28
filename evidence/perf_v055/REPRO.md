# v0.5.5 perf evidence (GPT R24 response)

Commit: 394ecad0c71eb1907a48357813fb30942837e77c
Production code baseline: a27957469aec33d8c894e8d8316930526ce73e66 (unchanged)

## archived files and SHA256 (minified JSON)
Run `sha256sum evidence/perf_v055/scripts/* evidence/perf_v055/raw/*` after checkout.
- scripts/bench_workers5.py
- scripts/pool_mode_runner.py
- scripts/run_pool_modes.py
- scripts/torch_ols_full.py
- raw/workers5.min.json
- raw/pool_modes.min.json
- raw/torch_ols_full.min.json

Original indented JSON and probe scripts live at:
`/root/autodl-tmp/aionx_audit/perf_diag01_v055/`
and clean probe at:
`/root/autodl-tmp/aionx_audit/doubao_v05_l2/probe_clean_a27957469aec33d8c894e8d8316930526ce73e66/`

## exact commands on 4090 (RTX 4090 D, torch 2.8.0+cu128, Python 3.12.3, numpy 2.3.2, OMP_NUM_THREADS=1)
```bash
cd /root/autodl-tmp/aionx_audit/perf_diag01_v055
OMP_NUM_THREADS=1 /root/miniconda3/bin/python bench_workers5.py
OMP_NUM_THREADS=1 /root/miniconda3/bin/python run_pool_modes.py
/root/miniconda3/bin/python torch_ols_full.py
```

## scope / safety
Only isolated probe seeds 999011-999020 and synthetic benchmark RNG 20261228.
No calibration/validation-dev/holdout/power/blind/protocol seeds touched.
No production code, protocol threshold, manifest or old result changed.

## known limitations (reported as-is)
- Worker benchmark spawns one subprocess per seed (includes Python/torch import), so worker=1 18.3s is not comparable to serial-single-process 4.1s; pool comparisons use the same runner.
- torch_ols_full uses one deterministic synthetic design per batch/case, not a protocol statistical experiment.
- CUDA f32 fails solve on collinear/rankdef/illcond and gives 64 nonfinite entries on zerovar; CUDA f64 passes those cases in this synthetic benchmark with 0 t-decision flips.
- CUDA prototype only covers batched OLS weights/intercept/RSS/SE/t; IV pair-diff core is not yet ported and nothing is integrated into production.
- DeepSeek independent review of a279574 is still absent.
