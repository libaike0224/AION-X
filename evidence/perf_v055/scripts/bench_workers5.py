import os, subprocess, time, resource, json, statistics
from pathlib import Path
BASE=Path("/root/autodl-tmp/aionx_audit/doubao_v05_l2/probe_clean_a27957469aec33d8c894e8d8316930526ce73e66")
PY="/root/miniconda3/bin/python"
seeds=list(range(999011,999021)); env0=dict(os.environ,OMP_NUM_THREADS="1")
def pct(xs,p):
    xs=sorted(xs); k=(len(xs)-1)*p; f=int(k); c=min(f+1,len(xs)-1); return xs[f]+(xs[c]-xs[f])*(k-f)
out={"seeds":seeds,"repeats":5,"results":[]}
for workers in [1,2,4,8,10,16]:
    walls=[]; cpus=[]; rss=[]; ok=True
    for rep in range(5):
        before=resource.getrusage(resource.RUSAGE_CHILDREN); t=time.perf_counter()
        for start in range(0,len(seeds),workers):
            ps=[subprocess.Popen([PY,"probe_one_seed.py"],cwd=str(BASE),env=dict(env0,ONE_SEED=str(s)),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL) for s in seeds[start:start+workers]]
            rc=[p.wait() for p in ps]
            if any(r!=0 for r in rc): ok=False
        wall=time.perf_counter()-t; after=resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu=(after.ru_utime-before.ru_utime)+(after.ru_stime-before.ru_stime)
        walls.append(wall); cpus.append(cpu/wall*100.0); rss.append(after.ru_maxrss/1024.0)
    rec={"workers":workers,"wall_s":[round(x,3) for x in walls],"p50":round(statistics.median(walls),3),"p90":round(pct(walls,0.9),3),"min":round(min(walls),3),"max":round(max(walls),3),"cpu_pct_p50":round(statistics.median(cpus),1),"maxrss_mb":round(max(rss),1),"all_rc_zero":ok}
    out["results"].append(rec); print(json.dumps(rec),flush=True)
Path("/root/autodl-tmp/aionx_audit/perf_diag01_v055/workers5.json").write_text(json.dumps(out,indent=2))
print("DONE",flush=True)