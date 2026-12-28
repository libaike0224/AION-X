import subprocess, time, json, os, hashlib
from pathlib import Path
BASE="/root/autodl-tmp/aionx_audit/perf_diag01_v055"
PY="/root/miniconda3/bin/python"
def run(cmd):
    t=time.perf_counter(); p=subprocess.run(cmd,capture_output=True,text=True,env=dict(os.environ,OMP_NUM_THREADS="1")); return time.perf_counter()-t,p
out={"modes":[]}
wb,p=run([PY,"/root/autodl-tmp/aionx_audit/doubao_v05_l2/probe_clean_a27957469aec33d8c894e8d8316930526ce73e66/probe_v05_l2.py"])
print(json.dumps({"mode":"baseline_probe_v05_l2","outer_wall_s":round(wb,3),"rc":p.returncode}))
out["modes"].append({"mode":"baseline_probe_v05_l2","outer_wall_s":round(wb,3),"rc":p.returncode})
for mode in ["serial_single_process","fork","spawn","forkserver"]:
    walls=[]
    for rep in range(3):
        w,p=run([PY,f"{BASE}/pool_mode_runner.py",mode])
        walls.append(w)
        line=[l for l in p.stdout.strip().splitlines() if l.startswith("{")]
        rec=json.loads(line[-1]) if line else {"error":p.stderr[-400:]}
        rec["outer_wall_s"]=round(w,3); rec["rep"]=rep; rec["rc"]=p.returncode
        out["modes"].append(rec); print(json.dumps(rec),flush=True)
Path(f"{BASE}/pool_modes.json").write_text(json.dumps(out,indent=2))