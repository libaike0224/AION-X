import os, sys, time, json, multiprocessing as mp
from pathlib import Path
BASE="/root/autodl-tmp/aionx_audit/doubao_v05_l2/probe_clean_a27957469aec33d8c894e8d8316930526ce73e66"
os.chdir(BASE); sys.path.insert(0, BASE); os.environ["ONE_SEED"]="999011"
import probe_one_seed as P
seeds=list(range(999011,999020+1))
def run(seed):
    os.environ["ONE_SEED"]=str(seed); P.PROBE_SEEDS=[seed]; return P.main()
if __name__=="__main__":
    mode=sys.argv[1]; t=time.perf_counter()
    if mode=="serial_single_process":
        for s in seeds: run(s)
    else:
        ctx=mp.get_context(mode)
        with ctx.Pool(10) as pool: rcs=pool.map(run,seeds)
        assert all(r==0 for r in rcs)
    wall=time.perf_counter()-t
    recs=[]; missing=[]
    for s in seeds:
        p=Path(f"/tmp/probe_one_{s}.json")
        if not p.exists(): missing.append(s); continue
        d=json.loads(p.read_text()); r=d["records"][0]
        for k in ("seconds",): r.pop(k,None)
        recs.append(r)
    norm={"seeds":seeds,"records":sorted(recs,key=lambda x:x["seed"]),"missing":missing}
    import hashlib
    h=hashlib.sha256(json.dumps(norm,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    print(json.dumps({"mode":mode,"internal_wall_s":round(wall,3),"n_records":len(recs),"missing":missing,"normalized_sha256":h,"all_verification_true":all(r["verification_all_true"] for r in recs),"all_mismatch_zero":all(r["adapter_merged_vs_Sfinal_mismatches"]==0 for r in recs),"all_violation_zero":all(r["merge_rule_violations"]==0 for r in recs)}))