import time, json, statistics, math, numpy as np, torch
torch.set_num_threads(1)
OUT="/root/autodl-tmp/aionx_audit/perf_diag01_v055/torch_ols_full.json"
rng=np.random.default_rng(20261228)
n,p,ridge=200,3,1e-6
def pct(xs,q):
    xs=sorted(xs); k=(len(xs)-1)*q; f=int(k); c=min(f+1,len(xs)-1); return xs[f]+(xs[c]-xs[f])*(k-f)
def stats(xs): return {"p50":round(statistics.median(xs),4),"p90":round(pct(xs,0.9),4),"min":round(min(xs),4),"max":round(max(xs),4)}
def make(B,case="normal"):
    X=rng.standard_normal((B,n,p)); y=rng.standard_normal((B,n))
    if case=="collinear": X[:,:,1]=X[:,:,0]+1e-8*rng.standard_normal((B,n))
    elif case=="rankdef": X[:,:,1]=X[:,:,0]
    elif case=="zerovar": X[:,:,2]=0.0
    elif case=="scale1e8": X=X*1e8
    elif case=="illcond": X[:,:,1]=X[:,:,0]+1e-7*rng.standard_normal((B,n)); X[:,:,2]=0.5*X[:,:,0]+1e-7*rng.standard_normal((B,n))
    return X,y
def np_all(X,y):
    B=X.shape[0]; ws=[]; bs=[]; rsss=[]; ses=[]; ts=[]
    for b in range(B):
        Xa=np.column_stack([X[b],np.ones(n)]); G=Xa.T@Xa; G[:p,:p]+=ridge*np.eye(p)
        try:
            w=np.linalg.solve(G,Xa.T@y[b])
        except np.linalg.LinAlgError:
            ws.append(np.full(p,np.nan)); bs.append(np.nan); rsss.append(np.nan); ses.append(np.full(p,np.nan)); ts.append(np.full(p,np.nan)); continue
        r=y[b]-Xa@w; rss=float(r@r)
        Ginv=np.linalg.pinv(G); s2=rss/(n-p-1); se=np.sqrt(np.maximum(np.diag(Ginv)[:p]*s2,0.0)); t=w[:p]/np.where(se>0,se,np.nan)
        ws.append(w[:p]); bs.append(w[-1]); rsss.append(rss); ses.append(se); ts.append(t)
    return np.array(ws),np.array(bs),np.array(rsss),np.array(ses),np.array(ts)
def torch_all(X,y,dev,dtype=torch.float64):
    Xt=torch.as_tensor(X,dtype=dtype,device=dev); yt=torch.as_tensor(y,dtype=dtype,device=dev)
    B=Xt.shape[0]; Xa=torch.cat([Xt,torch.ones((B,n,1),dtype=dtype,device=dev)],dim=2)
    G=Xa.transpose(1,2)@Xa; idx=torch.arange(p,device=dev); G[:,idx,idx]+=ridge
    w=torch.linalg.solve(G,Xa.transpose(1,2)@yt.unsqueeze(2)).squeeze(2)
    r=yt-(Xa@w.unsqueeze(2)).squeeze(2); rss=(r*r).sum(dim=1)
    Ginv=torch.linalg.pinv(G); s2=rss/(n-p-1); se=torch.sqrt(torch.clamp(Ginv[:,idx,idx]*s2.unsqueeze(1),min=0))
    t=w[:,:p]/torch.where(se>0,se,torch.full_like(se,float("nan")))
    return w[:,:p],w[:,p],rss,se,t
def maxdiff(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float); return float(np.nanmax(np.abs(a-b))) if a.size else 0.0
def flips(tref,tcmp,thr=2.0):
    a=np.abs(np.asarray(tref,float))>=thr; b=np.abs(np.asarray(tcmp,float))>=thr
    return int(np.sum(a!=b))
out={"note":"synthetic deterministic benchmark; not protocol/statistical seeds; no production code change","rng":"numpy default_rng(20261228)","n":n,"p":p,"ridge":ridge,"warmup":5,"trials":20,"cpu_threads":1,"torch":torch.__version__,"cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(0),"timings":[],"edge_cases":[]}
for B in [1,16,64,256,1024]:
    X,y=make(B)
    tn=[]; tc=[]; h2d=[]; ker=[]; e2e=[]
    for _ in range(5): np_all(X[:min(B,16)],y[:min(B,16)])
    for _ in range(5): torch_all(X,y,"cpu")
    for _ in range(5): torch_all(X,y,"cuda")
    torch.cuda.synchronize()
    for _ in range(20):
        t=time.perf_counter(); wn,bn,rn,sen,ttn=np_all(X,y); tn.append((time.perf_counter()-t)*1000)
        t=time.perf_counter(); wc,bc,rc,sec,ttc=torch_all(X,y,"cpu"); tc.append((time.perf_counter()-t)*1000)
        torch.cuda.synchronize(); t0=time.perf_counter()
        xg=torch.as_tensor(X,dtype=torch.float64,device="cuda"); yg=torch.as_tensor(y,dtype=torch.float64,device="cuda"); torch.cuda.synchronize(); t1=time.perf_counter()
        ev0=torch.cuda.Event(enable_timing=True); ev1=torch.cuda.Event(enable_timing=True)
        ev0.record(); wg,bg,rg,seg,ttg=torch_all(xg,yg,"cuda"); ev1.record(); torch.cuda.synchronize(); t2=time.perf_counter()
        h2d.append((t1-t0)*1000); ker.append(ev0.elapsed_time(ev1)); e2e.append((t2-t0)*1000)
    wg=np.asarray(wg.cpu(),float); bg=np.asarray(bg.cpu(),float); rg=np.asarray(rg.cpu(),float); seg=np.asarray(seg.cpu(),float); ttg=np.asarray(ttg.cpu(),float)
    wc=np.asarray(wc,float); bc=np.asarray(bc,float); rc=np.asarray(rc,float); sec=np.asarray(sec,float); ttc=np.asarray(ttc,float)
    rec={"batch":B,"numpy_cpu_ms":stats(tn),"torch_cpu_ms":stats(tc),"cuda_h2d_ms":stats(h2d),"cuda_kernel_ms":stats(ker),"cuda_e2e_ms":stats(e2e),
         "diff_vs_numpy":{ "cuda_f64_max_abs_weights":maxdiff(wg,wn),"cuda_f64_max_abs_intercept":maxdiff(bg,bn),"cuda_f64_max_abs_rss":maxdiff(rg,rn),"cuda_f64_max_abs_se":maxdiff(seg,sen),"cuda_f64_max_abs_t":maxdiff(ttg,ttn),"t_decision_flips_abs_t_ge_2":flips(ttn,ttg),
                           "torch_cpu_f64_max_abs_t":maxdiff(ttc,ttn),"torch_cpu_f64_t_decision_flips":flips(ttn,ttc)},
         "gpu_mem_peak_mb":round(torch.cuda.max_memory_allocated()/1024**2,2) if B==1024 else None}
    out["timings"].append(rec); print(json.dumps(rec),flush=True)
for case in ["normal","collinear","rankdef","zerovar","scale1e8","illcond"]:
    X,y=make(64,case); wn,bn,rn,sen,ttn=np_all(X,y)
    for _ in range(5): torch_all(X,y,"cuda")
    torch.cuda.synchronize()
    rec={"case":case,"batch":64}
    for tag,dt in [("cuda_f64",torch.float64),("cuda_f32",torch.float32)]:
        try:
            w,b,r,se,t=torch_all(X,y,"cuda",dt)
            w,b,r,se,t=[np.asarray(z.cpu(),float) for z in (w,b,r,se,t)]
            rec[tag]={"status":"ok","t_decision_flips":flips(ttn,t),"max_abs_t":maxdiff(t,ttn),"max_abs_weights":maxdiff(w,wn),"max_abs_se":maxdiff(se,sen),"nonfinite":int(np.sum(~np.isfinite(w))+np.sum(~np.isfinite(r))+np.sum(~np.isfinite(t)))}
        except Exception as ex:
            rec[tag]={"status":"error","error":type(ex).__name__+": "+str(ex)[:160],"t_decision_flips":None}
    out["edge_cases"].append(rec); print(json.dumps(rec),flush=True)
out["gpu_mem_peak_mb_all"]=round(torch.cuda.max_memory_allocated()/1024**2,2)
open(OUT,"w").write(json.dumps(out,indent=2))