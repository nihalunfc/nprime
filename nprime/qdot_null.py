"""QD1 post-hoc control: simulate each trace's fitted Markov model at the same sampling and length, apply the same N_T estimator (python -I nprime/qdot_null.py REPS; reads docs/results/QD1_qdot_clock.json)."""
import json, math, numpy as np, sys
sys.path.insert(0,'/home/user/nprime')
import nprime.qdot_clock as q
R=json.load(open('docs/results/QD1_qdot_clock.json'))
rng=np.random.default_rng(1)
def sim(M, dt, n):
    W=M.T.copy(); np.fill_diagonal(W,0); W=np.clip(W,0,None)
    out=W.sum(1); L=M; w,v=np.linalg.eig(L); pi=np.abs(np.real(v[:,np.argmin(np.abs(w))])); pi/=pi.sum()
    x=rng.choice(3,p=pi); t=0.0; T=n*dt; times=[0.0]; states=[x]
    while t<T:
        t+=rng.exponential(1/out[x]); x=rng.choice(3,p=W[x]/out[x]); times.append(t); states.append(x)
    grid=np.arange(n)*dt; idx=np.searchsorted(times,grid,side='right')-1
    return np.array(states)[idx]
res=[]
for r in R['rows']:
    if r['id'] not in ('5197','5198','5245','5246','5569','5548','5316'): continue
    M=np.array(r['M']); vals={}
    for T in (60.0,300.0):
        nT=int(round(T/r['dt'])); lag=np.unique(np.round(np.arange(1,61)*nT/60).astype(int))
        sims=[]
        for rep in range(int(sys.argv[1])):
            s=sim(M,r['dt'],r['n']); K,A=q.counters(s); sims.append(q.data_counter_NT(K,lag)[0])
        vals[T]=(float(np.mean(sims)),float(np.percentile(sims,2.5)),float(np.percentile(sims,97.5)))
    res.append(dict(id=r['id'],bias=r['bias_folder'],sim60=vals[60.0],sim300=vals[300.0],data60=r['T60']['K']['NT_data'],data300=r['T300']['K']['NT_data'],model300=r['T300']['K']['NT_model'],ceil300=r['T300']['K']['ceiling_clock'],model60=r['T60']['K']['NT_model']))
    print(res[-1],flush=True)
json.dump(res,open('docs/results/QD1_null_control.json','w'),indent=1)
