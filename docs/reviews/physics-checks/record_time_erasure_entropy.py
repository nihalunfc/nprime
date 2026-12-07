import numpy as np, math
C = np.array([[0, 1, 1, 1], [-1, 0, 1, -1], [-1, -1, 0, 1], [-1, 1, -1, 0]], float); U=C/math.sqrt(3); d=4; n=6
for eps in (0.05,0.2,0.5,1.0):
    shape=[d]+[d+1]*n; st=np.zeros(shape,complex); st[(0,)+(d,)*n]=1
    for k in range(n):
        st=np.tensordot(U,st,axes=([1],[0])); new=np.zeros_like(st)
        for pos in range(d):
            src=[pos]+[slice(None)]*n; src[k+1]=d
            dst_a=[pos]+[slice(None)]*n; dst_a[k+1]=pos
            new[tuple(src)]+=math.sqrt(1-eps)*st[tuple(src)]; new[tuple(dst_a)]+=math.sqrt(eps)*st[tuple(src)]
        st=new
    M=st.reshape(d,-1); rho=M@M.conj().T; lam=np.linalg.eigvalsh(rho); lam=lam[lam>1e-14]
    rec=(np.abs(st)**2).sum(0).ravel(); rec=rec[rec>1e-15]
    print(eps,'S_vN(records)=S(particle)=',-(lam*np.log(lam)).sum(),' Shannon(records)=',-(rec*np.log(rec)).sum())
