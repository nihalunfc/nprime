"""CUE(N) eigenphase spacings by simulation (Haar via QR), for statistics with no closed form here."""
import numpy as np, sys
def cue_spacings(N, nmat, rng, batch=20000):
    S=[]
    done=0
    while done<nmat:
        b=min(batch,nmat-done)
        Zr=(rng.standard_normal((b,N,N))+1j*rng.standard_normal((b,N,N)))/np.sqrt(2)
        Q,R=np.linalg.qr(Zr)
        d=np.diagonal(R,axis1=1,axis2=2); Q=Q*(d/np.abs(d))[:,None,:]
        ev=np.linalg.eigvals(Q); ph=np.sort(np.angle(ev),axis=1)
        sp=np.diff(np.concatenate([ph,ph[:,:1]+2*np.pi],axis=1),axis=1)*N/(2*np.pi)
        S.append(sp); done+=b
    return np.concatenate(S)   # shape (nmat, N), row = consecutive circular spacings
if __name__=='__main__':
    rng=np.random.default_rng(20261207)
    out={}
    for N,nm in [(3,400000),(4,300000),(5,240000),(6,200000),(8,150000),(10,120000),(20,60000),(60,20000)]:
        out[str(N)]=cue_spacings(N,nm,rng).astype(np.float32); print(N,out[str(N)].shape,flush=True)
    np.savez_compressed('cue_sims.npz',**out)
