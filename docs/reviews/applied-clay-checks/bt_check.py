import numpy as np
from scipy.special import sph_harm_y
from numpy.polynomial.legendre import leggauss
def rot(axis, th):
    c,s=np.cos(th),np.sin(th)
    if axis=='x': return np.array([[1,0,0],[0,c,-s],[0,s,c]])
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def Dmat(l, R, X, w, Ylm):
    # D_{mm'} = sum_x w Y_lm*(x) Y_lm'(R^T x)
    Y2=X@R  # rows: (R^T x)^T = x^T R
    th=np.arccos(np.clip(Y2[:,2],-1,1)); ph=np.arctan2(Y2[:,1],Y2[:,0])
    Yr=np.array([sph_harm_y(l,m,th,ph) for m in range(-l,l+1)])
    return (Ylm.conj()*w)@Yr.T
def run(th_a, ls, axes=('x','z')):
    A=rot(axes[0],th_a); B=rot(axes[1],th_a)
    out=[]
    for l in ls:
        nq=l+2; x,wx=leggauss(nq); nphi=2*l+3
        ph=2*np.pi*np.arange(nphi)/nphi
        TH=np.arccos(x)
        T,P=np.meshgrid(TH,ph,indexing='ij'); W=np.outer(wx,np.full(nphi,2*np.pi/nphi)).ravel()
        X=np.stack([np.sin(T)*np.cos(P),np.sin(T)*np.sin(P),np.cos(T)],-1).reshape(-1,3)
        Ylm=np.array([sph_harm_y(l,m,T.ravel(),P.ravel()) for m in range(-l,l+1)])
        M=sum(Dmat(l,R,X,W,Ylm) for R in (A,A.T,B,B.T))/4
        ev=np.linalg.eigvalsh((M+M.conj().T)/2)
        out.append(np.abs(ev).max())
    return np.array(out)
ls=list(range(1,59))
bt=run(np.arccos(1/3),ls)
print("BT max",bt.max(),"at l",ls[bt.argmax()],"breaks",(bt>np.sqrt(3)/2).sum())
py=run(np.arccos(3/5),list(range(1,41)))
print("Pyth max",py.max(),"breaks",(py>np.sqrt(3)/2).sum())
