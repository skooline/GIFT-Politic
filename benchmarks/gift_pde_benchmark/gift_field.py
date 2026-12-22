"""Full spatial symmetric 2x2 metric GIFT field on a bounded coordinate patch.

Finite differences in fixed chart, Dirichlet boundary g=I, forward Euler with
adaptive SPD rejection. Ricci-DeTurck vector field D g^{ij} Gamma^k_ij (flat ref).
This is a particular choice of V, not a solution for arbitrary imposed drift.
No eigenvalue projection, no conformal/diagonal ansatz, no periodic wrap.
"""
from __future__ import annotations
import numpy as np
from scipy.special import expit
I = np.eye(2)

def grad(f,h):
    return np.stack(np.gradient(f,h,axis=(0,1),edge_order=2),axis=-1)

def hessian(f,h,df=None):
    if df is None: df=grad(f,h)
    H=grad(df,h)
    H=(H+H.swapaxes(-1,-2))*.5
    # Direct 3-point second derivatives rather than repeated first derivative.
    H[1:-1,...,0,0]=(f[2:]-2*f[1:-1]+f[:-2])/h**2
    H[:,1:-1,...,1,1]=(f[:,2:]-2*f[:,1:-1]+f[:,:-2])/h**2
    return H

def inv2(g):
    a,b,c=g[...,0,0],g[...,0,1],g[...,1,1]
    det=a*c-b*b
    if not np.all(np.isfinite(det)) or np.any(det<=0) or np.any(a<=0):
        raise FloatingPointError('metric is not SPD')
    inv=np.empty_like(g)
    inv[...,0,0]=c/det; inv[...,1,1]=a/det
    inv[...,0,1]=inv[...,1,0]=-b/det
    return inv,det

def eigen_bounds(g):
    a,b,c=g[...,0,0],g[...,0,1],g[...,1,1]
    d=np.sqrt((a-c)**2+4*b*b)
    return float(np.min((a+c-d)/2)),float(np.max((a+c+d)/2))

def connection(g,h,second=True):
    A,det=inv2(g); dg=grad(g,h)
    C=np.empty(g.shape[:2]+(2,2,2))
    # C_lij = partial_i g_lj + partial_j g_li - partial_l g_ij
    for l in range(2):
        for i in range(2):
            for j in range(2):
                C[...,l,i,j]=dg[...,l,j,i]+dg[...,l,i,j]-dg[...,i,j,l]
    Gamma=.5*np.einsum('...al,...lij->...aij',A,C)
    if not second: return A,det,dg,Gamma
    ddg=hessian(g,h,dg)
    dC=np.empty(g.shape[:2]+(2,2,2,2))
    for l in range(2):
        for i in range(2):
            for j in range(2):
                dC[...,l,i,j,:]=ddg[...,l,j,i,:]+ddg[...,l,i,j,:]-ddg[...,i,j,l,:]
    dA=-np.einsum('...ai,...ijk,...jb->...abk',A,dg,A)
    dGamma=.5*(np.einsum('...alk,...lij->...aijk',dA,C)+
                 np.einsum('...al,...lijk->...aijk',A,dC))
    Ric=(np.einsum('...kijk->...ij',dGamma)-
         np.einsum('...kikj->...ij',dGamma)+
         np.einsum('...kkl,...lij->...ij',Gamma,Gamma)-
         np.einsum('...kjl,...lik->...ij',Gamma,Gamma))
    Ric=.5*(Ric+Ric.swapaxes(-1,-2))
    K=.5*np.einsum('...ij,...ij->...',A,Ric)
    return A,det,dg,Gamma,dGamma,dA,Ric,K

def lie_deturck(g,A,dg,Gamma,dGamma,dA,D):
    V=D*np.einsum('...ij,...kij->...k',A,Gamma)
    dV=D*(np.einsum('...ijl,...kij->...kl',dA,Gamma)+
          np.einsum('...ij,...kijl->...kl',A,dGamma))
    return (np.einsum('...k,...ijk->...ij',V,dg)+
            np.einsum('...kj,...ki->...ij',g,dV)+
            np.einsum('...ik,...kj->...ij',g,dV))

def information_Q(g,logm,h,A=None,det=None,Gamma=None):
    if A is None: A,det,_,Gamma=connection(g,h,False)
    f=-logm+.5*np.log(det)  # density relative to dV_g, not coordinate dx dy
    df=grad(f,h)
    H=hessian(f,h,df)-np.einsum('...kij,...k->...ij',Gamma,df)
    lap=np.einsum('...ij,...ij->...',A,H)
    norm2=np.einsum('...i,...ij,...j->...',df,A,df)
    return np.einsum('...i,...j->...ij',df,df)+(lap-norm2)[...,None,None]*g

def field_chi(X,g):
    A,_=inv2(g)
    a=np.einsum('...ij,...j->...i',A,X)
    s=1+np.einsum('...i,...i->...',X,a)
    return a/np.sqrt(s)[...,None]

def cov_contrast(g,X,h,w,history,old_offset,new_offset,gain,taper):
    u=w[0]+history@w[1:3]+np.einsum('...i,i->...',field_chi(X,g),w[-2:])
    p=expit(u+gain*old_offset); q=expit(u+gain*new_offset)
    du=grad(u,h)  # includes spatial derivatives of the metric in the utility
    return (taper*(q*(1-q)-p*(1-p)))[...,None,None]*np.einsum('...i,...j->...ij',du,du)

class Field:
    def __init__(self,n=17,L=5.,D=.12,interval=.45,step_cap=.09):
        if n<9 or n%2==0: raise ValueError('n must be odd and >=9')
        self.n=n; self.L=L; self.D=D; self.interval=interval; self.step_cap=step_cap
        self.axis=np.linspace(-L,L,n); self.h=float(self.axis[1]-self.axis[0])
        self.X=np.stack(np.meshgrid(self.axis,self.axis,indexing='ij'),axis=-1)
        self.taper=np.prod((1-(self.X/L)**2)**2,axis=-1)
        self.g=np.broadcast_to(I,(n,n,2,2)).copy()
        self.logm=np.zeros((n,n))  # normalization arbitrary; spatial constant cancels from Q
        self.K=np.zeros((n,n)); self.steps=0; self.rejected=0
        self.min_seen=1.; self.max_seen=1.; self.last_T=0.; self.last_Q=0.
    def sample(self,F,x):
        u=(np.clip(x,-self.L,self.L)+self.L)/self.h
        i=np.minimum(np.floor(u).astype(int),self.n-2); a,b=u-i; j,k=i
        return ((1-a)*(1-b)*F[j,k]+a*(1-b)*F[j+1,k]+
                (1-a)*b*F[j,k+1]+a*b*F[j+1,k+1])
    def report(self,x,rate):
        # Smooth likelihood centered on the public report at current economic context.
        # Prior power discount + bounded evidence likelihood, held fixed during PDE.
        d=self.X-x
        phi=.9*np.exp(-.5*((d[...,0]/1.4)**2+(d[...,1]/1.15)**2))*self.taper
        self.logm=(1-rate)*self.logm+rate*phi
        self.logm-=np.max(self.logm)
    def rhs(self,g,T,kap,lam,ricci=True,info=True):
        if ricci:
            A,det,dg,Gamma,dGamma,dA,Ric,K=connection(g,self.h)
            flow=-2*self.D*Ric+lie_deturck(g,A,dg,Gamma,dGamma,dA,self.D)
        else:
            A,det,_,Gamma=connection(g,self.h,False)
            flow=np.zeros_like(g)
        Q=information_Q(g,self.logm,self.h,A,det,Gamma) if info else np.zeros_like(g)
        ans=flow+kap*T+lam*Q
        # Dirichlet flat boundary; no wrap or state teleporting.
        ans[[0,-1],...]=0.; ans[:,[0,-1],...]=0.
        return .5*(ans+ans.swapaxes(-1,-2)),Q
    def advance(self,x,w,history,old_offset,new_offset,rate,gain,ricci=True,
                reinforcement=True,info=True):
        if gain==0: return
        T=cov_contrast(self.g,self.X,self.h,w,history,old_offset,new_offset,gain,self.taper)
        self.report(x,rate)
        # 2D*(1-eta), eta=1-.35*gain; kappa=6*gain (fixed scaling).
        kap=6.*gain if reinforcement else 0.
        lam=2*self.D*.35*gain if info else 0.
        self.last_T=float(np.sqrt(np.mean(T*T)))
        remain=self.interval
        while remain>1e-10:
            mn,mx=eigen_bounds(self.g)
            dt=min(remain,self.step_cap,.15*self.h**2*mn/(self.D+abs(lam)+1e-12))
            F,Q=self.rhs(self.g,T,kap,lam,ricci,info)
            while True:
                trial=self.g+dt*F
                a,b=eigen_bounds(trial)
                if np.isfinite(a+b) and a>.08 and b<12.:
                    break
                self.rejected+=1; dt*=.5
                if dt<1e-7: raise FloatingPointError('PDE lost admissibility; no projection used')
            self.g=trial; remain-=dt; self.steps+=1
            self.min_seen=min(self.min_seen,a); self.max_seen=max(self.max_seen,b)
            self.last_Q=float(np.sqrt(np.mean(Q*Q)))
        self.K=connection(self.g,self.h)[-1]
        # Fixed reference boundary values, including numerical one-sided derivative noise.
        if not np.isfinite(self.K).all(): raise FloatingPointError('nonfinite curvature')
