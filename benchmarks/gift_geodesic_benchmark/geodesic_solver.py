"""Affine geodesics on a frozen SPD spatial metric; smooth spline interpolation.

Cubic interpolant of all independent metric components; compute its derivative
at query coordinates, then Levi-Civita Christoffels of THAT interpolant.
No periodic wrap, reflection, coordinate clipping, or assumed Euclidean embedding.
"""
from __future__ import annotations
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.integrate import solve_ivp

class MetricSpline:
    def __init__(self,axis,g):
        self.axis=np.asarray(axis,float); g=np.asarray(g,float)
        n=len(axis)
        if g.shape!=(n,n,2,2) or not np.isfinite(g).all():
            raise ValueError('invalid metric grid')
        if not np.allclose(g,g.swapaxes(-1,-2),atol=1e-12):
            raise ValueError('metric grid is not symmetric')
        if np.min(np.linalg.eigvalsh(g))<=0:
            raise ValueError('metric grid is not positive definite')
        self.lo=float(axis[0]);self.hi=float(axis[-1])
        self.splines=[RectBivariateSpline(axis,axis,g[...,i,j],kx=3,ky=3,s=0) for i,j in ((0,0),(0,1),(1,1))]
        dense=np.linspace(self.lo,self.hi,3*(n-1)+1)
        aa,bb,cc=(sp(dense,dense) for sp in self.splines)
        eig1=(aa+cc-np.sqrt((aa-cc)**2+4*bb**2))/2
        eig2=(aa+cc+np.sqrt((aa-cc)**2+4*bb**2))/2
        self.min_eig=float(eig1.min());self.max_eig=float(eig2.max())
        if self.min_eig<=0:
            raise FloatingPointError('spline not SPD on refined audit grid')
        # Refined samples are an audit, not a certified global SPD bound.
    def matrix(self,z,dx=0,dy=0):
        z=np.asarray(z,float)
        if not np.all(np.isfinite(z)) or np.any(z<self.lo-1e-12) or np.any(z>self.hi+1e-12):
            raise FloatingPointError(f'geodesic query outside bounded chart: {z}')
        a,b,c=[float(s.ev(z[0],z[1],dx=dx,dy=dy)) for s in self.splines]
        m=np.array([[a,b],[b,c]])
        if dx==dy==0 and (a<=0 or np.linalg.det(m)<=0):
            raise FloatingPointError('spline metric lost SPD')
        return m
    def christoffel(self,z):
        g=self.matrix(z); dg=np.stack((self.matrix(z,1,0),self.matrix(z,0,1)),axis=-1)
        # dg[i,j,k] = partial_k g_ij
        C=dg.transpose(0,2,1)+dg-dg.transpose(2,0,1)
        # C[l,i,j]=partial_i g_lj + partial_j g_li - partial_l g_ij
        return .5*np.einsum('kl,lij->kij',np.linalg.inv(g),C)
    def rhs(self,t,state):
        z,v=state[:2],state[2:]
        G=self.christoffel(z)
        return np.r_[v,-np.einsum('kij,i,j->k',G,v,v)]
    def velocity_cap(self,z,v,horizon=1.,cap=.8):
        # The same velocity is passed to curved and straight predictors.
        # Energy conservation and sampled eigenvalues motivate a conservative margin.
        # Strict query checks remain authoritative: the estimate is not an interval proof.
        dist=float(min(np.min(z-self.lo),np.min(self.hi-z)))
        if dist<=0: raise ValueError('initial point must be strictly inside chart')
        bound=min(cap,.9*dist*np.sqrt(self.min_eig/self.max_eig)/horizon)
        norm=np.linalg.norm(v)
        return v*min(1.,bound/max(norm,1e-15))
    def solve(self,z,v,horizon=1.,max_step=.125,n_points=33,rtol=1e-9,atol=1e-11):
        """Solve q''^k + Gamma^k_ij(q) q'^i q'^j=0, affine parameter tau."""
        z=np.asarray(z,float);v=np.asarray(v,float)
        tau=np.linspace(0,horizon,n_points)
        if np.linalg.norm(v)==0:
            sol=np.tile(np.r_[z,v],(n_points,1))
        else:
            soln=solve_ivp(self.rhs,(0,horizon),np.r_[z,v],method='DOP853',t_eval=tau,
                           max_step=max_step,rtol=rtol,atol=atol)
            if not soln.success or len(soln.t)!=len(tau):
                raise RuntimeError(f'geodesic failed: {soln.message}')
            sol=soln.y.T
        energy=np.array([vv@self.matrix(zz)@vv for zz,vv in zip(sol[:,:2],sol[:,2:])])
        drift=float(np.max(abs(energy-energy[0]))/max(abs(energy[0]),1e-12))
        if drift>2e-6: raise FloatingPointError(f'affine energy drift {drift}')
        return tau,sol[:,:2],sol[:,2:],energy,drift

def verify_geodesics():
    """Verify flat identity, known flat coordinate shear and sphere great circles."""
    rows=[]
    q0=np.array([.2,-.3]);v0=np.array([.26,.19]);a=.23
    for n in (17,33,65):
        axis=np.linspace(-2,2,n); X,Y=np.meshgrid(axis,axis,indexing='ij'); eye=np.eye(2)
        # Analytic straight line under an affine-isometric Cartesian metric.
        g=np.broadcast_to(eye,(n,n,2,2)).copy()
        for case in ('identity','flat_shear','unit_sphere'):
            if case=='flat_shear':
                # F(x,y)=(x+a sin(y),y); g=J^T J, exact K=0.
                J=np.broadcast_to(eye,(n,n,2,2)).copy();J[...,0,1]=a*np.cos(Y)
                g=np.einsum('...ki,...kj->...ij',J,J)
            elif case=='unit_sphere':
                g=4/(1+X*X+Y*Y)[...,None,None]**2*eye
            s=MetricSpline(axis,g); tau,path,vel,E,drift=s.solve(q0,v0)
            if case=='identity':
                exact=q0+tau[:,None]*v0
            elif case=='flat_shear':
                y=q0[1]+tau*v0[1]
                x=q0[0]+a*np.sin(q0[1])+tau*(v0[0]+a*np.cos(q0[1])*v0[1])-a*np.sin(y)
                exact=np.c_[x,y]
            else:
                # Inverse stereographic map p(q) to unit sphere, differentiate it,
                # then analytically propagate the great circle in R^3.
                q=q0;r2=q@q;d=1+r2
                p=np.r_[2*q,r2-1]/d
                dp=np.r_[2*v0/d-4*q*(q@v0)/d**2,4*(q@v0)/d**2]
                speed=np.linalg.norm(dp)
                P=np.cos(speed*tau)[:,None]*p+np.sin(speed*tau)[:,None]*dp/speed
                exact=P[:,:2]/(1-P[:,2,None])
            err=float(np.max(np.linalg.norm(path-exact,axis=1)))
            rows.append(dict(case=case,grid=n,max_path_error=err,max_relative_energy_drift=drift))
            assert err<1e-8 if case=='identity' else err<.015
    for case in ('flat_shear','unit_sphere'):
        errors=[r['max_path_error'] for r in rows if r['case']==case]
        assert errors[-1]<errors[0]
    return rows
