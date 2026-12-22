#!/usr/bin/env python3
"""Real-data, chronological GIFT benchmark with a full spatial 2D metric PDE.

Run python gift_political_pde.py [--dataset all|cavari|wooldridge|custom].
The original utility, splits, 25-candidate budget and baselines are preserved.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from base_benchmark import (MODELS,RATES,GAINS,EPS,load_examples,preprocess,
    train_utility,design,replay,losses,metrics,paired_ci)
from gift_field import Field,connection,information_Q,eigen_bounds,I,inv2
PDE='GIFT Evolving PDE'
FOUR=(*MODELS[:3],PDE)

def pde_replay(x,h,y,groups,w,rate,gain,n=17,step_cap=.09,ricci=True,
               reinf=True,info=True,capture=False):
    p=np.empty(len(y)); stats=[]; snapshots=[]; totalsteps=0; totalreject=0; accepted_min=1.; accepted_max=1.
    for t,(xx,hh,yy,group) in enumerate(zip(x,h,y,groups)):
        if t==0 or group!=groups[t-1]:
            field=Field(n=n,step_cap=step_cap); old=0.
        gl=field.sample(field.g,xx); kl=float(field.sample(field.K,xx))
        # Forecast depends only on the metric and histories available before revealing yy.
        p[t]=np.clip(expit(w@design(xx,hh,gl)+gain*old),EPS,1-EPS)
        a,b=eigen_bounds(field.g); interior=np.s_[1:-1,1:-1]
        _,det=inv2(field.g)
        K=field.K[interior]; area=np.sqrt(det[interior])
        rms=float(np.sqrt(np.sum(K*K*area)/np.sum(area)))
        stats.append([kl,rms,float(np.max(abs(K))),float(np.log(np.linalg.det(gl))*.5),
                      float(np.linalg.norm(gl-I)),a,b,float(np.max(abs(field.g[...,0,1]))),
                      field.last_T,field.last_Q])
        if capture:
            snapshots.append((field.g.copy(),field.K.copy()))
        new=(1-rate)*old+rate*(yy-p[t])
        old_ns,old_nr=field.steps,field.rejected
        field.advance(xx,w,hh,old,new,rate,gain,ricci,reinf,info)
        totalsteps+=field.steps-old_ns; totalreject+=field.rejected-old_nr
        accepted_min=min(accepted_min,field.min_seen); accepted_max=max(accepted_max,field.max_seen)
        old=new
    return p,np.array(stats),dict(steps=totalsteps,rejected_steps=totalreject,accepted_min=accepted_min,accepted_max=accepted_max),snapshots

def fit_augmented(p,feature,y,ntrain):
    # Same one extra train-only coefficient for curvature and metric-volume control.
    # All readouts use an identical archived field and never feed back into its dynamics.
    q=logit(np.clip(p,EPS,1-EPS))
    def objective(b):
        u=q[:ntrain]+b*feature[:ntrain]
        return np.mean(np.logaddexp(0,u)-y[:ntrain]*u)+.5*.03*b*b
    r=minimize_scalar(objective,bounds=(-4,4),method='bounded')
    if not r.success: raise RuntimeError('readout fit failed')
    return np.clip(expit(q+r.x*feature),EPS,1-EPS),float(r.x)

def verification(out):
    """Analytic curvature on conformal and non-diagonal pullback metrics."""
    rows=[]
    from gift_field import information_Q
    for n in [17,33,65]:
        F=Field(n,L=2)
        x,y=F.X[...,0],F.X[...,1]
        for case in ['conformal','curved non-diagonal pullback','flat non-diagonal pullback']:
            if case=='conformal':
                u=.15*np.cos(x)*np.cos(y); g=np.exp(2*u)[...,None,None]*I
            else:
                X=x+.2*np.sin(y); Y=y
                u=.15*np.cos(X)*np.cos(Y) if case.startswith('curved') else np.zeros_like(x)
                J=np.broadcast_to(I,(n,n,2,2)).copy(); J[...,0,1]=.2*np.cos(y)
                g=np.exp(2*u)[...,None,None]*np.einsum('...ki,...kj->...ij',J,J)
            exact=2*u*np.exp(-2*u)
            calc=connection(g,F.h)[-1]; sl=np.s_[2:-2,2:-2]
            delta=calc[sl]-exact[sl]
            rows.append(dict(case=case,n=n,dx=F.h,rmse=float(np.sqrt(np.mean(delta*delta))),
                             max_error=float(np.max(abs(delta)))))
        Q=information_Q(F.g,-.5*(x*x+y*y),F.h)
        df=F.X
        exact=np.einsum('...i,...j->...ij',df,df)+(2-x*x-y*y)[...,None,None]*I
        assert np.max(abs(Q[sl]-exact[sl]))<1e-10
        rhs,_=F.rhs(F.g,np.zeros_like(F.g),0.,0.)
        assert np.max(abs(rhs))==0.
        rhs,_=F.rhs(F.g,np.broadcast_to(I,F.g.shape),.4,0.)
        assert np.allclose(rhs[1:-1,1:-1],.4*I) and np.all(rhs[[0,-1]]==0)
    checks=pd.DataFrame(rows)
    for k,part in checks.groupby('case'):
        assert part.rmse.iloc[-1]<part.rmse.iloc[0] or part.rmse.max()<1e-10
    # An actual forced solve must develop a non-diagonal spatial field with nonzero K.
    F=Field(17); w=np.array([-.9,.8,-.3,.9,.65])
    for _ in range(8): F.advance(np.array([.5,.8]),w,np.array([.2,.1]),0,.1,.3,2.)
    assert np.max(np.abs(F.K[2:-2,2:-2]))>1e-5
    assert np.max(np.abs(F.g[...,0,1]))>1e-6
    assert np.allclose(F.g[[0,-1]],I) and np.allclose(F.g[:,[0,-1]],I)
    assert eigen_bounds(F.g)[0]>0
    out.mkdir(parents=True,exist_ok=True); checks.to_csv(out/'analytic_curvature_verification.csv',index=False)
    print('Analytic curvature and field tests PASS\n'+checks.to_string(index=False),flush=True)
    return checks

def bench(df,out,kind,threshold,n):
    N=len(df); nt=int(N*.5); nv=int(N*.7)
    y=df.y.to_numpy(int); groups=df.group.to_numpy()
    if nt<15 or nv-nt<5 or N-nv<6 or len(set(y[:nt]))<2 or len(set(y[nv:]))<2:
        raise ValueError('Insufficient chronological examples or target classes')
    x,h,scaler=preprocess(df,nt)
    w=train_utility(x[:nt],h[:nt],y[:nt])
    prevalence=float(np.clip(y[:nt].mean(),.01,.99))
    pred={}; grids=[]; selected=[]; rows=[]
    # Include the original homogeneous model as a secondary benchmark, independently tuned.
    for name in (*FOUR,MODELS[-1]):
        scores=[]
        for rate in RATES:
            for gain in GAINS:
                try:
                    if name==PDE:
                        p,_,_,_=pde_replay(x[:nv],h[:nv],y[:nv],groups[:nv],w,rate,gain,n)
                    else:
                        p,_=replay(name,x[:nv],h[:nv],y[:nv],groups[:nv],w,prevalence,rate,gain)
                    val=metrics(y[nt:nv],p[nt:nv])['log_loss']
                    scores.append((val,gain,rate))
                    grids.append(dict(model=name,rate=rate,gain=gain,validation_log_loss=val,status='ok'))
                except FloatingPointError as e:
                    grids.append(dict(model=name,rate=rate,gain=gain,validation_log_loss=np.nan,status=str(e)))
        if not scores: raise RuntimeError(f'All candidates failed: {name}')
        val,gain,rate=min(scores)
        selected.append(dict(model=name,rate=rate,gain=gain,validation_log_loss=val,utility_coefficients=5,
                             tuned_hyperparameters=2,candidates=25,valid_candidates=len(scores)))
        if name==PDE:
            p,S,counters,snap=pde_replay(x,h,y,groups,w,rate,gain,n,capture=True)
            params=(rate,gain)
        else: p,_=replay(name,x,h,y,groups,w,prevalence,rate,gain)
        pred[name]=p
        rows.append(dict(model=name,**metrics(y[nv:],p[nv:])))
        print(kind,name,'validation',round(val,6),'test',round(rows[-1]['log_loss'],6),'rate/gain',rate,gain,flush=True)
    rate,gain=params; p=pred[PDE]
    out.mkdir(parents=True,exist_ok=True)
    main=pd.DataFrame(rows[:4]); main.to_csv(out/'heldout_metrics.csv',index=False)
    pd.DataFrame(rows[4:]).to_csv(out/'homogeneous_reference.csv',index=False)
    pd.DataFrame(grids).to_csv(out/'validation_grid.csv',index=False)
    pd.DataFrame(selected).to_csv(out/'selected_parameters.csv',index=False)
    # Comparison in precisely the same dynamic field: the readouts do not alter dynamics.
    curv,bc=fit_augmented(p,np.tanh(S[:,0]/.10),y,nt)
    vol,bv=fit_augmented(p,np.tanh(S[:,3]/.10),y,nt)
    direct={'PDE metric only':p,'PDE + intrinsic K':curv,'PDE + local log volume (control)':vol}
    drows=[]
    for name,pp in direct.items():
        drows.append(dict(model=name,extra_coefficients=int(name!='PDE metric only'),
                          trained_coefficient=bc if name=='PDE + intrinsic K' else bv if name.startswith('PDE + local') else 0.,
                          **metrics(y[nv:],pp[nv:])))
    pd.DataFrame(drows).to_csv(out/'curvature_readout.csv',index=False)
    # Mechanistic ablations, locked PDE-selected rate and gain.
    ab=[]
    for name,r,tr,q in [('no Ricci-DeTurck block',False,True,True),('R only',True,True,False),
                        ('Q only',True,False,True),('no sources',True,False,False)]:
        pp,ss,_,_=pde_replay(x,h,y,groups,w,rate,gain,n,ricci=r,reinf=tr,info=q)
        ab.append(dict(model=name,mean_abs_local_K=float(np.mean(abs(ss[nv:,0]))),
                       spatial_K_rms_mean=float(np.mean(ss[nv:,1])),**metrics(y[nv:],pp[nv:])))
        if name=='no sources':
            fixed,_=replay(MODELS[2],x,h,y,groups,w,prevalence,rate,gain)
            assert np.allclose(pp,fixed,atol=1e-10) and np.max(abs(ss[:,0]))<1e-12
    ab.insert(0,dict(model='full PDE',mean_abs_local_K=float(np.mean(abs(S[nv:,0]))),
                     spatial_K_rms_mean=float(np.mean(S[nv:,1])),**metrics(y[nv:],p[nv:])))
    pd.DataFrame(ab).to_csv(out/'pde_ablation.csv',index=False)
    # Reference probabilities independent of the current test outcomes.
    frozen=np.clip(expit(np.stack([design(xx,hh) for xx,hh in zip(x,h)])@w),EPS,1-EPS)
    ref={'Train prevalence':np.full(N,prevalence),'Frozen common utility':frozen}
    pd.DataFrame([dict(model=k,**metrics(y[nv:],v[nv:])) for k,v in ref.items()]).to_csv(out/'simple_reference.csv',index=False)
    # Paired block intervals; conditional exploratory, not a prospective causal test.
    ci=[]
    pairs=[(PDE,k,p,pred[k]) for k in (*MODELS[:3],MODELS[-1])]
    pairs.extend([('PDE + intrinsic K','PDE metric only',curv,p),
                  ('PDE + intrinsic K','PDE + local log volume',curv,vol)])
    for a,b,pa,pb in pairs:
        mean,lo,hi=paired_ci(losses(y[nv:],pa[nv:]),losses(y[nv:],pb[nv:]),groups[nv:])
        ci.append(dict(comparison=f'{a} minus {b}',log_loss_difference=mean,ci_low=lo,ci_high=hi))
    pd.DataFrame(ci).to_csv(out/'paired_block_bootstrap.csv',index=False)
    # Validation-only secondary alert thresholds for the four primary models.
    alerts=[]
    for key in FOUR:
        pp=pred[key]; ths=np.linspace(.10,.90,17)
        th=.5 if len(set(y[nt:nv]))<2 else min(ths,key=lambda q:(-metrics(y[nt:nv],pp[nt:nv],q)['balanced_accuracy'],abs(q-.5),q))
        alerts.append(dict(model=key,threshold=float(th),**metrics(y[nv:],pp[nv:],th)))
    pd.DataFrame(alerts).to_csv(out/'validation_threshold_metrics.csv',index=False)
    # Prefix/causality checks with frozen train utility and selected parameters.
    prefix,_,_,_=pde_replay(x[:nv],h[:nv],y[:nv],groups[:nv],w,rate,gain,n)
    assert np.allclose(prefix,p[:nv])
    flipped=y.copy(); flipped[nv:]=1-flipped[nv:]
    pp,_,_,_=pde_replay(x,h,flipped,groups,w,rate,gain,n)
    assert np.allclose(pp[:nv+1],p[:nv+1])
    assert np.all(S[:,5]>0) and all(np.allclose(g[[0,-1]],I) and np.allclose(g[:,[0,-1]],I) for g,K in snap)
    # Numerical resolution check with the exact same parameters, no further tuning.
    conv=[]
    for nn,cap in [(n,.09),(n,.045),(25 if n<25 else n+8,.045),(33 if n<33 else n+16,.045)]:
        if nn==n and cap==.09: pp,ss=p,S
        else: pp,ss,_,_=pde_replay(x,h,y,groups,w,rate,gain,nn,cap)
        # Locked curvature coefficient, fit only on primary-grid train states.
        pc=np.clip(expit(logit(pp)+bc*np.tanh(ss[:,0]/.10)),EPS,1-EPS)
        conv.append(dict(grid=nn,step_cap=cap,test_log_loss=metrics(y[nv:],pp[nv:])['log_loss'],
                         curvature_readout_log_loss_locked_coef=metrics(y[nv:],pc[nv:])['log_loss'],
                         curvature_readout_probability_mae_vs_primary=float(np.mean(abs(pc[nv:]-curv[nv:]))),
                         test_brier=metrics(y[nv:],pp[nv:])['brier'],
                         probability_mae_vs_primary=float(np.mean(abs(pp[nv:]-p[nv:]))),
                         local_K_mae_vs_primary=float(np.mean(abs(ss[nv:,0]-S[nv:,0]))),
                         mean_abs_local_K=float(np.mean(abs(ss[nv:,0])))))
    pd.DataFrame(conv).to_csv(out/'resolution_check.csv',index=False)
    output=df.copy(); output['split']=np.where(np.arange(N)<nt,'train',np.where(np.arange(N)<nv,'validation','test'))
    for key,pp in pred.items(): output[key]=pp
    output['PDE with signed Gaussian curvature readout']=curv; output['PDE with metric volume readout']=vol
    names=['local_K','spatial_K_rms','spatial_K_max_abs','local_log_volume','local_metric_distortion','min_eig','max_eig','max_abs_g12','T_rms_previous','Q_rms_previous']
    for j,k in enumerate(names): output[k]=S[:,j]
    output.to_csv(out/'predictions.csv',index=False)
    ax=np.linspace(-5,5,n)
    np.savez_compressed(out/'heldout_spatial_fields.npz',axis=ax,
        g=np.stack([g for g,K in snap[nv:]]),K=np.stack([K for g,K in snap[nv:]]),
        row_index=np.arange(nv,N),target=df.target.iloc[nv:].astype(str).to_numpy(dtype='U'))
    most=nv+np.argmax(S[nv:,1]); g,K=snap[most]
    fig,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
    for aa,arr,label in zip(axes[0],[g[...,0,0],g[...,0,1],g[...,1,1]],['g11','g12','g22']):
        im=aa.imshow(arr.T,origin='lower',extent=(-5,5,-5,5),cmap='viridis');aa.set_title(label);fig.colorbar(im,ax=aa)
    lim=max(np.max(abs(K[1:-1,1:-1])),1e-10)
    im=axes[1,0].imshow(K.T,origin='lower',extent=(-5,5,-5,5),cmap='coolwarm',vmin=-lim,vmax=lim);axes[1,0].set_title('Intrinsic Gaussian curvature K');fig.colorbar(im,ax=axes[1,0])
    axes[1,0].scatter(x[most,0],x[most,1],c='yellow',s=30,edgecolors='black')
    axes[1,1].plot(np.arange(nv,N),S[nv:,0],label='local K');axes[1,1].plot(np.arange(nv,N),S[nv:,1],label='spatial RMS K');axes[1,1].axhline(0,color='gray',lw=.5);axes[1,1].legend();axes[1,1].set_title('Held-out curvature');axes[1,1].set_xlabel('Chronological example index')
    b=axes[1,2].bar(['Bayes','RL','Fixed','PDE'],main.log_loss,color=['#7890a3','#7890a3','#7890a3','#2e7e78']);axes[1,2].bar_label(b,fmt='%.4f');axes[1,2].set_ylim(0,max(1,main.log_loss.max()*1.2));axes[1,2].set_title('Held-out log loss')
    for aa in axes[0]: aa.set_xlabel('Economic stress');aa.set_ylabel('Public signal')
    axes[1,0].set_xlabel('Economic stress');axes[1,0].set_ylabel('Public signal')
    fig.suptitle(f'{kind}: spatial metric before forecast | {df.target.iloc[most]}',fontsize=14)
    fig.savefig(out/'pde_curvature_results.png',dpi=170);plt.close(fig)
    metadata=dict(dataset=kind,threshold_pp=threshold,train=nt,validation=nv-nt,test=N-nv,
        positive_test=int(y[nv:].sum()),grid=n,domain=[-5,5],D_star=.12,interval=.45,
        eta=1-.35*gain,kappa=6*gain,rate=rate,gain=gain,steps=counters['steps'],
        rejected_steps=counters['rejected_steps'],min_eigenvalue=counters['accepted_min'],max_eigenvalue=counters['accepted_max'],
        max_abs_g12=float(S[:,7].max()),mean_abs_local_K=float(np.mean(abs(S[nv:,0]))),
        mean_spatial_K_rms=float(S[nv:,1].mean()),max_abs_K=float(S[nv:,2].max()),
        utility_coefficients=w.tolist(),scaler=scaler,readout_K_coef=bc,readout_volume_coef=bv,
        tests='analytic curvature, information tensor, flat stationary, forced spatial metric, prefix, causal ordering, no sources nesting, SPD, fixed boundaries passed',
        winner=main.sort_values('log_loss').iloc[0].model)
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    print('\n'+main.to_string(index=False)+'\n'+pd.DataFrame(drows).to_string(index=False),flush=True)
    print(pd.DataFrame(ab).to_string(index=False)+'\n'+pd.DataFrame(conv).to_string(index=False),flush=True)
    print('SUMMARY',json.dumps(metadata),flush=True)
    return main

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',choices=['all','cavari','wooldridge','custom'],default='all')
    ap.add_argument('--csv',type=Path);ap.add_argument('--threshold',type=float,default=2.)
    ap.add_argument('--grid',type=int,default=17);ap.add_argument('--out',type=Path,default=Path(__file__).parent/'results')
    ap.add_argument('--verify-only',action='store_true')
    a=ap.parse_args()
    if not 0<a.threshold<=100: ap.error('threshold must be in (0,100]')
    if a.grid<9 or a.grid%2==0: ap.error('grid must be odd and >=9')
    verification(a.out)
    if a.verify_only:return
    kinds=['cavari','wooldridge'] if a.dataset=='all' else [a.dataset]
    for kind in kinds:
        path=a.csv if kind=='custom' else Path(__file__).parent/'data'/(kind+'_approval.csv')
        if path is None:ap.error('--csv required for custom')
        bench(load_examples(path,kind,a.threshold),a.out/kind,kind,a.threshold,a.grid)
if __name__=='__main__':main()
