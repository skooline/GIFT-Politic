#!/usr/bin/env python3
"""GIFT geodesic-extension benchmark: same spatial PDE and chronology.

Frozen prospective metric snapshot, affine geodesic initialized using only
past interaction displacement. Compare equal-dimensional probability readouts.
Run: python gift_geodesic_benchmark.py --dataset all
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from base_benchmark import load_examples,preprocess,train_utility,design,losses,metrics,paired_ci,EPS
from gift_political_pde import pde_replay,fit_augmented
from geodesic_solver import MetricSpline,verify_geodesics

ROOT=Path(__file__).parent
# A priori horizon in affine (not calendar) units and past-displacement velocity cap.
HORIZON=1.; SPEED_CAP=.8
MODELS={
    'PDE metric only':(),
    'PDE + local K':('curvature',),
    'PDE + straight trajectory':('straight',),
    'PDE + geodesic trajectory':('geodesic',),
    'PDE + bending only':('bending',),
    'PDE + straight + K':('straight','curvature'),
    'PDE + straight + bending':('straight','bending'),
}
PRIMARY=['PDE + geodesic trajectory','PDE + local K','PDE + straight trajectory']

def trajectory_features(x,h,groups,indices,w,S,snap,max_step=.125,capture=False):
    rows=[]; data=[]
    for t,(z,hh,group,(g,K)) in enumerate(zip(x,h,groups,snap)):
        axis=np.linspace(-5,5,g.shape[0]);field=MetricSpline(axis,g)
        # The same initial velocity is used for both motion rules. Reset at gaps.
        reset=t==0 or group!=groups[t-1] or indices[t]!=indices[t-1]+1
        raw=np.zeros(2) if reset else z-x[t-1]
        v=field.velocity_cap(z,raw,HORIZON,SPEED_CAP)
        tau,path,vel,E,drift=field.solve(z,v,HORIZON,max_step=max_step)
        straight=z+tau[:,None]*v
        # Signed integrated directional derivative of the existing spatial utility:
        # integral du/dtau = U(endpoint,h_current)-U(origin,h_current).
        # Evaluate BOTH paths on the same interpolated metric field.
        def U(q):return float(w@design(q,hh,field.matrix(q)))
        base=U(z); geo=U(path[-1])-base; flat=U(straight[-1])-base
        bend=path[-1]-straight[-1]
        turn=np.nan if np.linalg.norm(v)<1e-12 else float(np.degrees(np.arctan2(
            v[0]*vel[-1,1]-v[1]*vel[-1,0],v@vel[-1])))
        rows.append(dict(curvature=float(S[t,0]),straight=flat,geodesic=geo,
            bending=geo-flat,x0=z[0],x1=z[1],raw_v0=raw[0],raw_v1=raw[1],
            v0=v[0],v1=v[1],terminal_v0=vel[-1,0],terminal_v1=vel[-1,1],
            straight_x0=straight[-1,0],straight_x1=straight[-1,1],
            endpoint_x0=path[-1,0],endpoint_x1=path[-1,1],bending_norm=float(np.linalg.norm(bend)),
            signed_turn_deg=turn,geodesic_length=float(HORIZON*np.sqrt(max(E[0],0.))),
            energy_rel_drift=drift,interpolant_min_eig=field.min_eig,reset=bool(reset),
            capped=bool(np.linalg.norm(raw)-np.linalg.norm(v)>1e-10)))
        if capture: data.append(dict(tau=tau,path=path,straight=straight,vel=vel,energy=E,g=g,K=K))
    return pd.DataFrame(rows),data

def scales_train(raw,ntrain):
    # Shared straight-motion scale for both trajectory scores. Other scales fitted
    # from train via RMS; tanh bounds extremes. No test normalization.
    rms=lambda name:max(float(np.sqrt(np.mean(raw[name].to_numpy()[:ntrain]**2))),1e-8)
    return dict(curvature=rms('curvature'),straight=rms('straight'),
                geodesic=rms('straight'),bending=rms('bending'))

def standardized(raw,scales):
    return {k:np.tanh(raw[k].to_numpy(float)/s) for k,s in scales.items()}

def fit_readout(p,feat,y,ntrain,keys):
    if not keys:return p.copy(),[]
    F=np.stack([feat[k] for k in keys],axis=1); q=logit(np.clip(p,EPS,1-EPS))
    # Same L2 coefficient .03 and box constraint [-4,4] for every readout term.
    def obj(b):
        u=q[:ntrain]+F[:ntrain]@b
        return (np.mean(np.logaddexp(0,u)-y[:ntrain]*u)+.5*.03*(b@b),
                F[:ntrain].T@(expit(u)-y[:ntrain])/ntrain+.03*b)
    opt=minimize(obj,np.zeros(len(keys)),jac=True,method='L-BFGS-B',bounds=[(-4,4)]*len(keys),
                 options={'ftol':1e-13,'gtol':1e-9,'maxiter':500})
    if not opt.success: raise RuntimeError(opt.message)
    return np.clip(expit(q+F@opt.x),EPS,1-EPS),opt.x.tolist()

def locked_predict(p,feat,keys,coeff):
    if not keys:return p
    F=np.stack([feat[k] for k in keys],axis=1)
    return np.clip(expit(logit(p)+F@coeff),EPS,1-EPS)

def path_forecast_scores(x,raw,groups,indices,nv):
    # Ex-post only: next observed lagged feature vector, never used in readouts.
    ts=[t for t in range(nv,len(x)-1) if groups[t+1]==groups[t] and indices[t+1]==indices[t]+1]
    if not ts:return []
    actual=x[np.array(ts)+1];initial=x[ts];d=actual-initial
    rows=[]
    for name,z in [('persistence',initial),
          ('straight (same capped v)',raw[['straight_x0','straight_x1']].to_numpy()[ts]),
          ('geodesic',raw[['endpoint_x0','endpoint_x1']].to_numpy()[ts])]:
        move=z-initial; den=np.linalg.norm(move,axis=1)*np.linalg.norm(d,axis=1)
        mask=den>1e-12; cos=(np.sum(move[mask]*d[mask],axis=1)/den[mask]) if np.any(mask) else np.array([])
        sq=np.sum((z-actual)**2,axis=1)
        rows.append(dict(model=name,n=len(ts),coordinate_rmse=float(np.sqrt(sq.mean())),
             mean_endpoint_error=float(np.mean(np.sqrt(sq))),mean_cosine_direction=float(cos.mean()) if len(cos) else np.nan,
             directional_cases=int(mask.sum()),direction_agreement=float((cos>0).mean()) if len(cos) else np.nan))
    return rows

def plot_sample(kind,out,df,raw,paths,nv,metricsdf):
    # A large-bending sample is selected by geometry, not outcome/prediction performance.
    k=nv+int(np.argmax(raw.bending_norm.iloc[nv:].to_numpy()))
    d=paths[k]; path=d['path']; line=d['straight']; K=d['K']
    fig,ax=plt.subplots(2,2,figsize=(12,9),layout='constrained')
    lim=max(np.max(abs(K)),1e-10)
    im=ax[0,0].imshow(K.T,origin='lower',extent=(-5,5,-5,5),cmap='coolwarm',vmin=-lim,vmax=lim,alpha=.85)
    ax[0,0].plot(*line.T,'--',color='black',lw=2,label='straight control')
    ax[0,0].plot(*path.T,color='#16c489',lw=2,label='geodesic')
    ax[0,0].scatter(*path[0],color='white',edgecolor='black',zorder=4,label='origin')
    ax[0,0].legend(loc='lower left');fig.colorbar(im,ax=ax[0,0],label='Gaussian K')
    ax[0,0].set(xlabel='Economic stress',ylabel='Public signal',title='Frozen GIFT metric | curvature map')
    ax[0,1].plot(*line.T,'--',color='black',label='straight')
    ax[0,1].plot(*path.T,color='#087e68',linewidth=2,label='geodesic')
    ax[0,1].scatter(*line[-1],marker='x',s=60,color='black');ax[0,1].scatter(*path[-1],s=35,color='#087e68')
    ax[0,1].set_aspect('equal',adjustable='datalim');ax[0,1].legend()
    ax[0,1].set(xlabel='Economic stress',ylabel='Public signal',title='Zoom: equal initial velocity and horizon')
    dev=path-line
    ax[1,0].plot(d['tau'],dev[:,0],label='Economic stress difference')
    ax[1,0].plot(d['tau'],dev[:,1],label='Public signal difference')
    ax[1,0].axhline(0,c='gray',lw=.6);ax[1,0].legend()
    ax[1,0].set(xlabel='Affine parameter',ylabel='Geodesic minus straight coordinate',title='Geometric deflection along path')
    names=['PDE','Local K','Straight','Geodesic','Bending']
    v=metricsdf.log_loss.iloc[:5].to_numpy();bars=ax[1,1].bar(names,v,color=['#9eadb8','#7d93b2','#8d98a0','#087e68','#c7926a'])
    ax[1,1].bar_label(bars,fmt='%.4f',padding=2,fontsize=9);ax[1,1].set_ylim(0,max(v)*1.18)
    ax[1,1].tick_params(axis='x',rotation=20);ax[1,1].set_title('Held-out Log Loss (lower is better)')
    fig.suptitle(f'{kind.title()} | max deflection snapshot: {df.target.iloc[k]} (not a typical case)',fontsize=14)
    fig.savefig(out/'geodesic_results.png',dpi=180);plt.close(fig)

def benchmark(kind,out):
    ref=ROOT/'reference'/kind; previous=json.loads((ref/'metadata.json').read_text())
    df=load_examples(ROOT/'data'/f'{kind}_approval.csv',kind,previous['threshold_pp'])
    N=len(df);nt=previous['train'];nv=nt+previous['validation']
    assert N==nv+previous['test']
    y=df.y.to_numpy(int);groups=df.group.to_numpy();indices=df.raw_index.to_numpy(int)
    x,h,scaler=preprocess(df,nt);w=train_utility(x[:nt],h[:nt],y[:nt])
    assert np.allclose(w,previous['utility_coefficients'])
    rate,gain,n=previous['rate'],previous['gain'],previous['grid']
    p,S,counters,snap=pde_replay(x,h,y,groups,w,rate,gain,n,capture=True)
    # Verify exact agreement with previously saved held-out field, before augmenting.
    prior=pd.read_csv(ref/'predictions.csv')
    archive=np.load(ref/'heldout_spatial_fields.npz',allow_pickle=False)
    assert np.allclose(p,prior['GIFT Evolving PDE'])
    assert np.allclose(S[:,0],prior.local_K)
    assert np.allclose(np.stack([g for g,K in snap[nv:]]),archive['g'])
    assert np.allclose(np.stack([K for g,K in snap[nv:]]),archive['K'])
    raw,paths=trajectory_features(x,h,groups,indices,w,S,snap,capture=True)
    scales=scales_train(raw,nt);feat=standardized(raw,scales)
    predictions={};coeffs={};scores=[];alerts=[]
    # All models prespecified; no choice of feature, grid or coefficient from test.
    for name,keys in MODELS.items():
        pp,b=fit_readout(p,feat,y,nt,keys);predictions[name]=pp;coeffs[name]=b
        scores.append(dict(model=name,extra_coefficients=len(b),train_log_loss=metrics(y[:nt],pp[:nt])['log_loss'],
             validation_log_loss=metrics(y[nt:nv],pp[nt:nv])['log_loss'],**metrics(y[nv:],pp[nv:])))
        th=.5 if len(set(y[nt:nv]))<2 else min(np.linspace(.1,.9,17),
            key=lambda q:(-metrics(y[nt:nv],pp[nt:nv],q)['balanced_accuracy'],abs(q-.5),q))
        alerts.append(dict(model=name,threshold=float(th),**metrics(y[nv:],pp[nv:],th)))
    # Legacy K model reproduces previous report; do not use it as the scaling-matched primary comparison.
    legacy,legacy_b=fit_augmented(p,np.tanh(S[:,0]/.1),y,nt)
    assert np.allclose(legacy,prior['PDE with signed Gaussian curvature readout'],atol=1e-8)
    scores.append(dict(model='PDE + local K (legacy scale)',extra_coefficients=1,
         train_log_loss=metrics(y[:nt],legacy[:nt])['log_loss'],validation_log_loss=metrics(y[nt:nv],legacy[nt:nv])['log_loss'],
         **metrics(y[nv:],legacy[nv:])))
    predictions['PDE + local K (legacy scale)']=legacy
    out.mkdir(parents=True,exist_ok=True)
    score=pd.DataFrame(scores);score.to_csv(out/'heldout_metrics.csv',index=False)
    pd.DataFrame(alerts).to_csv(out/'validation_threshold_metrics.csv',index=False)
    (out/'readout_parameters.json').write_text(json.dumps(dict(scales_train_only=scales,
         coeffs_train_only=coeffs,terms=MODELS,legacy_curvature_coefficient=legacy_b),indent=2))
    comparisons=[('PDE + geodesic trajectory','PDE + local K'),
       ('PDE + geodesic trajectory','PDE + local K (legacy scale)'),
       ('PDE + geodesic trajectory','PDE + straight trajectory'),
       ('PDE + geodesic trajectory','PDE metric only'),
       ('PDE + bending only','PDE metric only'),
       ('PDE + bending only','PDE + local K'),
       ('PDE + straight + bending','PDE + straight trajectory'),
       ('PDE + straight + bending','PDE + straight + K')]
    ci=[]
    for a,b in comparisons:
        mean,lo,hi=paired_ci(losses(y[nv:],predictions[a][nv:]),losses(y[nv:],predictions[b][nv:]),groups[nv:])
        ci.append(dict(comparison=f'{a} minus {b}',log_loss_diff=mean,ci_low=lo,ci_high=hi))
    pd.DataFrame(ci).to_csv(out/'paired_block_bootstrap.csv',index=False)
    pd.DataFrame(path_forecast_scores(x,raw,groups,indices,nv)).to_csv(out/'next_coordinate_diagnostic.csv',index=False)
    # Prefix and no-lookahead assertions: re-run truncated to first held-out prediction;
    # alter that outcome and future ones; features at the prediction origin unchanged.
    cutoff=nv+1
    pr,sr,_,sn=pde_replay(x[:cutoff],h[:cutoff],y[:cutoff],groups[:cutoff],w,rate,gain,n,capture=True)
    rr,_=trajectory_features(x[:cutoff],h[:cutoff],groups[:cutoff],indices[:cutoff],w,sr,sn)
    assert np.allclose(pr,p[:cutoff]) and np.allclose(rr[['curvature','geodesic','straight','bending']],raw[['curvature','geodesic','straight','bending']].iloc[:cutoff])
    flip=y[:cutoff].copy();flip[-1]=1-flip[-1]
    pflip,sflip,_,snflip=pde_replay(x[:cutoff],h[:cutoff],flip,groups[:cutoff],w,rate,gain,n,capture=True)
    assert np.allclose(pflip,pr) and np.allclose(snflip[-1][0],snap[nv][0])
    assert raw.energy_rel_drift.max()<2e-6
    # Resolution checks with original utility, rate, gain AND readout coefficients locked.
    conv=[]
    for nn,cap,ms in [(n,.09,.125),(n,.045,.0625),(25,.045,.125),(33,.045,.125)]:
        if nn==n and cap==.09:pr,sr,rr=p,S,raw
        else:
            pr,sr,_,sn=pde_replay(x,h,y,groups,w,rate,gain,nn,cap,capture=True)
            rr,_=trajectory_features(x,h,groups,indices,w,sr,sn,max_step=ms)
        ff=standardized(rr,scales)
        for a in ['PDE + local K','PDE + straight trajectory','PDE + geodesic trajectory','PDE + bending only','PDE + straight + bending']:
            pp=locked_predict(pr,ff,MODELS[a],coeffs[a])
            conv.append(dict(grid=nn,pde_step_cap=cap,geodesic_max_step=ms,model=a,
               log_loss=metrics(y[nv:],pp[nv:])['log_loss'],probability_mae_vs_primary=float(np.mean(abs(pp[nv:]-predictions[a][nv:]))),
               endpoint_mae_vs_primary=float(np.mean(np.linalg.norm(rr[['endpoint_x0','endpoint_x1']].to_numpy()[nv:]-raw[['endpoint_x0','endpoint_x1']].to_numpy()[nv:],axis=1))),
               mean_bending_norm=float(rr.bending_norm.iloc[nv:].mean())))
    pd.DataFrame(conv).to_csv(out/'resolution_check.csv',index=False)
    export=pd.concat([df,raw],axis=1)
    export['split']=np.where(np.arange(N)<nt,'train',np.where(np.arange(N)<nv,'validation','test'))
    for k,v in feat.items():export['scaled_'+k]=v
    for k,v in predictions.items():export[k]=v
    export.to_csv(out/'predictions_and_trajectories.csv',index=False)
    pp=paths[nv:]
    np.savez_compressed(out/'heldout_geodesics.npz',tau=pp[0]['tau'],
       axis=np.linspace(-5,5,n),path=np.stack([d['path'] for d in pp]),
       straight=np.stack([d['straight'] for d in pp]),velocity=np.stack([d['vel'] for d in pp]),
       energy=np.stack([d['energy'] for d in pp]),g=np.stack([d['g'] for d in pp]),
       K=np.stack([d['K'] for d in pp]),target=df.target.iloc[nv:].astype(str).to_numpy(dtype='U'))
    plot_sample(kind,out,df,raw,paths,nv,score)
    meta=dict(dataset=kind,threshold_pp=previous['threshold_pp'],train=nt,validation=nv-nt,test=N-nv,
         positive_test=int(y[nv:].sum()),grid=n,rate=rate,gain=gain,affine_horizon=HORIZON,speed_cap=SPEED_CAP,
         heldout_velocity_resets=int(raw.reset.iloc[nv:].sum()),heldout_capped=int(raw.capped.iloc[nv:].sum()),
         mean_bending_norm=float(raw.bending_norm.iloc[nv:].mean()),max_bending_norm=float(raw.bending_norm.iloc[nv:].max()),
         mean_abs_turn_deg=float(raw.signed_turn_deg.iloc[nv:].abs().mean()),energy_max_relative_drift=float(raw.energy_rel_drift.max()),
         min_spline_eigenvalue_sampled=float(raw.interpolant_min_eig.min()),
         archive_match=True,split_causality_checks='passed',
         caveat='Same two previously analyzed datasets; exploratory secondary test, not new independent validation.')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    print(kind,score[['model','log_loss','brier','accuracy','balanced_accuracy','decline_recall']].to_string(index=False),flush=True)
    print(pd.DataFrame(ci).to_string(index=False),flush=True)
    print(json.dumps(meta),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',choices=['all','cavari','wooldridge'],default='all')
    ap.add_argument('--out',type=Path,default=ROOT/'results');ap.add_argument('--verify-only',action='store_true')
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    tests=pd.DataFrame(verify_geodesics());tests.to_csv(a.out/'analytic_geodesic_verification.csv',index=False)
    print(tests.to_string(index=False),flush=True)
    if a.verify_only:return
    for kind in (['cavari','wooldridge'] if a.dataset=='all' else [a.dataset]):
        benchmark(kind,a.out/kind)
if __name__=='__main__':main()
