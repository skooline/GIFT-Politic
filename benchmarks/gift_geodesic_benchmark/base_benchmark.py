#!/usr/bin/env python3
"""Chronological four-model benchmark of aggregate political approval changes.

Not an individual-voter model, causal inference, or full nonlinear GIFT PDE solver.
All data are retrospective, public aggregate observations. No targeting.
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODELS = ("Bayesian Learning", "Reinforcement Learning", "GIFT Fixed Metric", "GIFT Evolving Metric")
RATES = (.05, .15, .30, .60, .90)
GAINS = (0., .25, .50, 1., 2.)
EPS = 1e-9
I2 = np.eye(2)

def load_examples(path, kind, threshold):
    """Target approval[t]-approval[t-1] <= -threshold. Forecast at origin t-1.
    Economic and report features use t-2 or earlier; approval history uses t-1.
    Exclude transitions between administrations and require 3 preceding rows.
    """
    d = pd.read_csv(path)
    if kind == 'cavari':
        a = d.APPROVE.to_numpy(float); group = d.PRESIDENT.to_numpy(int)
        label = [f'observation {j+1}' for j in range(len(d))]
        econ1 = d.UNRATE.to_numpy(float)
        econ2 = -d.UMCSENT.to_numpy(float)
        info = (d.MIP_MACROECONOMICS - d.MIP_FOREIGN).to_numpy(float)
    elif kind == 'wooldridge':
        d = d.sort_values(['year','month']).reset_index(drop=True)
        time = pd.PeriodIndex.from_fields(year=d.year, month=d.month, freq='M')
        if any(np.diff(time.asi8) != 1): raise ValueError('Non-consecutive months')
        a = d.approve.to_numpy(float); group = np.zeros(len(d), dtype=int)
        label = time.astype(str).tolist()
        econ1 = d.unemploy.to_numpy(float)
        econ2 = d.lrgasprice.to_numpy(float)
        info = np.r_[np.nan, np.diff(d.lsp500.to_numpy(float))]
    elif kind == 'custom':
        # Same schema and timing rules; group denotes uninterrupted ordered series.
        cols = ['label','group','approval','economic_stress_1','economic_stress_2','information_signal']
        if any(c not in d for c in cols): raise ValueError(f'Custom CSV requires {cols}')
        a = d.approval.to_numpy(float); group = d.group.astype(str).to_numpy()
        label = d.label.astype(str).tolist()
        econ1 = d.economic_stress_1.to_numpy(float)
        econ2 = d.economic_stress_2.to_numpy(float)
        info = d.information_signal.to_numpy(float)
    else: raise ValueError(kind)
    if not np.isfinite(a).all() or np.min(a)<0 or np.max(a)>100:
        raise ValueError('approval must be complete, percentages in [0,100]')
    rows=[]
    for t in range(3,len(a)):
        if not np.all(group[t-3:t+1] == group[t]): continue
        raw=np.array([econ1[t-2],econ2[t-2],info[t-2],a[t-1],a[t-1]-a[t-2]])
        if not np.isfinite(raw).all(): raise ValueError(f'Missing feature at row {t}')
        rows.append(dict(target=label[t], origin=label[t-1], macro_asof=label[t-2],
            group=str(group[t]), raw_index=t, approval_prev=a[t-1], approval=a[t],
            delta=a[t]-a[t-1], y=int(a[t]-a[t-1]<=-threshold),
            econ1=raw[0],econ2=raw[1],info=raw[2],level=raw[3],trend=raw[4]))
    return pd.DataFrame(rows)

def preprocess(df, ntrain):
    raw=df[['econ1','econ2','info','level','trend']].to_numpy(float)
    mean=raw[:ntrain].mean(axis=0); sd=raw[:ntrain].std(axis=0)
    sd=np.where(sd<1e-8,1.,sd)
    z=np.clip((raw-mean)/sd,-4,4)
    # Two standardized interaction coordinates: experienced economic stress, public signal.
    x=np.c_[z[:,:2].mean(axis=1),z[:,2]]
    h=z[:,3:]
    return x,h,{'mean':mean.tolist(),'sd':sd.tolist()}

def geometric_feature(x,g):
    # Common bounded utility readout; exact derivative used for T_R.
    a=np.linalg.solve(g,x)
    return a/math.sqrt(1+x@a)

def design(x,h,g=I2):
    return np.r_[1.,h,geometric_feature(x,g)]

def train_utility(x,h,y):
    Z=np.stack([design(xx,hh) for xx,hh in zip(x,h)])
    # identical five free coefficients and fixed L2 penalty for every model.
    reg=.03
    def obj(w):
        u=Z@w; p=expit(u)
        return (np.mean(np.logaddexp(0,u)-y*u)+.5*reg*(w[1:]@w[1:]),
                Z.T@(p-y)/len(y)+reg*np.r_[0.,w[1:]])
    r=minimize(obj,np.zeros(Z.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-12})
    if not r.success: raise RuntimeError(r.message)
    return r.x

def cov_tensor(w,x,g,p):
    # Cov(du_y)=p(1-p) d(U1-U0) tensor d(U1-U0), beta=1; h held fixed.
    A=np.linalg.inv(g); a=A@x; s=1+x@a
    grad=A@w[-2:]/math.sqrt(s) - (w[-2:]@a)*a/s**1.5
    return p*(1-p)*np.outer(grad,grad)

def info_tensor(x,mu,g):
    # f(x)=.5||x-(0,mu)||^2 + const. Spatially constant SPD g.
    # df = x-(0,mu); Hess f=I. Q = df df^T + (Delta_g f-||df||_g^2) g.
    df=x-np.array([0.,mu]); A=np.linalg.inv(g)
    return np.outer(df,df)+(np.trace(A)-df@A@df)*g

def bounded_tensor(t,scale):
    return t/(scale+np.linalg.norm(t,'fro'))

def spd_project(g):
    e,v=np.linalg.eigh((g+g.T)/2)
    return (v*np.clip(e,.5,2.))@v.T

def replay(model,x,h,y,groups,w,prevalence,rate,gain, use_r=True,use_q=True):
    """One-step prequential probabilities. Advance state only after each scored y.
    Utility parameters stay frozen. All methods see identical histories.
    For Evolving GIFT, covariance contrast uses same metric before/after feedback.
    Q acts for next interval after the report. No future report or outcome is accessed.
    """
    p=np.zeros(len(y)); stats=[]
    for t,(xx,hh,yy,group) in enumerate(zip(x,h,y,groups)):
        if t==0 or group!=groups[t-1]:
            prior_strength=4.
            aa0=prior_strength*prevalence; bb0=prior_strength*(1-prevalence)
            aa,bb=aa0,bb0; v=np.zeros(5); offset=0.; mu=0.; g=I2.copy()
        z=design(xx,hh,g if model==MODELS[3] else I2)
        base=float(w@z)
        if model==MODELS[0]:
            correction=float(logit(aa/(aa+bb))-logit(prevalence))
        elif model==MODELS[1]:
            correction=float(v@z)
        else:
            correction=offset
        prob=float(np.clip(expit(base+gain*correction),EPS,1-EPS)); p[t]=prob
        tr=0.; qr=0.; jr=0.
        eig=np.linalg.eigvalsh(g)
        if model==MODELS[0]:
            # Power-discount past evidence toward fixed Beta prior; Bernoulli likelihood.
            aa=aa0+(1-rate)*(aa-aa0)+yy
            bb=bb0+(1-rate)*(bb-bb0)+1-yy
        elif model==MODELS[1]:
            # Contextual delta-rule / RW-style policy adaptation; not causal Q-learning.
            v=(1-rate)*v+rate*(yy-prob)*z/float(z@z)
        else:
            new_offset=(1-rate)*offset+rate*(yy-prob)
            if model==MODELS[3]:
                after=float(expit(base+gain*new_offset))
                T=cov_tensor(w,xx,g,after)-cov_tensor(w,xx,g,prob)
                # Discounted Gaussian report (fixed precision approximation).
                new_mu=(1-rate)*mu+rate*xx[1]
                Q=info_tensor(xx,new_mu,g)
                J=Q-info_tensor(xx,mu,g)
                tr=float(np.linalg.norm(T,'fro')); qr=float(np.linalg.norm(Q,'fro'))
                jr=float(np.linalg.norm(J,'fro'))
                # Source-only local surrogate of Paper V with zero Ricci (constant in space).
                # Gain jointly scales both sources; ratio preset, not separately optimized.
                # 0.4 = 1-eta with 2D*=1, eta=0.6. Normalization, damping,
                # projection are numerical modeling choices, not paper PDE terms.
                source=(bounded_tensor(T,.025) if use_r else 0.) + .4*(bounded_tensor(Q,1.) if use_q else 0.)
                g=spd_project(g+.20*(-.25*(g-I2)+gain*source))
                mu=new_mu
            offset=new_offset
        stats.append([float(eig[0]),float(eig[1]),tr,qr,jr])
    return p,np.array(stats)

def losses(y,p): return -(y*np.log(p)+(1-y)*np.log1p(-p))
def metrics(y,p,threshold=.5):
    yh=p>=threshold; pos=y==1; neg=~pos
    recall=float(yh[pos].mean()) if pos.any() else np.nan
    specificity=float((~yh[neg]).mean()) if neg.any() else np.nan
    precision=float(y[yh].mean()) if yh.any() else np.nan
    return dict(log_loss=float(losses(y,p).mean()),brier=float(np.mean((p-y)**2)),
        accuracy=float(np.mean(yh==y)),balanced_accuracy=(recall+specificity)/2,
        decline_recall=recall,specificity=specificity,precision=precision,
        n=len(y),declines=int(y.sum()),predicted_declines=int(yh.sum()))

def paired_ci(a,b,groups,seed=20261222,B=4000,block=4):
    """Paired group-respecting moving-block bootstrap; exploratory conditional intervals."""
    diff=a-b; n=len(diff); rng=np.random.default_rng(seed)
    runs=np.split(np.arange(n),np.where(groups[1:]!=groups[:-1])[0]+1)
    blocks=[run[i:i+block] for run in runs for i in range(max(len(run)-block+1,1))]
    draws=[]
    for _ in range(B):
        ix=[]
        while len(ix)<n: ix.extend(blocks[rng.integers(len(blocks))])
        draws.append(diff[np.array(ix[:n])].mean())
    return float(diff.mean()),*np.quantile(draws,[.025,.975]).tolist()

def benchmark(df,out,kind,threshold):
    n=len(df); nt=int(n*.50); nv=int(n*.70)
    if nt<15 or nv-nt<5 or n-nv<6: raise ValueError('Need more chronological examples')
    y=df.y.to_numpy(int); groups=df.group.to_numpy()
    if len(set(y[:nt]))<2 or len(set(y[nv:]))<2: raise ValueError('Both classes required in train and test')
    x,h,scaler=preprocess(df,nt)
    w=train_utility(x[:nt],h[:nt],y[:nt])
    prevalence=float(np.clip(y[:nt].mean(),.01,.99))
    params=[]; candidates=[]; pred={}; diagnostics={}; metricrows=[]; alertrows=[]
    for model in MODELS:
        # Select using ONLY train+validation prefix, independent of held-out labels/features.
        grid=[]
        for rate in RATES:
            for gain in GAINS:
                prob,_=replay(model,x[:nv],h[:nv],y[:nv],groups[:nv],w,prevalence,rate,gain)
                score=metrics(y[nt:nv],prob[nt:nv])['log_loss']
                grid.append((score,gain,rate))
                candidates.append(dict(model=model,rate=rate,gain=gain,validation_log_loss=score))
        val,gain,rate=min(grid)
        params.append(dict(model=model,rate=rate,gain=gain,validation_log_loss=val,
                           utility_coefficients=5,tuned_hyperparameters=2,candidates=len(grid)))
        p,st=replay(model,x,h,y,groups,w,prevalence,rate,gain)
        pred[model]=p; diagnostics[model]=st
        metricrows.append(dict(model=model,**metrics(y[nv:],p[nv:])))
        # Secondary exploratory alert threshold, selected on validation only.
        # Fixed candidate grid and tie-break closest to .5, then smaller threshold.
        ths=np.linspace(.10,.90,17)
        if len(set(y[nt:nv]))==2:
            th=min(ths,key=lambda q:(-metrics(y[nt:nv],p[nt:nv],q)['balanced_accuracy'],abs(q-.5),q))
        else: th=.5
        alertrows.append(dict(model=model,threshold=float(th),
            validation_balanced_accuracy=metrics(y[nt:nv],p[nt:nv],th)['balanced_accuracy'],
            **metrics(y[nv:],p[nv:],th)))
    # Locked-parameter ablations are diagnostics, not extra contenders.
    ep=params[-1]; ablations=[]
    for name,r,q in [('R only',True,False),('Q only',False,True),('Neither',False,False)]:
        p,_=replay(MODELS[-1],x,h,y,groups,w,prevalence,ep['rate'],ep['gain'],r,q)
        ablations.append(dict(model=name,**metrics(y[nv:],p[nv:])))
    # Transparent reference models; never used for four-way selection.
    baseprob=expit(np.stack([design(xx,hh) for xx,hh in zip(x,h)])@w)
    refs=[dict(model='Train prevalence',**metrics(y[nv:],np.full(n-nv,prevalence))),
          dict(model='Frozen common utility',**metrics(y[nv:],baseprob[nv:]))]
    result=pd.DataFrame(metricrows)
    best=result.sort_values('log_loss').iloc[0].model
    comparisons=[]
    for other in MODELS[:-1]:
        mean,lo,hi=paired_ci(losses(y[nv:],pred[MODELS[-1]][nv:]),losses(y[nv:],pred[other][nv:]),groups[nv:])
        comparisons.append(dict(comparison=f'Evolving minus {other}',log_loss_difference=mean,ci_low=lo,ci_high=hi))
    # Prefix and no-source tests (utility was estimated on train only).
    for model,par in zip(MODELS,params):
        p,_=replay(model,x[:nv],h[:nv],y[:nv],groups[:nv],w,prevalence,par['rate'],par['gain'])
        assert np.allclose(p,pred[model][:nv])
        yy=y.copy(); yy[nv:]=1-yy[nv:]
        pp,_=replay(model,x,h,yy,groups,w,prevalence,par['rate'],par['gain'])
        assert np.allclose(pp[:nv+1],pred[model][:nv+1])
    p0,_=replay(MODELS[-1],x,h,y,groups,w,prevalence,ep['rate'],ep['gain'],False,False)
    pf,_=replay(MODELS[2],x,h,y,groups,w,prevalence,ep['rate'],ep['gain'])
    assert np.allclose(p0,pf)
    assert np.min(diagnostics[MODELS[-1]][:,0])>=.5-1e-10
    assert np.max(diagnostics[MODELS[-1]][:,1])<=2.+1e-10
    out.mkdir(parents=True,exist_ok=True)
    result.to_csv(out/'heldout_metrics.csv',index=False)
    pd.DataFrame(alertrows).to_csv(out/'validation_threshold_metrics.csv',index=False)
    pd.DataFrame(params).to_csv(out/'selected_parameters.csv',index=False)
    pd.DataFrame(candidates).to_csv(out/'validation_grid.csv',index=False)
    pd.DataFrame(comparisons).to_csv(out/'paired_block_bootstrap.csv',index=False)
    pd.DataFrame(ablations).to_csv(out/'gift_ablation.csv',index=False)
    pd.DataFrame(refs).to_csv(out/'reference_metrics.csv',index=False)
    output=df.copy(); output['split']=np.where(np.arange(n)<nt,'train',np.where(np.arange(n)<nv,'validation','test'))
    for m in MODELS: output[m]=pred[m]
    for j,key in enumerate(['g_min_eigen','g_max_eigen','T_norm','Q_norm','J_norm']):
        output[key]=diagnostics[MODELS[-1]][:,j]
    output.to_csv(out/'predictions.csv',index=False)
    meta=dict(dataset=kind,decline_threshold_pp=threshold,train=nt,validation=nv-nt,test=n-nv,
              first_test_target=df.target.iloc[nv],last_test_target=df.target.iloc[-1],
              start_test_group=df.group.iloc[nv],end_test_group=df.group.iloc[-1],winner=best,
              train_decline_rate=prevalence,coefficients=w.tolist(),scaler=scaler,
              test_cases=int(n-nv),tests='passed: prefix/no-lookahead, zero-source nesting, SPD bounds')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    fig,axes=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
    labels=['Bayesian','RL','GIFT fixed','GIFT evolving']; colors=['#4b7390','#708a79','#99836b','#365e94']
    for ax,key,title in zip(axes.ravel(),['log_loss','brier','accuracy','balanced_accuracy'],
                            ['Log loss (lower is better)','Brier score (lower is better)',
                             'Decline-event accuracy (higher is better)','Balanced accuracy (higher is better)']):
        b=ax.bar(labels,result[key],color=colors); ax.bar_label(b,fmt='%.3f',padding=3)
        ax.set_ylim(0,max(1.0,float(result[key].max())*1.15)); ax.tick_params(axis='x',rotation=12)
        ax.set_title(title); ax.grid(axis='y',alpha=.2)
    fig.suptitle(f'{kind.title()} | Chronological held-out test (n={n-nv})',fontsize=15)
    fig.savefig(out/'heldout_comparison.png',dpi=170); plt.close(fig)
    print(kind,meta); print(result.to_string(index=False)); print(pd.DataFrame(comparisons).to_string(index=False))
    print('ablation:\n',pd.DataFrame(ablations).to_string(index=False))
    print('validation-selected alerts:\n',pd.DataFrame(alertrows).to_string(index=False))
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',choices=['all','cavari','wooldridge','custom'],default='all')
    ap.add_argument('--csv',type=Path,help='Custom aggregate time-series CSV (chronological rows)')
    ap.add_argument('--threshold',type=float,default=2.,help='Approval decline in percentage points')
    ap.add_argument('--out',type=Path,default=Path(__file__).parent/'results')
    args=ap.parse_args()
    if not 0<args.threshold<=100: ap.error('threshold must be in (0,100]')
    root=Path(__file__).parent/'data'
    kinds=['cavari','wooldridge'] if args.dataset=='all' else [args.dataset]
    for kind in kinds:
        path=args.csv if kind=='custom' else root/(kind+'_approval.csv')
        if path is None: ap.error('--csv required for custom')
        benchmark(load_examples(path,kind,args.threshold),args.out/kind,kind,args.threshold)
if __name__=='__main__': main()
