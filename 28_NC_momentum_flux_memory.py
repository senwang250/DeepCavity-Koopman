"""Final supervisor-requested nested comparison. Run next to Steps 24 and 26.
Same Level-slope ridge, chronological splits, native horizons and origins as Step26 common.
Only added covariates: instantaneous streamwise-averaged uv and its causal lags.
Lag set selected jointly on validation across six cases; no test-based tuning.
"""
from pathlib import Path
import argparse, csv, importlib.util, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LAG_SETS=[(0.,), (0.,.1), (0.,.25), (0.,.1,.25), (0.,.25,.5), (0.,.1,.25,.5), (.1,.25,.5)]
LINE_FRACTION=.95
RIDGE=.01

def load(path):
    s=importlib.util.spec_from_file_location('nc_'+path.stem,path); m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def write(path,rows):
    if rows:
        with path.open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def flux(uv,x,y,fraction=LINE_FRACTION):
    assert np.all(np.diff(x)>0) and np.all(np.diff(y)>0)
    yy=y[0]+fraction*(y[-1]-y[0]); k=int(np.searchsorted(y,yy)); assert 0<k<len(y)
    a=(yy-y[k-1])/(y[k]-y[k-1]); line=(1-a)*uv[:,k-1]+a*uv[:,k]
    trap=getattr(np,'trapezoid',None) or np.trapz
    return trap(line[...,0]*line[...,1],x,axis=1)/(x[-1]-x[0]),float(yy)

def design(level,slope,j,dt,lags):
    F=[level,slope]; offsets=[]
    for lag in lags:
        k=int(round(lag/dt)); offsets.append(k)
        z=np.full(len(j),np.nan); z[k:]=j[:len(j)-k]; F.append(z)
    return np.column_stack(F),offsets

def fit(F,g,level,t,H):
    # Identical endpoint of Step26 multi-output fit (same loss, rows and regularization).
    X=F[t]; assert np.isfinite(X).all() and np.max(t+H)<len(g)
    Y=g[t+H]-level[t]; mu=X.mean(0);sd=np.maximum(X.std(0),1e-12); Z=(X-mu)/sd;ym=Y.mean()
    b=np.linalg.solve(Z.T@Z+RIDGE*len(t)*np.eye(Z.shape[1]),Z.T@(Y-ym))
    return (mu,sd,ym,b)

def pred(F,level,model,t):
    mu,sd,ym,b=model;return level[t]+ym+((F[t]-mu)/sd)@b

def rmse(a,b):return float(np.sqrt(np.mean((a-b)**2)))
def skill(e,b):return float(1-e/b) if b>1e-15 else np.nan

def metrics(p,y):
    pos=y>0; neg=y<0
    return dict(rmse=rmse(p,y),mae=float(np.mean(abs(p-y))),bias=float(np.mean(p-y)),corr=float(np.corrcoef(p,y)[0,1]) if min(p.std(),y.std())>1e-12 else np.nan,balanced_accuracy=float(.5*(np.mean(p[pos]>0)+np.mean(p[neg]<0))) if pos.any() and neg.any() else np.nan,n_positive=int(pos.sum()),n_negative=int(neg.sum()))

def origins(n,tr,te,H,stride,nh,seg):
    lo,hi=(tr,te) if seg=='validation' else (te,n)
    return np.arange(max(lo,nh-1),hi-H,stride)

def prepare(nc,s26,re,plane,u,tr,te,uv,x,y,grid):
    g=nc.gamma(uv,x,y,nc.contour(x,y,nc.BOUNDS)); j,yy=flux(uv,x,y)
    dt=u/(s26.FS*s26.L); H=round(s26.MAX_COMMON_STAR/dt); stride=max(1,round(s26.STRIDE_STAR/dt))
    level,slope,nh=s26.features(g,dt); train=np.arange(nh-1,tr-H)
    assert train[-1]+H<tr
    va=origins(len(g),tr,te,H,stride,nh,'validation'); ts=origins(len(g),tr,te,H,stride,nh,'test')
    assert len(va)>0 and len(ts)>0 and va[-1]+H<te and ts[-1]+H<len(g)
    base,offs=design(level,slope,j,dt,()); bm=fit(base,g,level,train,H)
    # Independently reproduce the existing Step26 predictor before adding any flux.
    old,_=s26.train_predictors(g,level,slope,nh,tr,H)
    for seg,t in [('validation',va),('test',ts)]:
        t0,h,Y,ini,P=s26.predict(g,dt,tr,te,H,level,slope,nh,np.nan,old,seg)
        assert np.array_equal(t,t0)
        np.testing.assert_allclose(pred(base,level,bm,t),P['level_slope_regression'][:,-1],rtol=1e-9,atol=1e-11)
    options=[]
    for lags in LAG_SETS:
        F,off=design(level,slope,j,dt,lags);assert max(off)<=nh-1, (off,nh)
        options.append((F,fit(F,g,level,train,H),off))
    return dict(re=re,plane=plane,g=g,j=j,dt=dt,H=H,stride=stride,tr=tr,te=te,train=train,va=va,ts=ts,level=level,base=base,bm=bm,options=options,yy=yy,nh=nh,x0=float(x[0]),x1=float(x[-1]),y0=float(y[0]),y1=float(y[-1]),grid=grid,mean=uv[:tr].mean(0),x=x,y=y)

def predictions(c,t,idx):
    g=c['g'];level=c['level'];F,m,_=c['options'][idx];H=c['H']
    return g[t+H]-g[t], pred(c['base'],level,c['bm'],t)-g[t], pred(F,level,m,t)-g[t]

def save(fig,out,name):
    fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=220);fig.savefig(out/(name+'.pdf'));plt.close(fig)

def run(root):
    nc=load(root/'24_NC_physical_memory_audit.py');s26=load(root/'26_NC_causal_circulation_memory.py'); assert s26.RIDGE==RIDGE
    out=root/'NC_stage9_momentum_flux';out.mkdir(exist_ok=True)
    cases=[]
    for re,plane,u,tr,te,uv,x,y,grid in nc.dataset(root):
        c=prepare(nc,s26,re,plane,u,tr,te,uv,x,y,grid);cases.append(c)
        # If Step26 artifacts exist, verify same actual stored origins and prediction values.
        for seg,key in [('validation','va'),('test','ts')]:
            p=root/'NC_stage7_causal_memory'/f'{re}_{plane}_common_{seg}.npz'
            if p.exists():
                with np.load(p,allow_pickle=False) as a:
                    t=c[key]; assert np.array_equal(t,a['origins']); np.testing.assert_allclose(c['g'][t+c['H']],a['truth'][:,-1],atol=1e-10,rtol=1e-8); np.testing.assert_allclose(pred(c['base'],c['level'],c['bm'],t),a['level_slope_regression'][:,-1],atol=1e-10,rtol=1e-8)
        print('BASE VERIFIED',re,plane,'H',c['H'],'test origins',len(c['ts']),'line y/L',c['yy'],flush=True)
    cases.sort(key=lambda c:(c['re'],c['plane']))
    assert len(cases)==6
    # Select a SINGLE common lag pattern using validation only, equal weight to cases.
    vals=[]; lagrows=[]
    for k,lags in enumerate(LAG_SETS):
        ratios=[]
        for c in cases:
            y,b,p=predictions(c,c['va'],k);e0=rmse(b,y);e1=rmse(p,y);ratio=e1/max(e0,1e-15);ratios.append(ratio)
            lagrows.append(dict(candidate=k,lags_star=str(lags),Re=c['re'],plane=c['plane'],lag_frames=str(c['options'][k][2]),baseline_rmse=e0,flux_rmse=e1,ratio=ratio,n_origins=len(y)))
        vals.append(float(np.mean(ratios)))
    chosen=int(np.argmin(vals)); print('VALIDATION SELECTED',LAG_SETS[chosen],'mean RMSE ratio',vals[chosen],flush=True)
    write(out/'lag_validation.csv',lagrows);write(out/'lag_selection.csv',[dict(candidate=k,lags_star=str(l),mean_validation_rmse_ratio=vals[k],selected=k==chosen) for k,l in enumerate(LAG_SETS)])
    scores=[];detail=[];meta=[];test=[]
    fig,ax=plt.subplots(3,2,figsize=(11,9));geo,gax=plt.subplots(2,3,figsize=(10,8))
    for idx,c in enumerate(cases):
        re,pl=c['re'],c['plane']; H=c['H'];dt=c['dt'];g=c['g'];j=c['j']; F,m,off=c['options'][chosen]
        meta.append(dict(Re=re,plane=pl,grid=c['grid'],line_fraction=LINE_FRACTION,line_y_over_L=c['yy'],x_start=c['x0'],x_end=c['x1'],y_min=c['y0'],y_max=c['y1'],H=H,time_star=H*dt,history_frames=c['nh'],stride=c['stride'],lag_frames=str(off),train_origins=len(c['train']),validation_origins=len(c['va']),test_origins=len(c['ts']),flux_train_mean=float(j[:c['tr']].mean()),flux_train_std=float(j[:c['tr']].std())))
        for seg,key in [('validation','va'),('test','ts')]:
            t=c[key];y,b,p=predictions(c,t,chosen);base=rmse(b,y);pers=rmse(np.zeros_like(y),y)
            # Non-overlapping windows as descriptive sensitivity, not independent trials.
            keep=np.arange(0,len(t),int(np.ceil(H/c['stride'])))
            for name,a in [('persistence',np.zeros_like(y)),('gamma_history',b),('gamma_history_plus_flux',p)]:
                scores.append(dict(Re=re,plane=pl,segment=seg,method=name,horizon_frames=H,time_star=H*dt,n_origins=len(t),skill_vs_history=skill(rmse(a,y),base),skill_vs_persistence=skill(rmse(a,y),pers),nonoverlap_n=len(keep),nonoverlap_skill_vs_history=skill(rmse(a[keep],y[keep]),rmse(b[keep],y[keep])),**metrics(a,y)))
            for i,origin in enumerate(t):detail.append(dict(Re=re,plane=pl,segment=seg,origin=int(origin),target_frame=int(origin+H),origin_star=origin*dt,target_star=(origin+H)*dt,gamma_initial=g[origin],true_change=y[i],history_change=b[i],flux_change=p[i],J_now=j[origin]))
            if seg=='test':
                test.append((c,y,b,p)); a=ax.flat[idx];a.axhline(0,color='.65',lw=.8);a.plot(t*dt,y,color='black',lw=1.5,label='PIV change');a.plot(t*dt,b,color='#2877a6',lw=1.2,label='Circulation history');a.plot(t*dt,p,color='#c36c2e',lw=1.2,label='+ flux history');a.set(title=f'Re={re:,}, z/W={pl}',xlabel='Forecast issue time, t Uref/L',ylabel='Change in circulation')
                print(re,pl,'test RMSE',base,rmse(p,y),'gain',skill(rmse(p,y),base),'vs persistence',skill(rmse(p,y),pers),flush=True)
        np.savez_compressed(out/f'{re}_{pl}_predictions.npz',gamma=g,J=j,dt=dt,H=H,train_origins=c['train'],validation_origins=c['va'],test_origins=c['ts'],lag_frames=off,base_coeff=c['bm'][-1],flux_coeff=m[-1])
        a=gax.flat[idx];x,y=c['x'],c['y'];a.pcolormesh(x,y,c['mean'][...,0],shading='auto',cmap='RdBu_r');a.axhline(c['yy'],color='#e69f00',lw=2,label='Flux line');i,jj,k,l=nc.contour(x,y,nc.BOUNDS);a.plot([x[i],x[jj],x[jj],x[i],x[i]],[y[k],y[k],y[l],y[l],y[k]],color='black',lw=1);a.set(title=f'{re:,}, {pl}',xlabel='x/L (ROI)',ylabel='y/L (ROI)',aspect='equal')
    ax.flat[0].legend(fontsize=8);save(fig,out,'NC28_all_change_traces');save(geo,out,'NC28_flux_line_audit')
    # Main figure: all six error pairs + fixed illustrative trace at the already named 6225 origin.
    fig,axs=plt.subplots(2,2,figsize=(12,8));a=axs[0,0]; labels=[f"{c['re']//1000 if c['re']!=81900 else '81.9'}k\n{c['plane']}" for c,_,_,_ in test];xx=np.arange(len(test));e0=np.array([rmse(b,y) for c,y,b,p in test]);e1=np.array([rmse(p,y) for c,y,b,p in test]);ep=np.array([rmse(np.zeros_like(y),y) for c,y,b,p in test]);a.bar(xx-.25,ep,.24,label='Persistence',color='.72');a.bar(xx,e0,.24,label='Circulation history',color='#2877a6');a.bar(xx+.25,e1,.24,label='+ flux history',color='#c36c2e');a.set(xticks=xx,xticklabels=labels,ylabel='One-convective-time change RMSE');a.legend(fontsize=8)
    a=axs[0,1];gain=100*(1-e1/np.maximum(e0,1e-15));a.bar(xx,gain,color=np.where(gain>=0,'#2877a6','#c36c2e'));a.axhline(0,color='.3',lw=.8);a.set(xticks=xx,xticklabels=labels,ylabel='RMSE reduction vs circulation history (%)')
    c=next(c for c in cases if c['re']==81900 and c['plane']=='0.1'); t=c['ts'];dt=c['dt'];H=c['H'];g=c['g'];J=c['j'];o=6225
    # Use unchanged Step26 origins in the original 500-frame example plus prehistory.
    # Origin 6225 itself is not on the Step26 grid; the line marks the reference time only.
    tt=t[(t>=o-2*H)&(t+H<=o+500)];y,b,p=predictions(c,tt,chosen);a=axs[1,0];r=np.arange(tt[0],tt[-1]+H+1);a.plot((r-o)*dt,g[r],color='black',label='Measured circulation');a.plot((tt+H-o)*dt,g[tt]+b,color='#2877a6',label='History forecast');a.plot((tt+H-o)*dt,g[tt]+p,color='#c36c2e',label='+ flux forecast');a.axvline(0,color='.4',lw=.8);a.axvline(H*dt,color='.5',lw=.8,ls=':');a.set(xlabel='Target time relative to origin 6225 (convective units)',ylabel='Circulation',title='81,900 near wall: fixed example, same origins');a.legend(fontsize=7)
    a=axs[1,1];a.plot((tt-o)*dt,y,color='black',label='Measured future change');a.plot((tt-o)*dt,b,color='#2877a6',label='History forecast');a.plot((tt-o)*dt,p,color='#c36c2e',label='+ flux forecast');a.axhline(0,color='.7',lw=.8);a.axvline(0,color='.4',lw=.8);a.set(xlabel='Issue time relative to origin 6225 (convective units)',ylabel='One-convective-time change',title='Same example, aligned by forecast issue time');a.legend(fontsize=7)
    save(fig,out,'NC28_momentum_flux_comparison')
    # Save flux series and exact example predictions for interpretation of event timing.
    fig,a=plt.subplots(figsize=(8,3));a.plot((r-o)*dt,J[r],color='#c36c2e',lw=.8);a.axvline(0,color='.4');a.set(xlabel='Time relative to origin 6225 (convective units)',ylabel='J / Uref²',title='Measured near-opening momentum flux');save(fig,out,'NC28_origin6225_flux')
    write(out/'scores.csv',scores);write(out/'per_origin.csv',detail);write(out/'metadata.csv',meta)
    (out/'protocol.json').write_text(json.dumps(dict(baseline='Step26 level_slope_regression endpoint; same fit rows, ridge, preprocessing and origins',line_fraction=LINE_FRACTION,line_definition='95% of measured ROI height, interpolate velocity then average instantaneous uv over measured x interval; approximate near-opening line, verify geometry before physical claims',lag_sets=LAG_SETS,selection='minimize mean of six validation RMSE ratios; nonempty candidate sets; tie by list order; no test selection',selected_lags=LAG_SETS[chosen],horizon='nearest native frame to one convective unit',target='future Gamma minus observed current Gamma',trace='6225 fixed by supervisor; use unchanged Step26 origins within reference window, from 2H before to 500 frames after reference; vertical line is reference, not necessarily a forecast origin',notes='Previously inspected records; overlapping origins; descriptive only. No causal mechanism or independent significance inferred.'),indent=2),encoding='utf-8')
    print('PASS Step28:',out,flush=True)

def selftest():
    rng=np.random.default_rng(42);n=1000;x=np.linspace(0,1,18);y=np.linspace(0,3,39);uv=np.zeros((n,len(y),len(x),2));uv[...,0]=2;uv[...,1]=3;J,yy=flux(uv,x,y);np.testing.assert_allclose(J,6);assert abs(yy-2.85)<1e-12
    dt=.01;g=rng.normal(size=n);j=rng.normal(size=n);lev=rng.normal(size=n);sl=rng.normal(size=n);F,offs=design(lev,sl,j,dt,(0,.1,.5));assert offs==[0,10,50];np.testing.assert_allclose(F[200,2:],[j[200],j[190],j[150]])
    t=np.arange(50,600);H=100;model=fit(F,g,lev,t,H);p=pred(F,lev,model,np.array([700]));g2=g.copy();g2[701:]+=1000;j2=j.copy();j2[701:]+=1000;F2,_=design(lev,sl,j2,dt,(0,.1,.5));np.testing.assert_allclose(p,pred(F2,lev,model,np.array([700])))
    print('PASS synthetic flux, lag, causal forecast tests')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);ap.add_argument('--selftest',action='store_true');args=ap.parse_args();selftest() if args.selftest else run(args.root.resolve())
