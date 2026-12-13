"""Final targeted circulation-only diagnostic. Run beside Step24 and original transfer helper.
No test-based parameter selection. All existing records already inspected: exploratory, not blind confirmation.
Native-frame forecasts evaluated at nearest common convective horizon; no resampling of targets.
"""
from pathlib import Path
import argparse, csv, importlib.util, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
FS=700.; L=.1; HISTORY_STAR=.5; MAX_COMMON_STAR=1.; RIDGE=.01; STRIDE_STAR=.1

def load(p):
    s=importlib.util.spec_from_file_location('nc24',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def write(path,rows):
    if rows:
        with path.open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def features(g,dt):
    # Strictly causal least-squares fit over a fixed convective interval.
    n=max(3,round(HISTORY_STAR/dt)+1); a=np.arange(1-n,1)*dt
    A=np.column_stack([np.ones(n),a]); weights=np.linalg.pinv(A)
    W=np.lib.stride_tricks.sliding_window_view(g,n)
    level=np.full(len(g),np.nan);slope=level.copy()
    level[n-1:],slope[n-1:]=(W@weights.T).T
    return level,slope,n

def train_predictors(g,level,slope,n,tr,H):
    t=np.arange(n-1,tr-H); assert len(t)>30
    Y=g[t[:,None]+np.arange(1,H+1)]-level[t,None]
    models={}
    for name,F in [('level_regression',level[:,None]),('level_slope_regression',np.column_stack([level,slope]))]:
        x=F[t];mu=x.mean(0);sd=x.std(0);sd=np.maximum(sd,1e-12);z=(x-mu)/sd
        ym=Y.mean(0);B=np.linalg.solve(z.T@z+RIDGE*len(t)*np.eye(z.shape[1]),z.T@(Y-ym))
        models[name]=(F,mu,sd,ym,B)
    return models,len(t)

def predict(g,dt,tr,te,H,level,slope,n,T,models,segment):
    lo,hi=(tr,te) if segment=='validation' else (te,len(g));stride=max(1,round(STRIDE_STAR/dt))
    t=np.arange(max(lo,n-1),hi-H,stride); h=np.arange(1,H+1); assert len(t)>0
    Y=g[t[:,None]+h]; ini=g[t,None];lev=level[t,None];sl=slope[t,None];tim=h[None,:]*dt
    expand=lambda x:np.broadcast_to(x,Y.shape).copy()
    P={'persistence':expand(ini),'recent7_mean':expand(np.array([g[i-6:i+1].mean() for i in t])[:,None]),
       'local_mean':expand(np.array([g[i-n+1:i+1].mean() for i in t])[:,None]),'fitted_level':expand(lev),
       'train_mean':expand(np.array([[g[:tr].mean()]]))}
    # ACF decay scale is only a heuristic for damping; not an optimal forecast horizon.
    if np.isfinite(T) and T>0: P['damped_local_trend']=lev+sl*T*(-np.expm1(-tim/T))
    for name,(F,mu,sd,ym,B) in models.items():P[name]=lev+ym+((F[t]-mu)/sd)@B
    return t,h,Y,ini,P

def rmse(a,b):return float(np.sqrt(np.mean((a-b)**2)))
def corr(a,b):
    a=np.ravel(a);b=np.ravel(b);return float(np.corrcoef(a,b)[0,1]) if min(a.std(),b.std())>1e-12 else np.nan

def score(P,Y,ini,dt,h,t,case,segment,protocol):
    static=['persistence','recent7_mean','local_mean','fitted_level','train_mean'];rows=[];bins=[]
    def calc(sl, name, A):
        y=Y[:,sl]; a=A[:,sl]; base={m:rmse(P[m][:,sl],y) for m in static};e=rmse(a,y); own={'damped_local_trend':'fitted_level','level_regression':'fitted_level','level_slope_regression':'level_regression'}.get(name)
        ref=rmse(P[own][:,sl],y) if own else np.nan
        act=(y-ini).mean(1); pred=(a-ini).mean(1);valid=abs(act)>1e-12; pos=valid&(act>0);neg=valid&(act<0)
        ba=.5*(np.mean(pred[pos]>0)+np.mean(pred[neg]<0)) if pos.any() and neg.any() else np.nan
        return dict(Re=case[0],plane=case[1],protocol=protocol,segment=segment,method=name,h_start=int(h[sl][0]),h_end=int(h[sl][-1]),t_end_star=float(h[sl][-1]*dt),n_origins=len(t),rmse=e,skill_persistence=1-e/base['persistence'] if base['persistence']>0 else np.nan,skill_best_static=1-e/min(base.values()) if min(base.values())>0 else np.nan,skill_matched_reference=1-e/ref if ref>0 else np.nan,change_corr=corr(act,pred),balanced_sign_accuracy=ba,n_positive=int(pos.sum()),n_negative=int(neg.sum()))
    for name,A in P.items():
        rows.append(calc(slice(None),name,A))
        # Bins of 0.25 convective units; shared within the case, no search for best bin.
        cuts=np.r_[0,np.flatnonzero(np.diff(np.floor((h*dt-1e-10)/.25)))+1,len(h)]
        for b,e in zip(cuts[:-1],cuts[1:]):bins.append(calc(slice(b,e),name,A))
    return rows,bins

def main(root):
    nc=load(root/'24_NC_physical_memory_audit.py');out=root/'NC_stage7_causal_memory';out.mkdir(exist_ok=True)
    rows=[];bins=[];meta=[];fig,axes=plt.subplots(3,2,figsize=(12,10));fig2,axes2=plt.subplots(1,2,figsize=(11,4));
    for re,plane,u,tr,te,uv,x,y,grid in nc.dataset(root):
        g=nc.gamma(uv,x,y,nc.contour(x,y,nc.BOUNDS));dt=u/(FS*L);level,slope,n=features(g,dt)
        ac=nc.acf(g[:tr],min(tr//3,1400));cross=nc.cross(ac,np.exp(-1));T=cross*dt if cross is not None else np.nan
        for protocol,H in [('common',round(MAX_COMMON_STAR/dt))]+([('extended_81900',700)] if re==81900 else []):
            models,nfit=train_predictors(g,level,slope,n,tr,H);meta.append(dict(Re=re,plane=plane,protocol=protocol,horizon=H,horizon_star=H*dt,history_frames=n,fit_origins=nfit,T1e_star=T,grid=grid))
            for seg in ['validation','test']:
                t,h,Y,ini,P=predict(g,dt,tr,te,H,level,slope,n,T,models,seg)
                r,b=score(P,Y,ini,dt,h,t,(re,plane),seg,protocol);rows+=r;bins+=b
                np.savez_compressed(out/f'{re}_{plane}_{protocol}_{seg}.npz',origins=t,horizons=h,t_star=h*dt,truth=Y,initial=ini,**P)
                print(re,plane,protocol,seg,'n=',len(t),'T1e*=',T,flush=True)
                for rr in r:
                    print(f"  {rr['method']:25s} RMSE={rr['rmse']:.6f} skill_p={rr['skill_persistence']:+.3f} skill_static={rr['skill_best_static']:+.3f} skill_matched={rr['skill_matched_reference']:+.3f}",flush=True)
                if seg=='test':
                    ax=axes[{53000:0,81900:1,85000:2}[re],int(plane=='0.5')] if protocol=='common' else axes2[int(plane=='0.5')]
                    for name in ['persistence','recent7_mean','fitted_level','train_mean','damped_local_trend','level_regression','level_slope_regression']:
                        if name in P:ax.plot(h*dt,np.sqrt(np.mean((P[name]-Y)**2,axis=0)),label=name,lw=1.2)
                    if np.isfinite(T):ax.axvline(T,color='gray',lw=.8) if T<=H*dt else None
                    ax.set(title=f'Re={re}, z/W={plane}',xlabel='t Uref/L',ylabel='Circulation RMSE');ax.tick_params(direction='in')
    for f,axs,name in [(fig,axes,'NC26_common'),(fig2,axes2,'NC26_extended')]:
        axs.flat[0].legend(fontsize=7);f.tight_layout();f.savefig(out/(name+'.png'),dpi=220);plt.close(f)
    write(out/'window_scores.csv',rows);write(out/'bin_scores.csv',bins);write(out/'metadata.csv',meta)
    (out/'protocol.json').write_text(json.dumps(dict(history_star=HISTORY_STAR,common_horizon_star=MAX_COMMON_STAR,extended_frames=700,ridge_per_sample=RIDGE,stride_star=STRIDE_STAR,notes='Fixed exploratory diagnostics on previously inspected data. No independent significance. Static envelope retrospective. Damped trend uses training ACF only. Nearest native frame horizons, not exact resampling. Scalar observable forecasts, not velocity fields.'),indent=2))
    print('PASS Step26:',out)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);main(ap.parse_args().root.resolve())
