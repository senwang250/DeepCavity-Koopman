"""NC revision, tasks 1 and 2. Run from original DDeepCavity-Koopman project.
No model training; uses original Step14/16 artifacts and fitting convention.
"""
from pathlib import Path
import argparse, csv, importlib.util
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

TRAIN, VAL, END, D, WIN, RIDGE = 4900, 5950, 7000, 20, 150, 1e-6
FS, UREF, L, MAXH = 700., .819, .1, 500
H = np.arange(1, MAXH+1)
REPORT = [1, 10, 25, 50, 100, 150, 200, 300, 400, 500]
LABELS = {'raw_persistence':'Raw persistence', 'train_mean':'Training mean',
          'local_mean':'Local 150-frame mean', 'equilibrium':'Koopman equilibrium',
          'shared_adaptive':'Adaptive VAE–Koopman', 'pod_adaptive':'Adaptive POD–DMD',
          'pca20_oracle':'20D reconstruction reference', 'full_vae_oracle':'50D reconstruction reference'}
COLORS = dict(zip(LABELS,['#555555','#999999','#4285a5','#9966a0','#d15b39','#41936e','#c3a04d','#a6b0bd']))
STATIC = ('raw_persistence','train_mean','local_mean','equilibrium')
MAIN = (*STATIC,'pod_adaptive','shared_adaptive')

def load_module(root, name):
    p=root/name
    spec=importlib.util.spec_from_file_location('nc_'+p.stem,p)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def write(path, rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def rollout(y,k,b):
    y=np.asarray(y,dtype=np.float64).copy(); out=[]
    for _ in H:
        y=y@k+b; out.append(y.copy())
    return np.stack(out)

def fixed_point(k,b):
    k=np.asarray(k,dtype=np.float64); b=np.asarray(b,dtype=np.float64).reshape(-1)
    a=np.eye(len(b))-k
    q=np.linalg.solve(a.T,b)
    rho=float(np.max(np.abs(np.linalg.eigvals(k))))
    residual=float(np.linalg.norm(q@k+b-q)/(1+np.linalg.norm(q)))
    if rho>=1 or residual>1e-8: raise ValueError(f'Unexpected equilibrium: rho={rho}, residual={residual}')
    return q,rho,residual,float(np.linalg.cond(a))

def contour_indices(x,y,bounds):
    a,b,c,d=bounds
    if not (x[0]<=a<b<=x[-1] and y[0]<=c<d<=y[-1]):
        raise ValueError(f'Contour must lie in actual ROI: x={x[[0,-1]]}, y={y[[0,-1]]}')
    i,j=[int(np.argmin(abs(x-t))) for t in (a,b)]
    k,l=[int(np.argmin(abs(y-t))) for t in (c,d)]
    if j-i<2 or l-k<2: raise ValueError('Contour too small')
    return i,j,k,l

def gamma(f,x,y,idx):
    # Coordinates are x/L and y/L; velocities are u/Uref,v/Uref.
    # CCW line integral, directly yields Gamma/(Uref L).
    i,j,k,l=idx
    trap=getattr(np,'trapezoid',None) or np.trapz
    return (trap(f[...,k,i:j+1,0],x[i:j+1],axis=-1)
            +trap(f[...,k:l+1,j,1],y[k:l+1],axis=-1)
            -trap(f[...,l,i:j+1,0],x[i:j+1],axis=-1)
            -trap(f[...,k:l+1,i,1],y[k:l+1],axis=-1))

def scores(p,t,mean):
    e=p-t; a=(t-mean).reshape(len(t),-1); b=(p-mean).reshape(len(t),-1)
    den=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    cor=np.divide(np.sum(a*b,axis=1),den,out=np.full(len(t),np.nan),where=den>1e-12)
    return np.mean(e*e,axis=(1,2,3)),cor

def draw(ax,x,series,keys):
    for k in keys:
        ax.plot(x,series[k],label=LABELS[k],color=COLORS[k],lw=2 if k=='shared_adaptive' else 1.4)
    ax.tick_params(direction='in',top=True,right=True)

def save(fig,figdir,name):
    fig.tight_layout(); fig.savefig(figdir/(name+'.png'),dpi=250); fig.savefig(figdir/(name+'.pdf')); plt.close(fig)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--contour',nargs=4,type=float,metavar=('XMIN','XMAX','YMIN','YMAX'),default=None,
                   help='Fixed rectangle in x/L,y/L. Default: preliminary training-mean contour; verify plot.')
    args=p.parse_args(); root=args.root.resolve(); res=root/'results'; out=res/'NC_stage1'; figdir=root/'figures'/'NC_stage1'
    out.mkdir(parents=True,exist_ok=True); figdir.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    with np.load(res/'Step04_nearwall_0p1_sharedgrid.npz',allow_pickle=False) as f:
        uv=f['uv_star'].astype(np.float64); x=f['x_rel_mm'].astype(float)/100; y=f['y_rel_mm'].astype(float)/100
        assert abs(float(f['fs_hz'])-FS)<.01
    assert uv.shape==(END,40,18,2) and len(x)==18 and len(y)==40
    assert np.isfinite(uv).all() and np.all(np.diff(x)>0) and np.all(np.diff(y)>0)
    with np.load(res/'Step11_shared_pca_trainonly.npz',allow_pickle=False) as f:
        pc=f['nearwall_pca'][:,:D].astype(np.float64); basis=f['components'][:D].astype(np.float32); pcmean=f['mean'].astype(np.float32)
    with np.load(res/'Step11_nearwall_0p1_latent.npz',allow_pickle=False) as f: mu=f['mu'].astype(np.float32)
    assert pc.shape==(END,D) and mu.shape==(END,50)
    ck=torch.load(root/'models'/'Step10_shared_betaVAE_best.pth',map_location='cpu',weights_only=True)
    net=load_module(root,'05_beta_vae_train.py').FlowVAE40x18(50).cpu().eval(); net.load_state_dict(ck['model_state'],strict=True)
    avg=ck['mean'].cpu().numpy().astype(np.float32); std=ck['std'].cpu().numpy().astype(np.float32)
    fit=load_module(root,'08B_adaptive_koopman.py').fit
    podfit=load_module(root,'12_pod_dmd_baseline.py').fit
    with np.load(res/'Step12_nearwall_POD_trainonly.npz',allow_pickle=False) as f:
        pm=f['mean'].astype(float); pb=f['components'][:D].astype(float); pc_pod=f['coefficients'][:,:D].astype(float)
    def decode(z):
        z=np.atleast_2d(z).astype(np.float32); out=[]
        with torch.inference_mode():
            for i in range(0,len(z),64):
                f=net.decode(torch.from_numpy(np.ascontiguousarray(z[i:i+64]))).numpy().transpose(0,2,3,1)*std+avg
                out.append(f)
        return np.concatenate(out).astype(np.float64)
    def decodepc(z): return decode(np.asarray(z,dtype=np.float32)@basis+pcmean)
    with (res/'Step14_long_horizon_origin_errors.csv').open(encoding='utf-8-sig',newline='') as f: old=list(csv.DictReader(f))
    origins=np.array(sorted({int(r['origin']) for r in old if r['method']=='raw_persistence' and int(r['horizon'])==500}))
    assert np.array_equal(origins,np.arange(VAL,END-MAXH,25)),origins
    prev={(r['method'],int(r['origin']),int(r['horizon'])):float(r['mse_uv']) for r in old}
    mean=uv[:TRAIN].mean(axis=0)
    # Provisional interior rectangle based on Fig. 2 and valid grid extent. Inspect mean-vector plot before publication.
    bounds=args.contour or [x[0]+.15*(x[-1]-x[0]),x[0]+.85*(x[-1]-x[0]),y[0]+.40*(y[-1]-y[0]),y[0]+.88*(y[-1]-y[0])]
    idx=contour_indices(x,y,bounds); i,j,k,l=idx
    print('Contour (x/L,y/L):',x[i],x[j],y[k],y[l], ' (preliminary)' if args.contour is None else '')
    fig,ax=plt.subplots(figsize=(4.5,8)); xx,yy=np.meshgrid(x,y)
    im=ax.pcolormesh(x,y,mean[...,0],cmap='RdBu_r',shading='auto',vmin=-np.max(abs(mean[...,0])),vmax=np.max(abs(mean[...,0])))
    ax.quiver(xx[::2,::2],yy[::2,::2],mean[::2,::2,0],mean[::2,::2,1],color='k',scale=1.5)
    ax.plot([x[i],x[j],x[j],x[i],x[i]],[y[k],y[k],y[l],y[l],y[k]],color='#cc8b00',lw=2)
    ax.set(xlabel='x/L (relative ROI)',ylabel='y/L (relative ROI)',aspect='equal',title='Training mean and fixed contour'); fig.colorbar(im,ax=ax,label='Mean u/Uref',shrink=.65)
    save(fig,figdir,'NC_C_fixed_contour')
    g_all=gamma(uv,x,y,idx); keys=tuple(LABELS); n=len(origins)
    mse={a:np.empty((n,MAXH)) for a in keys}; corr={a:np.empty((n,MAXH)) for a in keys}; g={a:np.empty((n,MAXH)) for a in keys}
    gtrue=np.empty((n,MAXH)); distances=np.empty_like(gtrue); latent_dist=np.empty_like(gtrue); audit=[]; maxdiff=0.
    for a,t in enumerate(origins):
        t=int(t); target=uv[t+H]; hist=uv[t-WIN+1:t+1].mean(axis=0)
        K,b=fit(pc[t-WIN+1:t+1],RIDGE); q,rho,rr,cond=fixed_point(K,b)
        z=rollout(pc[t],K,b); eq=decodepc(q)[0]; pred=decodepc(z)
        pp=rollout(pc_pod[t],*podfit(pc_pod[t-WIN+1:t+1],RIDGE))
        fields={'raw_persistence':uv[t], 'train_mean':mean, 'local_mean':hist, 'equilibrium':eq,
                'shared_adaptive':pred,'pod_adaptive':(pm+pp@pb).reshape(MAXH,40,18,2),
                'pca20_oracle':decodepc(pc[t+H]),'full_vae_oracle':decode(mu[t+H])}
        gtrue[a]=g_all[t+H]; distances[a]=np.sqrt(np.mean((pred-eq)**2,axis=(1,2,3)))
        latent_dist[a]=np.linalg.norm(z-q,axis=1)/(np.linalg.norm(pc[t]-q)+1e-15)
        for name,f in fields.items():
            f=np.broadcast_to(f,target.shape); mse[name][a],corr[name][a]=scores(f,target,mean); g[name][a]=gamma(f,x,y,idx)
            if name in ('raw_persistence','shared_adaptive','pod_adaptive'):
                for h in REPORT:
                    key=(name,t,h)
                    if key in prev: maxdiff=max(maxdiff,abs(mse[name][a,h-1]-prev[key]))
        audit.append(dict(origin=t,spectral_radius=rho,equilibrium_residual=rr,condition_number=cond,field_distance_h500=distances[a,-1],latent_relative_distance_h500=latent_dist[a,-1]))
        print(f'{a+1:02d}/{n} origin={t} rho={rho:.6f} equilibrium residual={rr:.2e}',flush=True)
    print('Max per-origin MSE difference vs Step14:',maxdiff)
    if maxdiff>1e-7: raise RuntimeError('Original Step14 MSE mismatch; inspect files before interpreting new analysis.')
    write(out/'equilibrium_audit.csv',audit)
    rmse={a:np.sqrt(v.mean(axis=0)) for a,v in mse.items()}; meanrmse={a:np.sqrt(v).mean(axis=0) for a,v in mse.items()}
    grmse={a:np.sqrt(np.mean((v-gtrue)**2,axis=0)) for a,v in g.items()}
    # Predict CHANGE relative to observed initial circulation; oracle initial representation errors remain visible.
    gi=g_all[origins,None]; gtchange=gtrue-gi
    denom=np.sqrt(np.mean(gtchange**2,axis=0)); gcorr={}
    for a,v in g.items():
        gcorr[a]=np.array([np.corrcoef(v[:,h]-gi[:,0],gtchange[:,h])[0,1] if np.std(v[:,h]-gi[:,0])>1e-12 and np.std(gtchange[:,h])>1e-12 else np.nan for h in range(MAXH)])
    fc={a:np.divide(np.nansum(v,axis=0),np.sum(np.isfinite(v),axis=0),out=np.full(MAXH,np.nan),where=np.sum(np.isfinite(v),axis=0)>0) for a,v in corr.items()}
    rows=[]
    for a in keys:
        for h in H:
            jh=h-1; rp=rmse['raw_persistence'][jh]; re=rmse['equilibrium'][jh]; gp=grmse['raw_persistence'][jh]; ge=grmse['equilibrium'][jh]
            rows.append(dict(method=a,horizon=int(h),time_s=h/FS,time_star=h*UREF/(FS*L),rmse_pooled=rmse[a][jh],mean_origin_rmse=meanrmse[a][jh],velocity_skill_persistence=1-rmse[a][jh]/rp,velocity_skill_equilibrium=1-rmse[a][jh]/re,gamma_rmse=grmse[a][jh],gamma_skill_persistence=1-grmse[a][jh]/gp if gp>0 else np.nan,gamma_skill_equilibrium=1-grmse[a][jh]/ge if ge>0 else np.nan,gamma_change_corr=gcorr[a][jh],fluctuation_corr=fc[a][jh],n_valid_corr=int(np.isfinite(corr[a][:,jh]).sum())))
    write(out/'summary_all_horizons.csv',rows)
    np.savez_compressed(out/'all_origins.npz',origins=origins,horizons=H,gamma_true=gtrue,gamma_initial=gi[:,0],gamma_piv=g_all,field_distance=distances,latent_distance=latent_dist,contour=np.array([x[i],x[j],y[k],y[l]]),**{f'mse_{a}':v for a,v in mse.items()},**{f'gamma_{a}':v for a,v in g.items()},**{f'corr_{a}':v for a,v in corr.items()})
    ts=H/FS; fig,ax=plt.subplots(1,2,figsize=(12,4.6)); draw(ax[0],ts,rmse,MAIN); draw(ax[1],ts,meanrmse,MAIN)
    for a,lab in zip(ax,['Pooled velocity RMSE / Uref','Mean origin velocity RMSE / Uref']):a.set(xlabel='Forecast horizon (s)',ylabel=lab)
    ax[0].legend(fontsize=8); save(fig,figdir,'NC_A_extended_Fig12')
    fig,ax=plt.subplots(1,2,figsize=(11,4.3)); ax[0].plot(ts,distances.mean(0),color=COLORS['shared_adaptive']); ax[0].set(xlabel='Forecast horizon (s)',ylabel='Forecast–equilibrium field RMSE / Uref')
    ax[1].plot(ts,latent_dist.mean(0),color=COLORS['shared_adaptive']); ax[1].set(xlabel='Forecast horizon (s)',ylabel='Relative latent distance to equilibrium'); save(fig,figdir,'NC_B_convergence')
    # Fixed, evenly spaced illustrative origins, no cherry-picking.
    fig,axs=plt.subplots(2,2,figsize=(12,7),sharex=True)
    for ax,a in zip(axs.flat,[0,7,11,21]):
        ax.plot(np.r_[0,ts],np.r_[gi[a,0],gtrue[a]],color='black',lw=2,label='PIV truth')
        draw(ax,ts,{b:v[a] for b,v in g.items()},('shared_adaptive','raw_persistence','equilibrium','local_mean','pca20_oracle'))
        ax.set(title=f'Origin {origins[a]}',xlabel='Forecast horizon (s)',ylabel='Gamma / (Uref L)')
    axs[0,0].legend(fontsize=7); save(fig,figdir,'NC_D_circulation_examples')
    fig,ax=plt.subplots(1,2,figsize=(12,4.6)); draw(ax[0],ts,grmse,(*STATIC,'shared_adaptive','pod_adaptive','pca20_oracle','full_vae_oracle'))
    draw(ax[1],ts,{a:1-grmse[a]/np.maximum(denom,1e-15) for a in keys},('shared_adaptive','equilibrium','local_mean','train_mean','pod_adaptive'))
    ax[0].set(xlabel='Forecast horizon (s)',ylabel='Circulation RMSE'); ax[1].set(xlabel='Forecast horizon (s)',ylabel='Circulation skill vs persistence'); ax[1].axhline(0,color='gray',lw=.8); ax[0].legend(fontsize=7); save(fig,figdir,'NC_E_circulation_skill')
    fig,ax=plt.subplots(figsize=(7.5,4.7)); draw(ax,ts,fc,('raw_persistence','local_mean','equilibrium','shared_adaptive','pod_adaptive','pca20_oracle','full_vae_oracle'))
    ax.axhline(0,color='gray',lw=.7); ax.set(xlabel='Forecast horizon (s)',ylabel='Temporal-mean-subtracted spatial correlation'); ax.legend(fontsize=8); save(fig,figdir,'NC_F_fluctuation_correlation')
    # Training-only autocorrelation; use overlap normalization and report first threshold crossings.
    z=g_all[:TRAIN]-g_all[:TRAIN].mean(); nl=1400; ac=np.array([np.dot(z[:len(z)-h],z[h:])/(len(z)-h) for h in range(nl+1)]); ac/=ac[0]
    fig,ax=plt.subplots(figsize=(7,4)); ax.plot(np.arange(nl+1)/FS,ac); ax.axhline(0,color='gray',lw=.7); ax.axhline(np.exp(-1),color='gray',lw=.7); ax.set(xlabel='Lag (s)',ylabel='Training circulation autocorrelation'); save(fig,figdir,'NC_G_circulation_acf')
    for thresh in (np.exp(-1),0.):
        hits=np.flatnonzero(ac<=thresh); print('ACF crossing',thresh,':',hits[0]/FS if len(hits) else 'not reached')
    np.savetxt(out/'circulation_acf.csv',np.c_[np.arange(nl+1)/FS,ac],delimiter=',',header='lag_seconds,acf',comments='')
    print('\nh | pooled persistence / adaptive / equilibrium | local mean | gamma adaptive / persistence / equilibrium | fluct corr adaptive')
    for h in REPORT:
        jh=h-1; print(f'{h:3d} | {rmse["raw_persistence"][jh]:.6f} / {rmse["shared_adaptive"][jh]:.6f} / {rmse["equilibrium"][jh]:.6f} | {rmse["local_mean"][jh]:.6f} | {grmse["shared_adaptive"][jh]:.6f} / {grmse["raw_persistence"][jh]:.6f} / {grmse["equilibrium"][jh]:.6f} | {fc["shared_adaptive"][jh]:.4f}')
    jh=-1; print('500-frame pooled skill vs persistence:',1-rmse['shared_adaptive'][jh]/rmse['raw_persistence'][jh]); print('500-frame mean-origin skill vs persistence:',1-meanrmse['shared_adaptive'][jh]/meanrmse['raw_persistence'][jh]); print('500-frame RMSE improvement split, pooled:',rmse['raw_persistence'][jh]-rmse['equilibrium'][jh],rmse['equilibrium'][jh]-rmse['shared_adaptive'][jh]); print('PASS: figures and CSV/NPZ in NC_stage1. Contour requires physical inspection; no independent-origin significance claimed.')

if __name__=='__main__': main()
