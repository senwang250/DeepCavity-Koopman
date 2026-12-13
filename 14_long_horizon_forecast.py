"""Step14: identical-origin, causal long-horizon POD and shared-VAE comparisons.
Uses previously frozen train-only POD/PCA/encoder; no new hyperparameter tuning.
Forecasts are autonomous after each origin. Nearwall only, provisional registration.
Run: python 14_long_horizon_forecast.py [--pod-only]
"""
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
import argparse, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'; FIG=ROOT/'figures'
TRAIN,VAL,END,FS=4900,5950,7000,700.0
HS=(1,5,10,25,50,100,150,200,300,400,500)
D,WIN,RIDGE,STRIDE=20,150,1e-6,25

def load_module(alias,filename):
    p=ROOT/filename
    spec=spec_from_file_location(alias,p); mod=module_from_spec(spec)
    spec.loader.exec_module(mod); return mod

def writecsv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)

def add(rows,method,t,h,pred,actual):
    e=np.asarray(pred,dtype=np.float64)-actual
    rows.append(dict(method=method,origin=int(t),horizon=int(h),mse_uv=float(np.mean(e*e)),
                     mse_u=float(np.mean(e[...,0]**2)),mse_v=float(np.mean(e[...,1]**2))))

def rollout(initial,k,b):
    state=initial.copy(); ret={}
    for step in range(1,max(HS)+1):
        state=state@k+b
        if step in HS:ret[step]=state.copy()
    return ret

def run(pod_only=False):
    RES.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
    with np.load(RES/'Step04_nearwall_0p1_sharedgrid.npz',allow_pickle=False) as f:
        truth=np.array(f['uv_star'],dtype=np.float32)
        fs=float(f['fs_hz'])
    assert truth.shape==(END,40,18,2) and abs(fs-FS)<1e-2
    # All methods use the same origins; no prediction reaches outside test interval.
    origins=np.arange(VAL,END-max(HS),STRIDE,dtype=int)
    if len(origins)==0: raise RuntimeError('No common valid origins')
    with np.load(RES/'Step12_nearwall_POD_trainonly.npz',allow_pickle=False) as f:
        pod_mean=np.array(f['mean'],dtype=np.float64)
        pod_basis=np.array(f['components'][:D],dtype=np.float64)
        coef=np.array(f['coefficients'][:,:D],dtype=np.float64)
    dmd=load_module('s12_long','12_pod_dmd_baseline.py')
    kfix,bfix=dmd.fit(coef[:TRAIN],RIDGE)
    # Original per-timepoint true PIV scale; raw velocity persistence is essential.
    actual=truth.astype(np.float64).reshape(END,-1)
    rows=[]
    for t in origins:
        local=dmd.fit(coef[t-WIN+1:t+1],RIDGE)
        fixed=rollout(coef[t],kfix,bfix)
        adapt=rollout(coef[t],*local)
        for h in HS:
            target=truth[t+h]
            add(rows,'raw_persistence',t,h,truth[t],target)
            add(rows,'train_mean',t,h,pod_mean.reshape(40,18,2),target)
            add(rows,'pod_fixed',t,h,(pod_mean+fixed[h]@pod_basis).reshape(40,18,2),target)
            add(rows,'pod_adaptive',t,h,(pod_mean+adapt[h]@pod_basis).reshape(40,18,2),target)
            add(rows,'pod_oracle',t,h,(pod_mean+coef[t+h]@pod_basis).reshape(40,18,2),target)
    if not pod_only:
        import torch
        torch.set_num_threads(2)
        arch=load_module('s05_long','05_beta_vae_train.py')
        # The two representations use their OWN training-only PCA and learned scalers.
        with np.load(RES/'Step11_shared_pca_trainonly.npz',allow_pickle=False) as f:
            wall=np.array(f['nearwall_pca'][:,:D],dtype=np.float64)
            center=np.array(f['center_pca'][:,:D],dtype=np.float64)
            basis=np.array(f['components'][:D],dtype=np.float32)
            center_lat_mean=np.array(f['mean'],dtype=np.float32)
        ck=torch.load(ROOT/'models'/'Step10_shared_betaVAE_best.pth',map_location='cpu',weights_only=True)
        if ck['architecture']!='FlowVAE40x18': raise ValueError('Unexpected shared checkpoint')
        model=arch.FlowVAE40x18(50).cpu().eval()
        model.load_state_dict(ck['model_state'],strict=True)
        mean=ck['mean'].cpu().numpy().astype(np.float32)
        std=ck['std'].cpu().numpy().astype(np.float32)
        koop=load_module('s08_long','08B_adaptive_koopman.py')
        ksrc=koop.fit(center[:TRAIN],RIDGE)
        ktgt=koop.fit(wall[:TRAIN],RIDGE)
        pending=[]
        for t in origins:
            kad=koop.fit(wall[t-WIN+1:t+1],RIDGE)
            bymethod={'shared_source_fixed':rollout(wall[t],*ksrc),
                      'shared_target_fixed':rollout(wall[t],*ktgt),
                      'shared_adaptive':rollout(wall[t],*kad)}
            for method,pred in bymethod.items():
                for h in HS:
                    pending.append((method,t,h,(pred[h].astype(np.float32)@basis+center_lat_mean)))
        with torch.inference_mode():
            for offset in range(0,len(pending),64):
                part=pending[offset:offset+64]
                zz=torch.from_numpy(np.stack([row[3] for row in part]))
                reconstructed=model.decode(zz).numpy().transpose(0,2,3,1)*std+mean
                for (name,t,h,_),value in zip(part,reconstructed):
                    add(rows,name,t,h,value,truth[t+h])
        print('Decoded shared-VAE predictions:',len(pending),flush=True)
    writecsv(RES/'Step14_long_horizon_origin_errors.csv',rows)
    methods=list(dict.fromkeys(r['method'] for r in rows))
    summary=[]
    for method in methods:
        for h in HS:
            r=[q for q in rows if q['method']==method and q['horizon']==h]
            if len(r)!=len(origins):raise ValueError('Mismatched origin count')
            summary.append(dict(method=method,horizon_frames=h,horizon_seconds=h/FS,
                                n_origins=len(origins),rmse_uv_Ulid=np.sqrt(np.mean([q['mse_uv'] for q in r])),
                                rmse_u_Ulid=np.sqrt(np.mean([q['mse_u'] for q in r])),
                                rmse_v_Ulid=np.sqrt(np.mean([q['mse_v'] for q in r]))))
    writecsv(RES/'Step14_long_horizon_summary.csv',summary)
    fig,ax=plt.subplots(figsize=(9.5,5.5))
    plotmethods=[('raw_persistence','Raw persistence'),('train_mean','Train-mean forecast'),
                 ('pod_fixed','POD fixed DMD'),('pod_adaptive','POD adaptive DMD'),
                 ('shared_target_fixed','Shared VAE fixed Koopman'),
                 ('shared_adaptive','Shared VAE adaptive Koopman')]
    for method,label in plotmethods:
        points=[r for r in summary if r['method']==method]
        if points:ax.plot([p['horizon_seconds'] for p in points],[p['rmse_uv_Ulid'] for p in points],marker='o',label=label)
    ax.set(xlabel='Forecast horizon (s)',ylabel='Physical velocity RMSE / U_lid',
           title=f'Nearwall long-horizon, strictly matched {len(origins)} test origins')
    ax.grid(alpha=.25);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(FIG/'Fig22_long_horizon_comparison.png',dpi=240);plt.close(fig)
    print(f'PASS Step14: {len(origins)} matched origins ({origins[0]} to {origins[-1]}), longest horizon={max(HS)}; no future updates.')
    print('CAUTION: New common origins: earlier 38-origin short-horizon scores are NOT directly comparable.')
    for h in (100,200,300,400,500):
        vals={r['method']:r['rmse_uv_Ulid'] for r in summary if r['horizon_frames']==h}
        print(f'h={h:3d} | persistence={vals["raw_persistence"]:.5f} | POD adaptive={vals["pod_adaptive"]:.5f}'+(f' | shared adaptive={vals["shared_adaptive"]:.5f}' if 'shared_adaptive' in vals else ''))
    print('Saved results/Step14_long_horizon_{origin_errors,summary}.csv and figures/Fig22_long_horizon_comparison.png')
    print('CAUTION: Shared VAE uses target TRAIN frames (not zero-shot), and spatial registration remains provisional.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pod-only',action='store_true');run(p.parse_args().pod_only)
