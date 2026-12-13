"""Step16: diagnose representation vs latent truncation vs forecast smoothing.
Run next to Steps 04,05,10,11,12,14,15. Requires local Step10 checkpoint.
No training, no test-driven parameter tuning, no future observations in forecasts.
"""
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'; FIG=ROOT/'figures'
HORIZONS=(200,300,500); D=20; WINDOW=150; RIDGE=1e-6; FS=700.0

def load_module(alias, file):
    spec=spec_from_file_location(alias, ROOT/file)
    obj=module_from_spec(spec); spec.loader.exec_module(obj); return obj

def save_rows(path, rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader();writer.writerows(rows)

def diagnostics(truth, pred):
    truth=np.asarray(truth,dtype=np.float64)
    pred=np.asarray(pred,dtype=np.float64)
    if truth.shape != (40,18,2) or pred.shape != truth.shape:
        raise ValueError(f'Unexpected maps: {truth.shape}, {pred.shape}')
    err=pred-truth
    # Only demean spatially, per velocity component.
    a=truth-truth.mean(axis=(0,1),keepdims=True)
    b=pred-pred.mean(axis=(0,1),keepdims=True)
    denom=np.linalg.norm(a)*np.linalg.norm(b)
    return dict(mse=float(np.mean(err**2)),
                corr=float(np.sum(a*b)/(denom+1e-15)),
                spatial_variance_ratio=float(np.mean(b*b)/(np.mean(a*a)+1e-15)),
                mean_bias_uv=float(np.linalg.norm(pred.mean((0,1))-truth.mean((0,1)))))

def main():
    torch.set_num_threads(2)
    RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    with np.load(RES/'Step04_nearwall_0p1_sharedgrid.npz',allow_pickle=False) as f:
        uv=np.asarray(f['uv_star'],dtype=np.float32)
    with np.load(RES/'Step11_shared_pca_trainonly.npz',allow_pickle=False) as f:
        pc_wall=np.asarray(f['nearwall_pca'][:,:D],dtype=np.float64)
        basis=np.asarray(f['components'][:D],dtype=np.float32)
        pcmean=np.asarray(f['mean'],dtype=np.float32)
    with np.load(RES/'Step11_nearwall_0p1_latent.npz',allow_pickle=False) as f:
        mu=np.asarray(f['mu'],dtype=np.float32)
    assert uv.shape==(7000,40,18,2) and mu.shape==(7000,50)
    ck=torch.load(ROOT/'models'/'Step10_shared_betaVAE_best.pth',map_location='cpu',weights_only=True)
    arch=load_module('arch_s16','05_beta_vae_train.py')
    net=arch.FlowVAE40x18(50).cpu().eval()
    net.load_state_dict(ck['model_state'],strict=True)
    avg=ck['mean'].detach().cpu().numpy().astype(np.float32)
    std=ck['std'].detach().cpu().numpy().astype(np.float32)
    koop=load_module('koop_s16','08B_adaptive_koopman.py')

    with (RES/'Step14_long_horizon_origin_errors.csv').open(encoding='utf-8',newline='') as f:
        prev=list(csv.DictReader(f))
    origins=sorted({int(r['origin']) for r in prev if r['method']=='raw_persistence' and int(r['horizon'])==500})
    if len(origins)!=22: raise ValueError(f'Expected 22 common origins, got {len(origins)}')
    pairs=[(t,h) for t in origins for h in HORIZONS]
    # Decode only the needed future states, not for producing a forecast. The oracle
    # methods intentionally read future frames, strictly as representation baselines.
    idx=np.array([t+h for t,h in pairs],dtype=int)
    zzfull=mu[idx]
    zz20=pc_wall[idx].astype(np.float32)@basis + pcmean
    predictions={}
    with torch.inference_mode():
        for label,lat in [('full_vae_oracle',zzfull),('pca20_oracle',zz20)]:
            out=[]
            for j in range(0,len(lat),64):
                im=net.decode(torch.from_numpy(np.ascontiguousarray(lat[j:j+64]))).numpy()
                out.append(im.transpose(0,2,3,1)*std+avg)
            predictions[label]=np.concatenate(out,axis=0)
    # Causal sliding-window operator at each test origin.
    forecast={}
    for t in origins:
        k,b=koop.fit(pc_wall[t-WINDOW+1:t+1],RIDGE)
        state=pc_wall[t].copy()
        for h in range(1,max(HORIZONS)+1):
            state=state@k+b
            if h in HORIZONS: forecast[(t,h)]=state.copy()
    zpred=np.stack([forecast[key].astype(np.float32)@basis+pcmean for key in pairs])
    with torch.inference_mode():
        out=[]
        for j in range(0,len(zpred),64):
            decoded=net.decode(torch.from_numpy(np.ascontiguousarray(zpred[j:j+64]))).numpy()
            out.append(decoded.transpose(0,2,3,1)*std+avg)
        predictions['adaptive_forecast']=np.concatenate(out,axis=0)

    rows=[]
    for i,(t,h) in enumerate(pairs):
        true=uv[t+h]
        methods={'raw_persistence':uv[t],
                 'full_vae_oracle':predictions['full_vae_oracle'][i],
                 'pca20_oracle':predictions['pca20_oracle'][i],
                 'adaptive_forecast':predictions['adaptive_forecast'][i]}
        for name,pred in methods.items():
            scores=diagnostics(true,pred)
            rows.append(dict(origin=int(t),horizon=int(h),method=name,**scores))
    save_rows(RES/'Step16_representation_dynamics_origin.csv',rows)

    summary=[]
    for h in HORIZONS:
        for name in ('raw_persistence','full_vae_oracle','pca20_oracle','adaptive_forecast'):
            group=[r for r in rows if r['horizon']==h and r['method']==name]
            summary.append(dict(horizon=h,method=name,n_origins=len(group),
                rmse=np.sqrt(np.mean([r['mse'] for r in group])),
                spatial_correlation=np.mean([r['corr'] for r in group]),
                spatial_variance_ratio=np.mean([r['spatial_variance_ratio'] for r in group]),
                mean_bias_uv=np.mean([r['mean_bias_uv'] for r in group])))
    save_rows(RES/'Step16_representation_dynamics_summary.csv',summary)

    fig,axes=plt.subplots(1,3,figsize=(15,4.4),constrained_layout=True)
    names={'raw_persistence':'Raw persistence','full_vae_oracle':'Full 50D VAE oracle',
           'pca20_oracle':'20D PCA + VAE oracle','adaptive_forecast':'20D adaptive forecast'}
    for name,label in names.items():
        sub=[r for r in summary if r['method']==name]
        x=np.array([r['horizon'] for r in sub])/FS
        axes[0].plot(x,[r['rmse'] for r in sub],'-o',label=label)
        axes[1].plot(x,[r['spatial_correlation'] for r in sub],'-o',label=label)
        axes[2].plot(x,[r['spatial_variance_ratio'] for r in sub],'-o',label=label)
    axes[0].set_ylabel('Velocity RMSE / U_lid')
    axes[1].set_ylabel('Spatial correlation (U and V)')
    axes[2].set_ylabel('Predicted / true spatial variance')
    axes[2].axhline(1,color='gray',lw=.8,ls='--')
    for ax in axes: ax.set_xlabel('Forecast horizon (s)');ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    fig.savefig(FIG/'Fig26_representation_vs_dynamics.png',dpi=220)
    plt.close(fig)

    print(f'PASS Step16: {len(origins)} origins x {len(HORIZONS)} horizons; Fig26 and 2 CSV files.')
    for h in HORIZONS:
        s={r['method']:r for r in summary if r['horizon']==h}
        print(f'h={h}: raw={s["raw_persistence"]["rmse"]:.5f}  full-VAE={s["full_vae_oracle"]["rmse"]:.5f}'
              f'  PCA20-oracle={s["pca20_oracle"]["rmse"]:.5f}'
              f'  adaptive={s["adaptive_forecast"]["rmse"]:.5f}')
    print('NOTE: oracle methods use TRUE FUTURE states, and are NOT forecasts.')
    print('NOTE: no exact MSE partition for nonlinear VAE; spatial variance is not turbulent kinetic energy.')
    print('NOTE: box-relative alignment provisional; only one test acquisition.')

if __name__=='__main__': main()
