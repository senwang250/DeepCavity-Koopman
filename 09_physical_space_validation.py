"""Step 09: Physical-space validation of fixed/adaptive Koopman on near-wall PIV.
Run beside Step 05/06/08B scripts. No training or test-set tuning.
Metrics use nondimensional u/U_lid,v/U_lid; horizons are open-loop.
"""
from pathlib import Path
import csv
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from importlib.util import spec_from_file_location, module_from_spec

ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'; FIG=ROOT/'figures'; FIG.mkdir(exist_ok=True)
TRAIN, VAL, END=4900,5950,7000
DIM, WIN, RIDGE=20,150,1e-6  # validation-selected in Step 08B: DO NOT tune on test
HS=[1,5,10,25,50,100]
STRIDE=25
FS=700.

def import_py(name,filename):
    spec=spec_from_file_location(name,str(ROOT/filename))
    if spec is None or spec.loader is None: raise RuntimeError(f'Cannot import {filename}')
    mod=module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

def main():
    torch.set_num_threads(2)
    model_api=import_py('step05_for_09','05_beta_vae_train.py')
    koop=import_py('step08b_for_09','08B_adaptive_koopman.py')
    cp=ROOT/'models'/'Step05_center_betaVAE_best.pth'
    checkpoint=torch.load(cp,map_location='cpu',weights_only=True)
    assert checkpoint['architecture']=='FlowVAE40x18' and int(checkpoint['latent_dim'])==50
    network=model_api.FlowVAE40x18(50).cpu()
    network.load_state_dict(checkpoint['model_state'],strict=True)
    network.eval()
    mean=checkpoint['mean'].detach().numpy() # (1,40,18,2), u/Ulid
    std=checkpoint['std'].detach().numpy() # (1,1,1,2)
    with np.load(RES/'Step04_nearwall_0p1_sharedgrid.npz',allow_pickle=False) as f:
        wall=np.array(f['uv_star'],dtype=np.float32)
    with np.load(RES/'Step06_pca_trainonly.npz',allow_pickle=False) as f:
        c=np.array(f['center_pca'][:,:DIM],dtype=np.float64)
        w=np.array(f['nearwall_pca'][:,:DIM],dtype=np.float64)
        basis=np.array(f['components'][:DIM],dtype=np.float32)
        latent_mean=np.array(f['mean'],dtype=np.float32)
    assert wall.shape==(7000,40,18,2) and c.shape==w.shape==(7000,DIM)
    assert np.isfinite(wall).all() and np.isfinite(w).all()
    source_fixed=koop.fit(c[:TRAIN],RIDGE)
    target_fixed=koop.fit(w[:TRAIN],RIDGE)
    origins=np.arange(VAL,END-max(HS),STRIDE,dtype=int)
    # Flatten all forecasts into one inference batch collection, avoiding repeated costly decoding.
    predicted=[]; truths=[]; labels=[]; frames=[]; horizons=[]
    methods=['persistence','source_fixed','target_fixed','adaptive','AE_oracle']
    for t in origins:
        ka,ba=koop.fit(w[t-WIN+1:t+1],RIDGE)
        latent_preds={
            'source_fixed':koop.forecast(w[t],*source_fixed,HS),
            'target_fixed':koop.forecast(w[t],*target_fixed,HS),
            'adaptive':koop.forecast(w[t],ka,ba,HS),
        }
        for h in HS:
            y=wall[t+h]
            # Physical persistence uses truly observed initial PIV field: strong fair reference.
            predicted.append(('persistence',t,h,wall[t].copy(),y))
            for method in ['source_fixed','target_fixed','adaptive']:
                zpc=np.asarray(latent_preds[method][h],dtype=np.float32)
                z50=zpc@basis+latent_mean # omitted PCs set to centre TRAIN mean
                predicted.append((method,t,h,z50,y))
            # Reconstruction-oracle floor: encoder applied to actual future field; not a forecast.
            predicted.append(('AE_oracle',t,h,None,y))

    # Oracle latent means from same fixed encoder; only valid future truth used for diagnostics.
    needed=sorted(set(t+h for t in origins for h in HS))
    oracle_latent={}
    with torch.inference_mode():
        for st in range(0,len(needed),64):
            inds=needed[st:st+64]
            raw=wall[inds]
            x=torch.from_numpy(np.ascontiguousarray(((raw-mean)/std).transpose(0,3,1,2)))
            mu,_=network.encode(x)
            for idx,z in zip(inds,mu.numpy()): oracle_latent[idx]=z

    report=[]
    # Iterate in groups to avoid large temporary images; predictions are in U/U_lid units.
    norm_denom=float(np.sqrt(np.mean(np.square(wall[:TRAIN]-mean))))
    norm_denom=max(norm_denom,1e-10)
    with torch.inference_mode():
        for i in range(0,len(predicted),64):
            sub=predicted[i:i+64]
            arr=[]; ids=[]
            for j,(method,t,h,pred,truth) in enumerate(sub):
                if method=='persistence': continue
                z=oracle_latent[t+h] if method=='AE_oracle' else pred
                arr.append(z);ids.append(j)
            if arr:
                zz=torch.from_numpy(np.asarray(arr,dtype=np.float32))
                decoded=network.decode(zz).cpu().numpy().transpose(0,2,3,1)*std+mean
                decoded_map={idx:decoded[k] for k,idx in enumerate(ids)}
            else: decoded_map={}
            for j,(method,t,h,pred,truth) in enumerate(sub):
                prediction=pred if method=='persistence' else decoded_map[j]
                delta=np.asarray(prediction,dtype=np.float64)-truth
                row={'model':method,'origin':t,'horizon_frames':h,'horizon_s':h/FS,
                     'mse_uv':float(np.mean(delta**2)),
                     'mse_u':float(np.mean(delta[...,0]**2)),
                     'mse_v':float(np.mean(delta[...,1]**2))}
                report.append(row)

    summary=[]
    for method in methods:
        for h in HS:
            rr=[r for r in report if r['model']==method and r['horizon_frames']==h]
            mm=float(np.mean([r['mse_uv'] for r in rr]))
            summary.append({'model':method,'horizon_frames':h,'horizon_s':h/FS,
                            'rmse_uv_Ulid':float(np.sqrt(mm)),
                            'nrmse_train_scale':float(np.sqrt(mm)/norm_denom),
                            'rmse_u_Ulid':float(np.sqrt(np.mean([r['mse_u'] for r in rr]))),
                            'rmse_v_Ulid':float(np.sqrt(np.mean([r['mse_v'] for r in rr]))),
                            'origins':len(rr)})
    with (RES/'Step09_physical_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=list(summary[0]));wr.writeheader();wr.writerows(summary)
    with (RES/'Step09_origin_errors.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=list(report[0]));wr.writeheader();wr.writerows(report)

    fig,ax=plt.subplots(figsize=(8.3,5))
    titles={'persistence':'Physical persistence','source_fixed':'Centre fixed','target_fixed':'Nearwall fixed',
            'adaptive':'Adaptive (150 frames)','AE_oracle':'AE reconstruction (not forecast)'}
    for method in methods:
        rr=[r for r in summary if r['model']==method]
        ax.plot([r['horizon_s'] for r in rr],[r['rmse_uv_Ulid'] for r in rr],marker='o',label=titles[method])
    ax.set(xlabel='Forecast horizon (s)',ylabel='Velocity RMSE / U_lid',
           title='Nearwall physical-space TEST; 20D Koopman and frozen beta-VAE')
    ax.grid(alpha=.25);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(FIG/'Fig15_physical_velocity_forecast.png',dpi=220);plt.close(fig)
    print(f'PASS Step09: {len(origins)} test origins, {len(report)} comparisons; parameters 20D/window150/ridge1e-6')
    for h in [10,50,100]:
        a={r['model']:r['rmse_uv_Ulid'] for r in summary if r['horizon_frames']==h}
        print(f'h={h}: adaptive={a["adaptive"]:.5f}; persistence={a["persistence"]:.5f}; source={a["source_fixed"]:.5f}; target={a["target_fixed"]:.5f}; AE_oracle={a["AE_oracle"]:.5f}')
    print('Saved results/Step09_physical_metrics.csv and figures/Fig15_physical_velocity_forecast.png')
    print('CAUTION: Not physically registered; compare only exploratory spatially-aligned fields, and do not equate AE oracle with forecasting.')

if __name__=='__main__':main()
