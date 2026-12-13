"""Step 11B: matched physical-space comparison of original vs shared beta-VAE.
Use SAME origins, 20 PCA scores, ridge/window/horizons as Step09.
Every adaptive fit uses ONLY observations at or before forecast origin.
No re-training and no test selection. Both planes are independent acquisitions.
"""
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
import csv
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'; FIG=ROOT/'figures'; FIG.mkdir(exist_ok=True)
TRAIN,VAL,END=4900,5950,7000
DIM,WIN,RIDGE=20,150,1e-6
HS=[1,5,10,25,50,100]; STRIDE=25; FS=700.0

def module(name,path):
    spec=spec_from_file_location(name,ROOT/path)
    if spec is None or spec.loader is None: raise FileNotFoundError(path)
    mod=module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def load_run(name, checkpoint_file, pca_file, arch):
    ck=torch.load(ROOT/'models'/checkpoint_file,map_location='cpu',weights_only=True)
    if ck['architecture']!='FlowVAE40x18' or int(ck['latent_dim'])!=50:
        raise ValueError('Unexpected checkpoint architecture')
    model=arch.FlowVAE40x18(50).cpu().eval()
    model.load_state_dict(ck['model_state'],strict=True)
    mean=ck['mean'].cpu().numpy().astype('float32')
    std=ck['std'].cpu().numpy().astype('float32')
    with np.load(RES/pca_file,allow_pickle=False) as f:
        c=np.array(f['center_pca'][:,:DIM],dtype='float64')
        w=np.array(f['nearwall_pca'][:,:DIM],dtype='float64')
        basis=np.array(f['components'][:DIM],dtype='float32')
        pca_mean=np.array(f['mean'],dtype='float32')
    if c.shape!=w.shape!=(7000,DIM) or basis.shape!=(DIM,50) or pca_mean.shape!=(50,):
        raise ValueError('Invalid PCA files')
    return dict(label=name,model=model,mean=mean,std=std,center=c,wall=w,basis=basis,pca_mean=pca_mean)

def main():
    torch.set_num_threads(2)
    arch=module('vae_arch_step11b','05_beta_vae_train.py')
    koop=module('koop_step11b','08B_adaptive_koopman.py')
    runs=[load_run('center_only','Step05_center_betaVAE_best.pth','Step06_pca_trainonly.npz',arch),
          load_run('shared','Step10_shared_betaVAE_best.pth','Step11_shared_pca_trainonly.npz',arch)]
    with np.load(RES/'Step04_nearwall_0p1_sharedgrid.npz',allow_pickle=False) as f:
        truth=np.array(f['uv_star'],dtype='float32')
    if truth.shape!=(7000,40,18,2): raise ValueError('Unexpected PIV shape')
    origins=np.arange(VAL, END-max(HS), STRIDE,dtype=int)
    rows=[]
    # physical persistence: identical for either encoder, computed only once.
    for t in origins:
        for h in HS:
            delta=truth[t]-truth[t+h]
            rows.append(dict(representation='raw',method='persistence',origin=int(t),horizon=int(h),
                             mse_uv=float(np.mean(delta**2)),mse_u=float(np.mean(delta[...,0]**2)),
                             mse_v=float(np.mean(delta[...,1]**2))))
    for run in runs:
        c,w=run['center'],run['wall']
        src=koop.fit(c[:TRAIN],RIDGE); tgt=koop.fit(w[:TRAIN],RIDGE)
        info=[]
        for t in origins:
            adaptive=koop.fit(w[t-WIN+1:t+1],RIDGE)
            pred={'source_fixed':koop.forecast(w[t],*src,HS),
                  'target_fixed':koop.forecast(w[t],*tgt,HS),
                  'adaptive':koop.forecast(w[t],*adaptive,HS)}
            for method,pp in pred.items():
                for h in HS:
                    pc=pp[h].astype('float32')
                    z=pc@run['basis']+run['pca_mean']
                    info.append((method,int(t),int(h),z))
        with torch.inference_mode():
            for start in range(0,len(info),64):
                batch=info[start:start+64]
                z=torch.from_numpy(np.stack([p[3] for p in batch]))
                reconstruct=run['model'].decode(z).numpy().transpose(0,2,3,1)
                reconstruct=reconstruct*run['std']+run['mean']
                for (method,t,h,_),p in zip(batch,reconstruct):
                    delta=p-truth[t+h]
                    rows.append(dict(representation=run['label'],method=method,origin=t,horizon=h,
                                     mse_uv=float(np.mean(delta**2)),mse_u=float(np.mean(delta[...,0]**2)),
                                     mse_v=float(np.mean(delta[...,1]**2))))
        print('Decoded',run['label'],'test predictions:',len(info),flush=True)
    path=RES/'Step11B_matched_origin_errors.csv'
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary=[]
    for representation in ['raw','center_only','shared']:
        methods=['persistence'] if representation=='raw' else ['source_fixed','target_fixed','adaptive']
        for method in methods:
            for h in HS:
                a=[r for r in rows if r['representation']==representation and r['method']==method and r['horizon']==h]
                summary.append(dict(representation=representation,method=method,horizon_frames=h,
                                    horizon_seconds=h/FS,origins=len(a),
                                    rmse_uv_Ulid=np.sqrt(np.mean([r['mse_uv'] for r in a])),
                                    rmse_u_Ulid=np.sqrt(np.mean([r['mse_u'] for r in a])),
                                    rmse_v_Ulid=np.sqrt(np.mean([r['mse_v'] for r in a]))))
    with (RES/'Step11B_physical_comparison.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    fig,ax=plt.subplots(figsize=(9,5.2))
    choices=[('raw','persistence','Raw persistence'),('center_only','adaptive','Original VAE + adaptive'),
             ('shared','adaptive','Shared VAE + adaptive'),('center_only','target_fixed','Original VAE + wall fixed'),
             ('shared','target_fixed','Shared VAE + wall fixed')]
    for rep,method,label in choices:
        a=[r for r in summary if r['representation']==rep and r['method']==method]
        ax.plot([r['horizon_seconds'] for r in a],[r['rmse_uv_Ulid'] for r in a],marker='o',label=label)
    ax.set(xlabel='Forecast horizon (s)',ylabel='Physical velocity RMSE / U_lid',
           title='Near-wall TEST: matched Koopman comparison (20D, 150-frame window)')
    ax.grid(alpha=.25);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(FIG/'Fig19_shared_vs_original_Koopman.png',dpi=220);plt.close(fig)
    print('PASS Step11B: test origins=',len(origins),'; comparison saved.')
    for h in [10,50,100]:
        chosen=[r for r in summary if r['horizon_frames']==h]
        vals={(r['representation'],r['method']):r['rmse_uv_Ulid'] for r in chosen}
        print('h=%d | persistence=%.5f | old adaptive=%.5f | shared adaptive=%.5f | shared fixed=%.5f'%
              (h,vals['raw','persistence'],vals['center_only','adaptive'],vals['shared','adaptive'],vals['shared','target_fixed']))
    print('Outputs: results/Step11B_physical_comparison.csv, Step11B_matched_origin_errors.csv; figures/Fig19_shared_vs_original_Koopman.png')
    print('CAUTION: shared VAE uses target TRAIN data, not zero-shot; provisional physical registration. Fixed settings are ablation controls, not separately optimized.')

if __name__=='__main__': main()
