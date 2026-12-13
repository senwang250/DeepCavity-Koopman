"""Step06: frozen centre-trained beta-VAE latent diagnostics (CPU, no retraining).
Put beside 05_beta_vae_train.py; run using the SAME Python environment as Step05.
All figures and statistics are exploratory while cross-plane ROI registration is provisional.
"""
from pathlib import Path
import csv
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'; FIGURES=ROOT/'figures'; FIGURES.mkdir(exist_ok=True)
CHECKPOINT=ROOT/'models'/'Step05_center_betaVAE_best.pth'
SOURCES={'center_0p5':RESULTS/'Step04_center_0p5_sharedgrid.npz',
         'nearwall_0p1':RESULTS/'Step04_nearwall_0p1_sharedgrid.npz'}
N_TRAIN=4900; N_VAL=1050; BATCH=64

# Identical architecture as 05_beta_vae_train.py; do not duplicate or change model architecture.
from importlib.util import spec_from_file_location, module_from_spec
spec=spec_from_file_location('step05_model',str(ROOT/'05_beta_vae_train.py'))
if spec is None or spec.loader is None: raise RuntimeError('Cannot load Step05 architecture')
mod=module_from_spec(spec);spec.loader.exec_module(mod)
FlowVAE40x18=mod.FlowVAE40x18

def get_data(path):
    with np.load(path,allow_pickle=False) as f:
        data=f['uv_star'].astype(np.float32)
        hz=float(f['fs_hz']) if 'fs_hz' in f.files else 700.
    if data.shape!=(7000,40,18,2):
        raise ValueError(f'{path.name}: expected (7000,40,18,2), found {data.shape}')
    if not np.isfinite(data).all():raise ValueError(f'{path.name} has non-finite values')
    return data,hz

def main():
    torch.set_num_threads(2)
    if not CHECKPOINT.exists():
        raise FileNotFoundError('Missing trained Step05 checkpoint: '+str(CHECKPOINT))
    ckpt=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    if ckpt.get('architecture')!='FlowVAE40x18':
        raise ValueError('Checkpoint architecture does not match Step05')
    model=FlowVAE40x18(latent_dim=int(ckpt['latent_dim'])).cpu()
    model.load_state_dict(ckpt['model_state'],strict=True);model.eval()
    if int(ckpt['latent_dim'])!=50: raise ValueError('Expected 50 latent dimensions')
    mean=ckpt['mean'].detach().cpu().numpy().astype(np.float32)
    std=ckpt['std'].detach().cpu().numpy().astype(np.float32)
    if mean.shape!=(1,40,18,2) or std.shape!=(1,1,1,2):
        raise ValueError(f'Unexpected normalization shapes: {mean.shape}, {std.shape}')
    if (std<=0).any():raise ValueError('Non-positive training std')
    print(f'Loaded Step05 checkpoint (best epoch {ckpt.get("best_epoch","unknown")})',flush=True)

    summaries=[]; outputs={}
    for name,path in SOURCES.items():
        raw,hz=get_data(path)
        mu_out=np.empty((len(raw),50),dtype=np.float32)
        logvar_out=np.empty_like(mu_out)
        mse_frame=np.empty((len(raw),),dtype=np.float32)
        # Never fit any scaling to nearwall, validation or test sets.
        with torch.inference_mode():
            for st in range(0,len(raw),BATCH):
                chunk=np.ascontiguousarray(((raw[st:st+BATCH]-mean)/std).transpose(0,3,1,2))
                x=torch.from_numpy(chunk)
                mu,lv=model.encode(x)
                rec=model.decode(mu)
                en=st+len(chunk)
                mu_out[st:en]=mu.numpy(); logvar_out[st:en]=lv.numpy()
                mse_frame[st:en]=(rec-x).square().mean(dim=(1,2,3)).numpy()
        out=RESULTS/f'Step06_{name}_latent.npz'
        np.savez_compressed(out,mu=mu_out,logvar=logvar_out,
                            reconstruction_mse=mse_frame,fs_hz=np.float64(hz),
                            train_end=np.int32(N_TRAIN),val_end=np.int32(N_TRAIN+N_VAL))
        outputs[name]=(mu_out,logvar_out,mse_frame,hz)
        for split,a,b in [('train',0,N_TRAIN),('validation',N_TRAIN,N_TRAIN+N_VAL),('test',N_TRAIN+N_VAL,len(raw))]:
            summaries.append([name,split,b-a,float(mse_frame[a:b].mean()),float(np.sqrt(mse_frame[a:b].mean())),float(mu_out[a:b].std(axis=0).mean())])
        print(f'{name}: shape={mu_out.shape}, train/val/test MSE={[round(float(mse_frame[a:b].mean()),6) for a,b in [(0,4900),(4900,5950),(5950,7000)]]}; saved {out.name}',flush=True)
        del raw
    with (RESULTS/'Step06_reconstruction_summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['plane','split','frames','normalised_mse','normalised_rmse','mean_latent_mu_std']);writer.writerows(summaries)

    zc=outputs['center_0p5'][0]; zw=outputs['nearwall_0p1'][0]
    # PCA is trained ONLY on centre training latent means; then applied to all data.
    pca=PCA(n_components=50,svd_solver='full').fit(zc[:N_TRAIN])
    cumulative=np.cumsum(pca.explained_variance_ratio_)
    center_pc=pca.transform(zc); wall_pc=pca.transform(zw)
    np.savez_compressed(RESULTS/'Step06_pca_trainonly.npz',
                        components=pca.components_.astype(np.float32),mean=pca.mean_.astype(np.float32),
                        explained_variance_ratio=pca.explained_variance_ratio_.astype(np.float32),
                        center_pca=center_pc.astype(np.float32),nearwall_pca=wall_pc.astype(np.float32))
    k95=int(np.searchsorted(cumulative,0.95)+1)
    print(f'Centre-train PCA components for 95% variance: {k95}/50',flush=True)

    fig,ax=plt.subplots(figsize=(7,4))
    ax.plot(np.arange(1,51),cumulative,marker='.',ms=3)
    ax.axhline(.95,ls='--',color='gray');ax.axvline(k95,ls=':',color='gray')
    ax.set(xlabel='PCA components (fitted to centre train only)',ylabel='Cumulative latent variance',ylim=(0,1.02))
    ax.grid(alpha=.2);fig.tight_layout();fig.savefig(FIGURES/'Fig08_latent_PCA_variance.png',dpi=200);plt.close(fig)

    fig,axes=plt.subplots(2,1,figsize=(10,5),sharex=True)
    secs=np.arange(7000)/outputs['center_0p5'][3]
    for i,ax in enumerate(axes):
        ax.plot(secs,center_pc[:,i],label='Centre 0.5',lw=.8)
        ax.plot(secs,wall_pc[:,i],label='Nearwall 0.1',lw=.8,alpha=.75)
        ax.axvline(N_TRAIN/700,ls='--',color='gray',lw=.8)
        ax.axvline((N_TRAIN+N_VAL)/700,ls=':',color='gray',lw=.8)
        ax.set_ylabel(f'PC{i+1} score');ax.grid(alpha=.2)
    axes[0].legend();axes[1].set_xlabel('Time within each acquisition (s)')
    fig.tight_layout();fig.savefig(FIGURES/'Fig09_latent_PC_timeseries.png',dpi=200);plt.close(fig)

    fig,ax=plt.subplots(figsize=(7,4))
    for label,dat in [('Centre validation',outputs['center_0p5'][2][4900:5950]),('Centre test',outputs['center_0p5'][2][5950:]),('Nearwall test',outputs['nearwall_0p1'][2][5950:])]:
        ax.plot(np.sort(dat),np.arange(1,len(dat)+1)/len(dat),label=label,lw=1.5)
    ax.set(xlabel='Per-frame normalised reconstruction MSE',ylabel='Empirical CDF')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(FIGURES/'Fig10_reconstruction_error_CDF.png',dpi=200);plt.close(fig)
    print('PASS: Step06 complete. Saved latent arrays, training-only PCA, 3 figures and summary.',flush=True)
    print('CAUTION: same-plane comparisons use independent PIV acquisitions, not synchronised snapshots; ROI registration provisional.',flush=True)

if __name__=='__main__': main()
