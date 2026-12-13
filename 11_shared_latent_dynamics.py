"""Step11A: frozen shared beta-VAE latent extraction & train-only pooled PCA.
Place beside 05_beta_vae_train.py in DDeepCavity-Koopman.
Run with the same Python environment used by Step10. Never changes prior outputs.
"""
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
import csv
import numpy as np
import torch
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS, FIGS = ROOT / 'results', ROOT / 'figures'
RESULTS.mkdir(exist_ok=True); FIGS.mkdir(exist_ok=True)
MODEL_PATH = ROOT / 'models' / 'Step10_shared_betaVAE_best.pth'
FILES = {'center_0p5': RESULTS / 'Step04_center_0p5_sharedgrid.npz',
         'nearwall_0p1': RESULTS / 'Step04_nearwall_0p1_sharedgrid.npz'}
TRAIN_END, VAL_END, N_TOTAL = 4900, 5950, 7000
BATCH = 64

spec = spec_from_file_location('vae_arch_step05', ROOT / '05_beta_vae_train.py')
if spec is None or spec.loader is None:
    raise RuntimeError('Cannot import the Step05 architecture')
module = module_from_spec(spec); spec.loader.exec_module(module)
FlowVAE40x18 = module.FlowVAE40x18


def main():
    torch.set_num_threads(2)
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f'Step10 trained checkpoint missing: {MODEL_PATH}')
    ck = torch.load(MODEL_PATH, map_location='cpu', weights_only=True)
    if ck.get('architecture') != 'FlowVAE40x18' or ck.get('training_domains') != ['centre', 'nearwall']:
        raise ValueError('Not a Step10 shared FlowVAE40x18 checkpoint')
    latent_dim = int(ck['latent_dim'])
    if latent_dim != 50: raise ValueError(f'Expected latent_dim 50, got {latent_dim}')
    model = FlowVAE40x18(latent_dim).cpu()
    model.load_state_dict(ck['model_state'], strict=True); model.eval()
    mean = ck['mean'].detach().cpu().numpy().astype(np.float32)
    std = ck['std'].detach().cpu().numpy().astype(np.float32)
    if mean.shape != (1, 40, 18, 2) or std.shape != (1, 1, 1, 2) or not np.all(std > 0):
        raise ValueError(f'Invalid checkpoint scaling shapes: {mean.shape}, {std.shape}')
    print(f'Loaded SHARED checkpoint: best epoch {ck.get("best_epoch", "unknown")}', flush=True)
    representations = {}; summaries = []; rates = []
    for name, path in FILES.items():
        with np.load(path, allow_pickle=False) as dat:
            raw = np.array(dat['uv_star'], dtype=np.float32)
            hz = float(dat['fs_hz']) if 'fs_hz' in dat.files else 700.0
        if raw.shape != (N_TOTAL, 40, 18, 2) or not np.isfinite(raw).all():
            raise ValueError(f'Invalid PIV velocity data {name}: {raw.shape}')
        if hz <= 0: raise ValueError('Bad sampling frequency')
        mu_all = np.empty((N_TOTAL, latent_dim), np.float32)
        logvar_all = np.empty_like(mu_all)
        frame_rmse = np.empty((N_TOTAL,), np.float32)
        with torch.inference_mode():
            for i in range(0, N_TOTAL, BATCH):
                j = min(i+BATCH, N_TOTAL)
                x = torch.from_numpy(np.ascontiguousarray(((raw[i:j]-mean)/std).transpose(0,3,1,2)))
                mu, logvar = model.encode(x)
                rec = model.decode(mu)
                mu_all[i:j] = mu.numpy(); logvar_all[i:j] = logvar.numpy()
                # physical velocity RMSE per frame / U_lid, same basis for both domains
                phys_sd = torch.from_numpy(std.reshape(1,2,1,1))
                frame_rmse[i:j] = (((rec-x)*phys_sd).square().mean((1,2,3))).sqrt().numpy()
        np.savez_compressed(RESULTS/f'Step11_{name}_latent.npz', mu=mu_all, logvar=logvar_all,
                            reconstruction_rmse_over_Ulid=frame_rmse, fs_hz=np.float64(hz),
                            train_end=np.int32(TRAIN_END), val_end=np.int32(VAL_END),
                            source_model='Step10_shared_betaVAE_best.pth')
        representations[name] = mu_all; rates.append(hz)
        for split,a,b in [('train',0,TRAIN_END),('validation',TRAIN_END,VAL_END),('test',VAL_END,N_TOTAL)]:
            summaries.append((name, split, b-a, float(np.sqrt(np.mean(frame_rmse[a:b]**2)))))
        print(f'{name}: latent {mu_all.shape}; test RMSE/U_lid={summaries[-1][3]:.6f}', flush=True)
    if not np.isclose(rates[0],rates[1]):
        print('WARNING: two acquisition sampling rates differ; do not align them by index.')

    # Critically: PCA is fit to pooled TRAINING frames only, NEVER validation/test.
    train_z = np.concatenate([representations['center_0p5'][:TRAIN_END],
                              representations['nearwall_0p1'][:TRAIN_END]], axis=0)
    pca = PCA(n_components=latent_dim, svd_solver='full').fit(train_z)
    center_pc = pca.transform(representations['center_0p5']).astype(np.float32)
    wall_pc = pca.transform(representations['nearwall_0p1']).astype(np.float32)
    np.savez_compressed(RESULTS/'Step11_shared_pca_trainonly.npz',
                        components=pca.components_.astype(np.float32),
                        mean=pca.mean_.astype(np.float32),
                        explained_variance_ratio=pca.explained_variance_ratio_.astype(np.float32),
                        center_pca=center_pc, nearwall_pca=wall_pc,
                        train_end=np.int32(TRAIN_END), val_end=np.int32(VAL_END),
                        source_model='Step10_shared_betaVAE_best.pth')
    with (RESULTS/'Step11_shared_latent_summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(['plane','split','frames','physical_rmse_over_Ulid']); writer.writerows(summaries)
    cumulative=np.cumsum(pca.explained_variance_ratio_)
    k95=int(np.searchsorted(cumulative,0.95)+1)
    fig,ax=plt.subplots(figsize=(7.5,4.5))
    ax.plot(np.arange(1,latent_dim+1),cumulative,marker='.',ms=3)
    ax.axhline(.95,ls='--',color='gray');ax.axvline(k95,ls=':',color='gray')
    ax.set(xlabel='PCA dimensions (pooled training only)',ylabel='Cumulative latent variance',ylim=(0,1.02))
    ax.grid(alpha=.25);fig.tight_layout()
    fig.savefig(FIGS/'Fig17_shared_latent_PCA_variance.png',dpi=200);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(11,5.5),sharex=True)
    for idx, ax in enumerate(axes):
        ax.plot(np.arange(N_TOTAL)/rates[0],center_pc[:,idx],lw=.85,label='Centre 0.5')
        ax.plot(np.arange(N_TOTAL)/rates[1],wall_pc[:,idx],lw=.85,alpha=.8,label='Nearwall 0.1')
        ax.axvline(TRAIN_END/rates[0],ls='--',color='gray',lw=.9)
        ax.axvline(VAL_END/rates[0],ls=':',color='gray',lw=.9)
        ax.set_ylabel(f'PC{idx+1}');ax.grid(alpha=.2)
    axes[0].legend();axes[1].set_xlabel('Time within each independent acquisition (s)')
    fig.tight_layout();fig.savefig(FIGS/'Fig18_shared_latent_PC_timeseries.png',dpi=200);plt.close(fig)
    print(f'SHARED train-only PCA: {k95}/{latent_dim} components for 95% variance',flush=True)
    print('PASS Step11A: saved two shared latent NPZs, pooled-training PCA, summary and Fig17–Fig18.',flush=True)
    print('NOTE: acquisitions are NOT synchronous; provisional box-relative alignment; do not pair frames across planes.',flush=True)

if __name__ == '__main__':
    main()
