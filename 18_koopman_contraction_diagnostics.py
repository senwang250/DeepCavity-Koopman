"""Step18: causal Koopman contraction diagnostics for shared-VAE near-wall PCA coordinates.

Uses frozen Step11 train-only PCA and Step14 common test origins. No model training,
no test-based parameter selection, no use of future data in forecasts. Evaluates
20D PCA-coordinate state evolution and operator non-normality; NOT physical TKE.
Outputs new Step18 CSVs and Fig28; refuses to overwrite existing results.
"""
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'; FIG=ROOT/'figures'
FS=700.0; D=20; WIN=150; RIDGE=1e-6
HORIZONS=(0,10,50,100,200,300,400,500)


def module(name,filename):
    spec=spec_from_file_location(name,ROOT/filename)
    mod=module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def read_rows(p):
    with p.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    if not rows: raise ValueError('No output data')
    with path.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def centered_norm(x, mean):
    return float(np.linalg.norm(x-mean))


def main():
    fpc=RES/'Step11_shared_pca_trainonly.npz'
    f14=RES/'Step14_long_horizon_origin_errors.csv'
    for f in (fpc,f14,ROOT/'08B_adaptive_koopman.py'):
        if not f.exists():raise FileNotFoundError(f)
    with np.load(fpc,allow_pickle=False) as f:
        wall=np.asarray(f['nearwall_pca'][:,:D],dtype=np.float64)
    if wall.shape != (7000,D):raise ValueError(f'Unexpected latent shape: {wall.shape}')
    old=read_rows(f14)
    origins=sorted({int(r['origin']) for r in old if r['method']=='raw_persistence' and int(r['horizon'])==500})
    if len(origins)!=22:raise ValueError(f'Expected 22 matched Step14 test origins, found {len(origins)}')
    if origins[0]<WIN-1 or origins[-1]+max(HORIZONS)>=len(wall):raise ValueError('Invalid origins')
    fit=module('koop18','08B_adaptive_koopman.py').fit
    rows=[];operators=[]
    for t in origins:
        history=wall[t-WIN+1:t+1]
        k,b=fit(history,RIDGE)
        lam=np.linalg.eigvals(k)
        s=np.linalg.svd(k,compute_uv=False)
        radius=float(np.max(np.abs(lam)))
        # Characterizes the linear map only; stationary point can be ill-conditioned.
        fixed_residual=float(np.linalg.norm((np.eye(D)-k).T@np.ones(D)))
        one_step=history[:-1]@k+b-history[1:]
        one_rmse=float(np.sqrt(np.mean(one_step**2)))
        local_mean=history.mean(axis=0)
        initial=wall[t].copy()
        init_dev=max(centered_norm(initial,local_mean),1e-12)
        p=initial.copy()
        snapshots={0:p.copy()}
        for h in range(1,max(HORIZONS)+1):
            p=p@k+b
            if h in HORIZONS:snapshots[h]=p.copy()
        operators.append(dict(origin=t,spectral_radius=radius,sigma_max=float(s[0]),
            n_eigs_abs_gt_one=int(np.sum(np.abs(lam)>1.0+1e-10)),
            complex_eigenvalues=int(np.sum(np.abs(lam.imag)>1e-8)),
            local_one_step_latent_rmse=one_rmse,
            local_latent_mean_norm=float(np.linalg.norm(local_mean)),
            local_latent_std_rms=float(np.sqrt(np.mean(np.var(history,axis=0)))),
            operator_frobenius=float(np.linalg.norm(k,ord='fro'))))
        for h in HORIZONS:
            p=snapshots[h]
            true=wall[t+h]
            denom=max(centered_norm(true,local_mean),1e-12)
            diff=p-true
            rows.append(dict(origin=t,horizon=h,seconds=h/FS,
                spectral_radius=radius,sigma_max=float(s[0]),
                forecast_latent_norm=float(np.linalg.norm(p)),
                truth_latent_norm=float(np.linalg.norm(true)),
                prediction_deviation_from_local_mean=centered_norm(p,local_mean),
                truth_deviation_from_local_mean=centered_norm(true,local_mean),
                predicted_to_true_deviation_ratio=centered_norm(p,local_mean)/denom,
                predicted_to_initial_deviation_ratio=centered_norm(p,local_mean)/init_dev,
                latent_rmse=float(np.sqrt(np.mean(diff**2))),
                latent_persistence_rmse=float(np.sqrt(np.mean((initial-true)**2)))))
    summaries=[]
    for h in HORIZONS:
        vals=[r for r in rows if r['horizon']==h]
        summaries.append(dict(horizon=h,seconds=h/FS,n_origins=len(vals),
            predicted_to_true_deviation_ratio_mean=float(np.mean([v['predicted_to_true_deviation_ratio'] for v in vals])),
            predicted_to_initial_deviation_ratio_mean=float(np.mean([v['predicted_to_initial_deviation_ratio'] for v in vals])),
            predicted_deviation_mean=float(np.mean([v['prediction_deviation_from_local_mean'] for v in vals])),
            true_deviation_mean=float(np.mean([v['truth_deviation_from_local_mean'] for v in vals])),
            latent_rmse=float(np.sqrt(np.mean([v['latent_rmse']**2 for v in vals]))),
            latent_persistence_rmse=float(np.sqrt(np.mean([v['latent_persistence_rmse']**2 for v in vals])))))
    targets=[RES/'Step18_operator_diagnostics.csv',RES/'Step18_latent_rollout_origin.csv',
        RES/'Step18_latent_rollout_summary.csv', FIG/'Fig28_koopman_contraction_diagnostics.png']
    for path in targets:
        if path.exists():raise FileExistsError(f'Existing output preserved: {path}')
    RES.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
    write_rows(targets[0],operators);write_rows(targets[1],rows);write_rows(targets[2],summaries)
    fig,axs=plt.subplots(1,3,figsize=(15,4.3),constrained_layout=True)
    rr=np.array([r['spectral_radius'] for r in operators]);ss=np.array([r['sigma_max'] for r in operators])
    axs[0].scatter(rr,ss,s=28)
    axs[0].axvline(1,color='gray',linestyle='--',linewidth=1)
    axs[0].axhline(1,color='gray',linestyle='--',linewidth=1)
    axs[0].set(xlabel='Spectral radius of local Koopman',ylabel='Largest singular value',title='22 causal local operators')
    x=np.array([r['seconds'] for r in summaries])
    axs[1].plot(x,[r['predicted_deviation_mean'] for r in summaries],'-o',label='Forecast')
    axs[1].plot(x,[r['true_deviation_mean'] for r in summaries],'-o',label='Observed future (evaluation only)')
    axs[1].set(xlabel='Horizon (s)',ylabel='Mean ||z - local history mean||',title='Latent deviations')
    axs[1].legend(fontsize=8)
    axs[2].plot(x,[r['latent_rmse'] for r in summaries],'-o',label='Adaptive Koopman')
    axs[2].plot(x,[r['latent_persistence_rmse'] for r in summaries],'-o',label='Latent persistence')
    axs[2].set(xlabel='Horizon (s)',ylabel='20D PCA-coordinate RMSE',title='Latent prediction error')
    axs[2].legend(fontsize=8)
    for ax in axs:ax.grid(alpha=.25)
    fig.suptitle('Step18: diagnostic only (not physical TKE or spatial variance)')
    fig.savefig(targets[3],dpi=200);plt.close(fig)
    print('PASS Step18: 22 common origins; 20D, window=150, ridge=1e-6; no training or test tuning.')
    print(f'Spectral radius: min={rr.min():.6f} median={np.median(rr):.6f} max={rr.max():.6f}; >1 count={int(np.sum(rr>1.0+1e-10))}/22')
    print(f'Largest singular value: min={ss.min():.6f} median={np.median(ss):.6f} max={ss.max():.6f}; >1 count={int(np.sum(ss>1.0+1e-10))}/22')
    for r in summaries:
        if r['horizon'] in (100,200,300,500):
            print(f"h={r['horizon']:3d} deviation ratio={r['predicted_to_true_deviation_ratio_mean']:.4f} latent RMSE={r['latent_rmse']:.4f} persistence={r['latent_persistence_rmse']:.4f}")
    for p in targets:print('Saved:',p)
    print('CAUTION: eigenvalue radius alone does not prove monotonic contraction; non-normal transients and affine bias matter.')
    print('CAUTION: 22 origins from one acquisition; latent norms are not velocity variance or turbulent kinetic energy.')

if __name__=='__main__':main()
