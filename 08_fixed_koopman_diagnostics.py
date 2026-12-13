"""Step 08A: validation-only tuning and diagnosis of fixed latent Koopman.
Use after Step06. Does not retrain beta-VAE and does not modify previous outputs.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
FIG = ROOT / 'figures'
TRAIN, VAL = 4900, 5950
DIMS = [5, 10, 20, 30, 39, 50]
RIDGES = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1., 10.]
HS = [1, 5, 10, 25, 50, 100]
SELECT_HS = [5, 10, 25, 50]  # predefined horizon selection criterion


def load():
    with np.load(OUT / 'Step06_pca_trainonly.npz', allow_pickle=False) as z:
        c = np.array(z['center_pca'], dtype=np.float64)
        w = np.array(z['nearwall_pca'], dtype=np.float64)
    assert c.shape == w.shape == (7000, 50), (c.shape, w.shape)
    assert np.isfinite(c).all() and np.isfinite(w).all()
    return c, w


def fit(x, ridge):
    x0, x1 = x[:-1], x[1:]
    mx, my = x0.mean(axis=0), x1.mean(axis=0)
    a, b = x0-mx, x1-my
    s = max(np.sum(a*a)/x.shape[1], 1e-12)
    K = np.linalg.solve(a.T@a + ridge*s*np.eye(x.shape[1]), a.T@b)
    return K, my - mx@K


def evaluate(z, K, bias, h, begin, end, std):
    origins = np.arange(begin, end-h)
    truth = z[origins+h]
    initial = z[origins]
    pred = initial.copy()
    for _ in range(h):
        pred = pred@K + bias
    scale = max(float(np.sqrt(np.mean(std**2))), 1e-12)
    rmse = float(np.sqrt(np.mean((pred-truth)**2))/scale)
    pers = float(np.sqrt(np.mean((initial-truth)**2))/scale)
    # One-step teacher-forced forecasts are represented by h=1.
    return rmse, pers


def main():
    OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    center, wall = load()
    candidates = []
    for dim in DIMS:
        c = center[:,:dim]; w = wall[:,:dim]
        std = c[:TRAIN].std(axis=0)
        for ridge in RIDGES:
            K,b = fit(c[:TRAIN],ridge)
            val_errors = {h: evaluate(c,K,b,h,TRAIN,VAL,std)[0] for h in HS}
            score = float(np.mean([val_errors[h] for h in SELECT_HS]))
            candidates.append(dict(dimension=dim, ridge=ridge, validation_score=score,
                                   **{f'val_h{h}':val_errors[h] for h in HS}))
    # Incomparable dimensions have different retained scores; primary selection
    # within each dimension, not globally across dimensionalities.
    per_dim = {}
    for dim in DIMS:
        per_dim[dim] = min((r for r in candidates if r['dimension']==dim),
                           key=lambda r:r['validation_score'])

    # Prespecified primary dimension 20. Do not select dimension using test data.
    primary_dim = 20
    best_ridge = per_dim[primary_dim]['ridge']
    c, w = center[:,:primary_dim], wall[:,:primary_dim]
    std = c[:TRAIN].std(axis=0)
    kc,bc = fit(c[:TRAIN],best_ridge)
    kw,bw = fit(w[:TRAIN],best_ridge)
    records = []
    for name,dat,K,b in [('K1_center_to_center',c,kc,bc),
                          ('K2_center_to_nearwall',w,kc,bc),
                          ('K3_nearwall_to_nearwall',w,kw,bw)]:
        for split,begin,end in [('validation',TRAIN,VAL),('test',VAL,7000)]:
            for h in HS:
                e,p = evaluate(dat,K,b,h,begin,end,std)
                records.append(dict(experiment=name,split=split,dimension=primary_dim,
                                    ridge=best_ridge,horizon_steps=h,horizon_s=h/700,
                                    koopman_nrmse=e,persistence_nrmse=p,
                                    improvement_pct=100*(1-e/p) if p>0 else np.nan))

    with (OUT/'Step08A_validation_grid.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=list(candidates[0]));wr.writeheader();wr.writerows(candidates)
    with (OUT/'Step08A_primary_predictions.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=list(records[0]));wr.writeheader();wr.writerows(records)

    fig,axs=plt.subplots(1,2,figsize=(11,4.2))
    for dim in DIMS:
        rr=[r for r in candidates if r['dimension']==dim]
        axs[0].semilogx([r['ridge'] for r in rr],[r['validation_score'] for r in rr],marker='o',label=f'{dim}D')
    axs[0].set(title='Centre validation: ridge sensitivity',xlabel='Relative ridge coefficient',ylabel='Mean NRMSE (5,10,25,50 steps)')
    axs[0].legend(ncol=2,fontsize=8);axs[0].grid(alpha=.25)
    for label in ['K1_center_to_center','K2_center_to_nearwall','K3_nearwall_to_nearwall']:
        rr=[r for r in records if r['experiment']==label and r['split']=='test']
        axs[1].plot([r['horizon_s'] for r in rr],[r['koopman_nrmse'] for r in rr],'-o',label=label)
    rr=[r for r in records if r['experiment']=='K2_center_to_nearwall' and r['split']=='test']
    axs[1].plot([r['horizon_s'] for r in rr],[r['persistence_nrmse'] for r in rr],'k--',label='Persistence nearwall')
    axs[1].set(title=f'Test: fixed Koopman (20D, ridge={best_ridge:g})',xlabel='Horizon (s)',ylabel='Source-scaled NRMSE')
    axs[1].legend(fontsize=7);axs[1].grid(alpha=.25)
    fig.tight_layout();fig.savefig(FIG/'Fig12_ridge_and_prediction_diagnostics.png',dpi=220);plt.close(fig)

    fig,ax=plt.subplots(figsize=(5.5,5.5))
    theta=np.linspace(0,2*np.pi,500)
    ax.plot(np.cos(theta),np.sin(theta),'k--',lw=1,label='Unit circle')
    for label,K in [('Centre',kc),('Nearwall',kw)]:
        eig=np.linalg.eigvals(K)
        ax.scatter(eig.real,eig.imag,s=25,label=f'{label}: radius={max(abs(eig)):.4f}')
    ax.set(xlabel='Real part',ylabel='Imaginary part',title='20D Koopman spectra (validation-selected ridge)')
    ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(FIG/'Fig13_Koopman_spectra.png',dpi=220);plt.close(fig)

    print('PASS Step08A: diagnostic files saved')
    print('Primary dimension:',primary_dim,'best ridge from CENTRE VALIDATION:',best_ridge)
    print('Validation optimal ridge by dimension:',{d:per_dim[d]['ridge'] for d in DIMS})
    for r in records:
        if r['split']=='test' and r['horizon_steps'] in (10,50,100):
            print(f"{r['experiment']} h={r['horizon_steps']}: Koopman={r['koopman_nrmse']:.4f} Persistence={r['persistence_nrmse']:.4f} Improvement={r['improvement_pct']:.1f}%")
    print('CAUTION: source-trained PCA, provisional box-relative spatial registration; exploratory comparisons only.')

if __name__=='__main__':
    main()
