"""Step 08B: causal sliding-window Koopman diagnostics on Step06 latent PCA.
No test-set tuning. All local fits use observations <= forecast origin t.
Previous same-plane recordings are independent (not synchronized).
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT, FIG = ROOT / 'results', ROOT / 'figures'
FS = 700.0
TRAIN, VAL, END = 4900, 5950, 7000
DIMS = [5, 10, 20]
WINDOWS = [150, 300, 500, 1000]
RIDGES = [1e-6, 1e-3, 1e-1]
HS = [1, 5, 10, 25, 50, 100]
SELECT_HS = [5, 10, 25, 50]
STRIDE = 25  # evaluation origins every 25 frames, same for all models


def fit(data, ridge):
    x, y = data[:-1], data[1:]
    mx, my = x.mean(0), y.mean(0)
    a, b = x - mx, y - my
    scale = max(float(np.sum(a * a) / len(mx)), 1e-12)
    k = np.linalg.solve(a.T @ a + ridge * scale * np.eye(len(mx)), a.T @ b)
    return k, my - mx @ k


def forecast(initial, k, bias, horizons):
    p = initial.copy()
    res = {}
    for h in range(1, max(horizons) + 1):
        p = p @ k + bias
        if h in horizons:
            res[h] = p.copy()
    return res


def origins(begin, end):
    # Last forecast stays strictly within the current split.
    return np.arange(begin, end - max(HS), STRIDE, dtype=int)


def eval_models(target, source_fixed, target_fixed, win, ridge, split, denom):
    begin, end = split
    oo = origins(begin, end)
    err = {model: {h: [] for h in HS} for model in ['persistence', 'source_fixed', 'target_fixed', 'adaptive']}
    for t in oo:
        # The training window ends at t, including current observed state.
        # No t+1 or later frames may be used to fit the operator.
        history = target[t-win+1:t+1]
        ka, ba = fit(history, ridge)
        preds = {
            'persistence': {h: target[t] for h in HS},
            'source_fixed': forecast(target[t], *source_fixed, HS),
            'target_fixed': forecast(target[t], *target_fixed, HS),
            'adaptive': forecast(target[t], ka, ba, HS),
        }
        for model, by_h in preds.items():
            for h in HS:
                err[model][h].append(float(np.mean((by_h[h]-target[t+h])**2)))
    return {m: {h: np.sqrt(np.mean(v))/denom for h,v in hh.items()} for m,hh in err.items()}, len(oo)


def main():
    OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    with np.load(OUT/'Step06_pca_trainonly.npz', allow_pickle=False) as f:
        center = np.array(f['center_pca'], dtype='float64')
        wall = np.array(f['nearwall_pca'], dtype='float64')
    assert center.shape == wall.shape == (7000, 50)
    assert np.isfinite(center).all() and np.isfinite(wall).all()
    selection = []
    precomputed = {}
    for d in DIMS:
        c, w = center[:, :d], wall[:, :d]
        # Source-training-only reference scale, consistent across models.
        denom = max(float(np.sqrt(np.mean(c[:TRAIN].var(axis=0)))), 1e-12)
        for ridge in RIDGES:
            source_fixed = fit(c[:TRAIN], ridge)
            target_fixed = fit(w[:TRAIN], ridge)
            for win in WINDOWS:
                val_result, count = eval_models(w, source_fixed, target_fixed, win, ridge, (TRAIN, VAL), denom)
                score = float(np.mean([val_result['adaptive'][h] for h in SELECT_HS]))
                base = float(np.mean([val_result['persistence'][h] for h in SELECT_HS]))
                selection.append(dict(dim=d,window=win,ridge=ridge,validation_score=score,
                                      persistence_val=base,validation_improvement_pct=100*(1-score/base),origins=count))
                precomputed[(d,win,ridge)] = val_result
        print(f'Validation tuning finished for dimension {d}', flush=True)
    # Fixed 20D primary comparison to preserve original Step07/08A dimension;
    # choose only window/ridge on validation, never on test.
    best = min((r for r in selection if r['dim']==20),key=lambda z:z['validation_score'])
    d, win, ridge = best['dim'], best['window'], best['ridge']
    c, w = center[:, :d], wall[:, :d]
    denom = max(float(np.sqrt(np.mean(c[:TRAIN].var(axis=0)))),1e-12)
    sc, tw = fit(c[:TRAIN],ridge),fit(w[:TRAIN],ridge)
    val_metrics = precomputed[(d,win,ridge)]
    test_metrics, ntest = eval_models(w,sc,tw,win,ridge,(VAL,END),denom)
    with (OUT/'Step08B_validation_tuning.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(selection[0]));writer.writeheader();writer.writerows(selection)
    rows=[]
    for split,dat in [('validation',val_metrics),('test',test_metrics)]:
        for method in ['persistence','source_fixed','target_fixed','adaptive']:
            for h in HS:
                rows.append(dict(split=split,model=method,dim=d,window=win,ridge=ridge,
                                 horizon_frames=h,horizon_seconds=h/FS,nrmse=dat[method][h]))
    with (OUT/'Step08B_primary_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    fig,ax=plt.subplots(figsize=(8.5,5))
    for m,label in [('persistence','Persistence'),('source_fixed','Source fixed (centre)'),
                    ('target_fixed','Target fixed (nearwall)'),('adaptive','Adaptive sliding window')]:
        ax.plot([h/FS for h in HS],[test_metrics[m][h] for h in HS],marker='o',label=label)
    ax.set(xlabel='Prediction horizon (s)',ylabel='Latent NRMSE (centre-train scale)',
           title=f'Nearwall TEST: causal adaptive vs fixed, {d}D, window={win}')
    ax.grid(alpha=.25);ax.legend();fig.tight_layout()
    fig.savefig(FIG/'Fig14_adaptive_Koopman_comparison.png',dpi=240);plt.close(fig)
    print(f'PASS: Step08B; validation-selected dim={d}, window={win}, ridge={ridge:g}; test origins={ntest}')
    for h in [10,50,100]:
        print(f'h={h:3d} | adaptive={test_metrics["adaptive"][h]:.4f} | persistence={test_metrics["persistence"][h]:.4f} | source-fixed={test_metrics["source_fixed"][h]:.4f} | target-fixed={test_metrics["target_fixed"][h]:.4f}')
    print('Saved results/Step08B_*.csv and figures/Fig14_adaptive_Koopman_comparison.png')
    print('CAUTION: Preliminary spatial registration and shared encoder; results are exploratory.')

if __name__ == '__main__':
    main()
