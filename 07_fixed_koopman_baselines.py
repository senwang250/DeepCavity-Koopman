"""Step 07: Fixed affine Koopman / latent DMD baselines.

Requires Step06_pca_trainonly.npz and the two Step06 latent files.
No retraining or refitting of the beta-VAE or PCA. Evaluation is
conditional on the true latent state at each forecast origin (NOT an
uninterrupted long rollout or paired cross-plane simulation).
"""
from pathlib import Path
import argparse
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
TRAIN_END = 4900
VAL_END = 5950
DIMS = (5, 10, 20, 30, 39, 50)
HORIZONS = (1, 5, 10, 25, 50, 100)


def load_data():
    with np.load(RESULTS / 'Step06_pca_trainonly.npz', allow_pickle=False) as f:
        center = f['center_pca'].astype(np.float64)
        wall = f['nearwall_pca'].astype(np.float64)
    if center.shape != (7000, 50) or wall.shape != (7000, 50):
        raise ValueError(f'Unexpected PCA shapes: {center.shape}, {wall.shape}')
    fs_list = []
    for name in ('center_0p5', 'nearwall_0p1'):
        with np.load(RESULTS / f'Step06_{name}_latent.npz', allow_pickle=False) as f:
            fs_list.append(float(f['fs_hz']))
            if int(f['train_end']) != TRAIN_END or int(f['val_end']) != VAL_END:
                raise ValueError('Step06 train/validation/test boundaries mismatch')
    if not np.allclose(fs_list, fs_list[0]) or fs_list[0] <= 0:
        raise ValueError(f'Inconsistent sampling frequencies: {fs_list}')
    if not np.isfinite(center).all() or not np.isfinite(wall).all():
        raise ValueError('Non-finite latent PCA scores')
    return center, wall, fs_list[0]


def fit_affine(x, lam):
    """Fit row-vector affine model x_next=x @ A + b; ridge only on A."""
    if len(x) < 3:
        raise ValueError('Insufficient training pairs')
    xx = x[:-1]; yy = x[1:]
    mx = xx.mean(axis=0); my = yy.mean(axis=0)
    xc = xx - mx; yc = yy - my
    scale = np.trace(xc.T @ xc) / x.shape[1]
    reg = lam * max(scale, 1e-12)
    a = np.linalg.solve(xc.T @ xc + reg * np.eye(x.shape[1]), xc.T @ yc)
    b = my - mx @ a
    return a, b


def predict(a, b, starts, h):
    # batched autonomous h-step predictions, all origins start from observed states
    pred = starts.copy()
    for _ in range(h):
        pred = pred @ a + b
    return pred


def errors(x, a, b, h, start, end, train_scale):
    origins = np.arange(start, end - h, dtype=int)
    if len(origins) == 0:
        raise ValueError('Evaluation window too short')
    truth = x[origins + h]
    state = x[origins]
    pred = predict(a, b, state, h)
    pers = state
    rmse = np.sqrt(np.mean((pred - truth)**2))
    rmse_p = np.sqrt(np.mean((pers - truth)**2))
    # Normalise by source training std, identical for source/target evaluation
    scale = float(np.sqrt(np.mean(train_scale**2)))
    return float(rmse / scale), float(rmse_p / scale), len(origins)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ridge', type=float, default=1e-3,
                        help='Dimensionless ridge coefficient; validation selection advised')
    args = parser.parse_args()
    if args.ridge < 0:
        raise ValueError('--ridge must be nonnegative')
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    c, w, fs = load_data()
    print(f'Loaded centre and nearwall: {c.shape}, {w.shape}; fs={fs:g} Hz', flush=True)
    rows = []
    for dim in DIMS:
        ctr = c[:, :dim]; wall = w[:, :dim]
        a_c, b_c = fit_affine(ctr[:TRAIN_END], args.ridge)
        a_w, b_w = fit_affine(wall[:TRAIN_END], args.ridge)
        scale = ctr[:TRAIN_END].std(axis=0)
        for label, src, a, b in (
            ('K1_center_to_center', ctr, a_c, b_c),
            ('K2_center_to_nearwall', wall, a_c, b_c),
            ('K3_nearwall_to_nearwall', wall, a_w, b_w),
        ):
            for h in HORIZONS:
                # validation and test are separate, cannot forecast across boundary
                for split, start, end in (('validation', TRAIN_END, VAL_END),
                                          ('test', VAL_END, len(ctr))):
                    e, p, n = errors(src, a, b, h, start, end, scale)
                    rows.append(dict(dimension=dim, experiment=label, split=split,
                                     horizon_steps=h, horizon_seconds=h/fs,
                                     koopman_nrmse=e, persistence_nrmse=p,
                                     improvement_fraction=1-e/p if p>0 else np.nan,
                                     evaluation_origins=n, ridge=args.ridge))
        print(f'dim={dim:2d} | center spectral radius={max(abs(np.linalg.eigvals(a_c))):.4f} | '
              f'nearwall spectral radius={max(abs(np.linalg.eigvals(a_w))):.4f}', flush=True)

    csvpath = RESULTS / 'Step07_fixed_koopman_metrics.csv'
    with csvpath.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    # Plot fixed dim20 for exploration; choose final dimensionality by validation only
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, split in zip(axes, ('validation', 'test')):
        for label, color in (('K1_center_to_center', 'C0'),
                             ('K2_center_to_nearwall', 'C1'),
                             ('K3_nearwall_to_nearwall', 'C2')):
            selected = [r for r in rows if r['dimension']==20 and r['experiment']==label and r['split']==split]
            ax.plot([r['horizon_seconds'] for r in selected],
                    [r['koopman_nrmse'] for r in selected], 'o-', color=color, label=label)
        selected = [r for r in rows if r['dimension']==20 and r['experiment']=='K2_center_to_nearwall' and r['split']==split]
        ax.plot([r['horizon_seconds'] for r in selected],
                [r['persistence_nrmse'] for r in selected], 'k--', label='Persistence nearwall')
        ax.set_title(split.title()+' (20-dimensional exploratory example)')
        ax.set_xlabel('Prediction horizon (s)');ax.grid(alpha=.25)
    axes[0].set_ylabel('Latent NRMSE (centre-train scale)')
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    outfig=FIGURES / 'Fig11_fixed_Koopman_baseline.png'
    fig.savefig(outfig, dpi=220);plt.close(fig)
    print('PASS Step07:', csvpath, outfig, sep='\n', flush=True)
    print('Interpretation: K2 is zero-shot cross-plane transfer; K3 fits a new operator to target TRAIN, '
          'but the encoder/PCA remain centre-trained. No frame pairing is used.', flush=True)
    print('WARNING: Box-relative ROI alignment remains provisional; results are exploratory.',flush=True)

if __name__ == '__main__':
    main()
