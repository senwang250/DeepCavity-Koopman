"""Replot original Figure 12 from Step20 outputs; no model fitting."""
from pathlib import Path
import argparse
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

METHODS = ('raw_persistence', 'equilibrium', 'shared_adaptive')
H = np.arange(1, 501)
ORIGINS = np.arange(5950, 6500, 25)
SELECT = np.array([100, 200, 300, 400, 500])

def load_rmse(folder):
    p = folder / 'all_origins.npz'
    if p.is_file():
        with np.load(p, allow_pickle=False) as d:
            if not np.array_equal(d['origins'], ORIGINS) or not np.array_equal(d['horizons'], H):
                raise ValueError('Forecast origins or horizons differ from Step20.')
            curves = {}
            for m in METHODS:
                a = np.asarray(d['mse_'+m], dtype=float)
                if a.shape != (22, 500) or not np.isfinite(a).all() or (a < 0).any():
                    raise ValueError(f'Invalid MSE array: {m}, {a.shape}')
                curves[m] = np.sqrt(a.mean(axis=0))
        return curves, p
    p = folder / 'summary_all_horizons.csv'
    if not p.is_file():
        raise FileNotFoundError(f'Neither Step20 NPZ nor CSV found in {folder}')
    with p.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    curves = {}
    for m in METHODS:
        r = sorted((int(x['horizon']), float(x['rmse_pooled'])) for x in rows if x['method'] == m)
        if not np.array_equal([x[0] for x in r], H):
            raise ValueError(f'Missing or duplicate horizons: {m}')
        curves[m] = np.array([x[1] for x in r])
        if not np.isfinite(curves[m]).all() or (curves[m] < 0).any():
            raise ValueError(f'Invalid RMSE: {m}')
    print('CSV fallback: original per-origin arrays are unavailable; origin IDs cannot be independently checked.')
    return curves, p

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.root.resolve()
    curves, source = load_rmse(root/'results'/'NC_stage1')
    p,e,k = (curves[m][-1] for m in METHODS)
    if not np.allclose([p,e,k], [0.029030,0.025873,0.025872], atol=5e-6, rtol=0):
        raise ValueError(f'Final RMSE differs from reported Step20 results: {p,e,k}')
    print('Source:', source)
    print(f'500-frame RMSE: persistence={p:.9f}, equilibrium={e:.9f}, Koopman={k:.9f}')
    print(f'Koopman improvement: {100*(1-k/p):.6f}%')
    print(f'Equilibrium improvement: {100*(1-e/p):.6f}%')
    print(f'Fraction of RMSE reduction reproduced by equilibrium: {100*(p-e)/(p-k):.6f}%')
    ts = H * .819 / (700 * .1)
    ix = SELECT-1
    out = root/'figures'/'Final_manuscript'
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','STIXGeneral','DejaVu Serif'], 'mathtext.fontset':'stix','font.size':13,'axes.labelsize':15,'axes.linewidth':1.1,'xtick.direction':'in','ytick.direction':'in','legend.fontsize':12,'pdf.fonttype':42,'ps.fonttype':42})
    fig,ax = plt.subplots(figsize=(7.5,4.8))
    ax.plot(ts[ix],curves['raw_persistence'][ix],color='#555555',lw=1.8,marker='s',ms=6,mfc='white',label='Persistence')
    ax.plot(ts[ix],curves['shared_adaptive'][ix],color='#17689B',lw=2.2,marker='o',ms=5,label='Adaptive Koopman')
    ax.plot(ts[ix],curves['equilibrium'][ix],color='#C65325',lw=1.8,ls='--',marker='^',ms=8,mfc='none',label='Local equilibrium',zorder=4)
    ax.set(xlabel=r'Forecast horizon, $tU_{\mathrm{ref}}/L$',ylabel='Normalized velocity-field RMSE',xlim=(0.9,6.1))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2)); ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(which='major',length=6,width=1,top=True,right=True)
    ax.tick_params(which='minor',length=3,width=.8,top=True,right=True)
    ax.legend(loc='upper left',frameon=False)
    fig.tight_layout()
    for ext in ('pdf','png'):
        fig.savefig(out/f'figure12_revised.{ext}',dpi=600,bbox_inches='tight')
    plt.close(fig)
    with (out/'figure12_revised_values.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['horizon_frames','time_star',*METHODS])
        for i in ix:
            w.writerow([H[i],ts[i],*(curves[m][i] for m in METHODS)])
    print('PASS: Figure 12. Output:',out)

if __name__ == '__main__':
    main()
