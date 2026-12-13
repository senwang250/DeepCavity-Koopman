"""Step17C: independently rebuild structure metrics and figures without touching originals.

Requires 17B_prediction_consistency.py beside this script and original local Step04,
Step10, Step11, Step14, Step15, Step16 data. No training or parameter tuning.
Outputs are suffixed Step17C and never overwrite Step15/16/17 results.
"""
from pathlib import Path
import csv
import importlib.util
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'; FIG=ROOT/'figures'
HORIZONS=(200,300,500)
D=20; WINDOW=150; RIDGE=1e-6; FS=700.0


def read_rows(path):
    with path.open('r',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write_rows(path,rows):
    if not rows: raise ValueError('No rows to write')
    if path.exists(): raise FileExistsError(f'Refusing to overwrite: {path}')
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    torch.set_num_threads(2)
    helper_path=ROOT/'17B_prediction_consistency.py'
    if not helper_path.exists(): raise FileNotFoundError(f'Missing Step17B helper: {helper_path}')
    spec=importlib.util.spec_from_file_location('audit17b_helper',helper_path)
    audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
    origrows=read_rows(RES/'Step14_long_horizon_origin_errors.csv')
    origins=sorted({int(r['origin']) for r in origrows if r['method']=='raw_persistence' and int(r['horizon'])==500})
    if len(origins)!=22: raise ValueError(f'Expected 22 Step14 common test origins; got {len(origins)}: {origins}')
    csv16=audit.csv_lookup('Step16_representation_dynamics_origin.csv')
    csv15=audit.csv_lookup('Step15_structure_snapshots.csv')
    with np.load(RES/'Step04_nearwall_0p1_sharedgrid.npz',allow_pickle=False) as f:
        truth=np.asarray(f['uv_star'],dtype=np.float32)
    with np.load(RES/'Step11_shared_pca_trainonly.npz',allow_pickle=False) as f:
        wall=np.asarray(f['nearwall_pca'][:,:D],dtype=np.float64)
        pc=np.asarray(f['components'][:D],dtype=np.float32)
        zmean=np.asarray(f['mean'],dtype=np.float32)
    assert truth.shape==(7000,40,18,2) and wall.shape==(7000,D)
    koop=audit.load_module('koop17c','08B_adaptive_koopman.py')
    arch=audit.load_module('vae17c','05_beta_vae_train.py')
    ck=torch.load(ROOT/'models'/'Step10_shared_betaVAE_best.pth',map_location='cpu',weights_only=True)
    net=arch.FlowVAE40x18(50).cpu().eval();net.load_state_dict(ck['model_state'],strict=True)
    avg=ck['mean'].detach().cpu().numpy().astype(np.float32)
    std=ck['std'].detach().cpu().numpy().astype(np.float32)
    pairs=[]; z50=[]
    for t in origins:
        if t<WINDOW-1 or t+max(HORIZONS)>=len(truth):
            raise ValueError(f'Invalid origin {t}')
        k,b=koop.fit(wall[t-WINDOW+1:t+1],RIDGE)
        state=wall[t].copy()
        for h in range(1,max(HORIZONS)+1):
            state=state@k+b
            if h in HORIZONS:
                pairs.append((t,h));z50.append(state.astype(np.float32)@pc+zmean)
    z50=np.ascontiguousarray(np.stack(z50),dtype=np.float32)
    decoded=[]
    with torch.inference_mode():
        for i in range(0,len(z50),64):
            decoded.append(net.decode(torch.from_numpy(z50[i:i+64])).cpu().numpy())
    preds=np.concatenate(decoded).transpose(0,2,3,1)*std+avg
    rows=[]; mismatches=[]; olddifferences=[]
    for i,(t,h) in enumerate(pairs):
        for method,pred in [('raw_persistence',truth[t]),('adaptive_forecast',preds[i])]:
            d=audit.diagnostics(truth[t+h],pred)
            k16=(t,h,method)
            if k16 not in csv16: raise ValueError(f'Missing Step16 {k16}')
            s=csv16[k16]
            dc=abs(d['corr']-float(s['corr']))
            dv=abs(d['variance']-float(s['spatial_variance_ratio']))
            dm=abs(d['rmse']**2-float(s['mse']))
            if max(dc,dv,dm)>1e-5:
                mismatches.append((t,h,method,dc,dv,dm))
            k15=(t,h,'raw_persistence' if method=='raw_persistence' else 'shared_adaptive')
            if k15 in csv15:
                old=csv15[k15]
                olddifferences.append(dict(origin=t,horizon=h,method=method,
                     old_correlation=float(old['correlation']),recomputed_correlation=d['corr'],
                     old_variance_ratio=float(old['spatial_variance_ratio']),recomputed_variance_ratio=d['variance'],
                     delta_correlation=d['corr']-float(old['correlation']),
                     delta_variance_ratio=d['variance']-float(old['spatial_variance_ratio'])))
            rows.append(dict(origin=t,horizon=h,method=method,
                 rmse=d['rmse'],correlation=d['corr'],spatial_variance_ratio=d['variance']))
    if mismatches:
        print('FAIL: recomputation disagrees with Step16; no figures/CSVs written.')
        for x in mismatches[:15]: print('MISMATCH',x)
        raise ValueError(f'{len(mismatches)} Step16 mismatches; investigate before plotting')
    print(f'PASS: {len(rows)} matched metrics (22 origins x 3 horizons x 2 methods); Step16 within 1e-5.')
    selected=sorted({int(r['origin']) for r in csv15.values()})
    if len(selected)!=3 or not set(selected).issubset(origins):
        raise ValueError(f'Unexpected Step15 representative origins {selected}')
    print('Representative origins:',selected)
    for r in olddifferences:
        if r['method']=='adaptive_forecast' and r['horizon']==500:
            print(f"Step15 OLD vs recomputed: t={r['origin']} h=500 corr {r['old_correlation']:.5f}->{r['recomputed_correlation']:.5f}, variance {r['old_variance_ratio']:.5f}->{r['recomputed_variance_ratio']:.5f}")
    summary=[]
    for group_name, subset in [('all_22',origins),('selected_3',selected)]:
        for method in ('raw_persistence','adaptive_forecast'):
            for h in HORIZONS:
                sub=[r for r in rows if r['method']==method and r['horizon']==h and r['origin'] in subset]
                summary.append(dict(group=group_name,method=method,horizon=h,n=len(sub),
                    rmse=np.mean([r['rmse'] for r in sub]),
                    correlation=np.mean([r['correlation'] for r in sub]),
                    spatial_variance_ratio=np.mean([r['spatial_variance_ratio'] for r in sub])))
    FIG.mkdir(exist_ok=True);RES.mkdir(exist_ok=True)
    # Do not overwrite an already generated Step17C file; rename/remove it only after inspecting results.
    targets=[RES/'Step17C_structure_origin.csv',RES/'Step17C_structure_summary.csv',
             RES/'Step17C_old_vs_recomputed.csv',FIG/'Fig25_Step17C_recomputed.png',
             FIG/'Fig27_Step17C_unified_metrics.png']
    for p in targets:
        if p.exists(): raise FileExistsError(f'Output already exists: {p}. Move aside before rerunning.')
    write_rows(targets[0],rows);write_rows(targets[1],summary);write_rows(targets[2],olddifferences)
    fig,ax=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    for method,label in [('raw_persistence','Persistence'),('adaptive_forecast','Shared VAE adaptive')]:
        data=[r for r in summary if r['group']=='selected_3' and r['method']==method]
        x=np.array([r['horizon'] for r in data])/FS
        ax[0].plot(x,[r['correlation'] for r in data],'-o',label=label)
        ax[1].plot(x,[r['spatial_variance_ratio'] for r in data],'-o',label=label)
    ax[0].set(ylabel='Spatial correlation (U and V)',xlabel='Forecast horizon (s)')
    ax[1].set(ylabel='Predicted / true spatial variance',xlabel='Forecast horizon (s)')
    for a in ax:a.grid(alpha=.25);a.legend()
    fig.suptitle('Recomputed on Step15 representative origins (3 only)')
    fig.savefig(targets[3],dpi=220);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    for group_name,group_label,ls in [('all_22','All 22','-'),('selected_3','Selected 3','--')]:
        for method,label in [('raw_persistence','Persistence'),('adaptive_forecast','Shared VAE adaptive')]:
            sub=[r for r in summary if r['group']==group_name and r['method']==method]
            x=np.array([r['horizon'] for r in sub])/FS
            ax[0].plot(x,[r['correlation'] for r in sub],ls+'o',label=f'{label} / {group_label}')
            ax[1].plot(x,[r['spatial_variance_ratio'] for r in sub],ls+'o',label=f'{label} / {group_label}')
    ax[0].set(xlabel='Forecast horizon (s)',ylabel='Spatial correlation (U and V)')
    ax[1].set(xlabel='Forecast horizon (s)',ylabel='Predicted / true spatial variance')
    for a in ax:a.grid(alpha=.25);a.legend(fontsize=8)
    fig.suptitle('Recomputed common-model metrics: representative sample vs entire test cohort')
    fig.savefig(targets[4],dpi=220);plt.close(fig)
    for p in targets:print('Saved:',p)
    print('CAUTION: all origins from one acquisition; predictions remain exploratory; ROI alignment provisional.')
    print('NOTE: this does not determine why historical Step15 adaptive metrics differed; preserve originals.')

if __name__=='__main__':main()
