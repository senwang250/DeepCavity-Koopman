"""Step19: paired latent-deviation vs physical-structure diagnostics.
Exploratory post-hoc audit: descriptive correlations only, NOT causal proof.
Reads Step18 and verified Step17C files; does not train or overwrite past results.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'
FIG=ROOT/'figures'
LAT=RES/'Step18_latent_rollout_origin.csv'
PHY=RES/'Step17C_structure_origin.csv'
OUT=RES/'Step19_latent_physical_paired.csv'
SUM=RES/'Step19_latent_physical_summary.csv'
PLOT=FIG/'Fig29_latent_physical_coupling.png'
HORIZONS=(200,300,500)
FS=700.0


def read_csv(path):
    if not path.is_file(): raise FileNotFoundError(f'Missing input: {path}')
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def corr(x,y):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    if len(x)<3 or np.std(x)<1e-12 or np.std(y)<1e-12: return float('nan')
    return float(np.corrcoef(x,y)[0,1])


def rank_average(x):
    x=np.asarray(x,dtype=float)
    order=np.argsort(x,kind='stable')
    ranks=np.empty(len(x),dtype=float)
    i=0
    while i<len(x):
        j=i+1
        while j<len(x) and x[order[j]]==x[order[i]]:j+=1
        ranks[order[i:j]]=(i+j-1)/2+1
        i=j
    return ranks


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    latent=read_csv(LAT)
    physical=read_csv(PHY)
    assert all('origin' in r and 'horizon' in r for r in latent+physical)
    lat={}
    for r in latent:
        key=(int(r['origin']),int(r['horizon']))
        if key[1] not in HORIZONS:continue
        if key in lat:raise ValueError(f'Duplicate latent key {key}')
        lat[key]=r
    phy={}
    for r in physical:
        if r['method']!='adaptive_forecast':continue
        key=(int(r['origin']),int(r['horizon']))
        if key in phy:raise ValueError(f'Duplicate physical adaptive key {key}')
        phy[key]=r
    if set(lat)!=set(phy):
        raise ValueError(f'Key mismatch: latent only={sorted(set(lat)-set(phy))[:5]}, physical only={sorted(set(phy)-set(lat))[:5]}')
    if {h for _,h in lat}!=set(HORIZONS):
        raise ValueError(f'Unexpected target horizons: {sorted({h for _,h in lat})}')
    origins=sorted({t for t,h in lat})
    if len(origins)!=22 or len(lat)!=22*3:
        raise ValueError(f'Expected 22 origins x 3 horizons, got {len(origins)} origins and {len(lat)} records')
    paired=[]
    for (t,h) in sorted(lat):
        a=lat[(t,h)];b=phy[(t,h)]
        paired.append(dict(origin=t,horizon=h,seconds=h/FS,
            latent_deviation_ratio=float(a['predicted_to_true_deviation_ratio']),
            latent_rmse=float(a['latent_rmse']),
            latent_persistence_rmse=float(a['latent_persistence_rmse']),
            spectral_radius=float(a['spectral_radius']),
            sigma_max=float(a['sigma_max']),
            spatial_correlation=float(b['correlation']),
            spatial_variance_ratio=float(b['spatial_variance_ratio']),
            velocity_rmse=float(b['rmse'])))
    summaries=[]
    for h in HORIZONS:
        group=[r for r in paired if r['horizon']==h]
        ld=[r['latent_deviation_ratio'] for r in group]
        sv=[r['spatial_variance_ratio'] for r in group]
        sc=[r['spatial_correlation'] for r in group]
        sr=[r['spectral_radius'] for r in group]
        summaries.append(dict(horizon=h,seconds=h/FS,n=len(group),
            latent_ratio_mean=np.mean(ld),spatial_variance_mean=np.mean(sv),
            spatial_correlation_mean=np.mean(sc),
            pearson_latent_vs_variance=corr(ld,sv),
            spearman_latent_vs_variance=corr(rank_average(ld),rank_average(sv)),
            pearson_latent_vs_correlation=corr(ld,sc),
            pearson_radius_vs_variance=corr(sr,sv)))
    for p in [OUT,SUM,PLOT]:
        if p.exists(): raise FileExistsError(f'Refusing to overwrite: {p}')
    RES.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
    write_csv(OUT,paired);write_csv(SUM,summaries)
    fig,axs=plt.subplots(1,3,figsize=(15,4.7),constrained_layout=True)
    for h in HORIZONS:
        g=[r for r in paired if r['horizon']==h]
        axs[0].scatter([r['latent_deviation_ratio'] for r in g],
            [r['spatial_variance_ratio'] for r in g],label=f'{h} frames ({h/FS:.3f} s)',alpha=.75)
        axs[1].scatter([r['latent_deviation_ratio'] for r in g],
            [r['spatial_correlation'] for r in g],label=f'{h} frames',alpha=.75)
        axs[2].scatter([r['spectral_radius'] for r in g],
            [r['spatial_variance_ratio'] for r in g],label=f'{h} frames',alpha=.75)
    axs[0].set(xlabel='Latent deviation ratio',ylabel='Spatial variance ratio',title='Latent vs physical amplitude')
    axs[1].set(xlabel='Latent deviation ratio',ylabel='Spatial correlation (U,V)',title='Latent vs physical pattern')
    axs[2].set(xlabel='Koopman spectral radius',ylabel='Spatial variance ratio',title='Operator spectrum vs amplitude')
    for a in axs:a.grid(alpha=.25);a.legend(fontsize=8)
    fig.suptitle('Step19: paired descriptive associations (22 dependent origins; one acquisition)')
    fig.savefig(PLOT,dpi=200);plt.close(fig)
    print('PASS Step19: 66 exact matched rows (22 origins x 3 horizons), adaptive forecast only.')
    for r in summaries:
        print(f"h={r['horizon']} ({r['seconds']:.3f}s) "+
              f"latent ratio={r['latent_ratio_mean']:.4f}, spatial variance={r['spatial_variance_mean']:.4f}, "+
              f"Pearson(latent,variance)={r['pearson_latent_vs_variance']:+.4f}, "+
              f"Spearman={r['spearman_latent_vs_variance']:+.4f}, "+
              f"Pearson(latent,corr)={r['pearson_latent_vs_correlation']:+.4f}")
    for p in [OUT,SUM,PLOT]:print('Saved:',p)
    print('CAUTION: descriptive associations only, no causality, p-values or independent-replicate significance.')
    print('CAUTION: latent ratio and physical spatial variance are distinct quantities.')

if __name__=='__main__':main()
