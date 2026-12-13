"""Step12: leakage-safe target-plane POD/DMD baseline for Step11B comparison.
Inputs are Step04 nearwall NPZ; no training on validation/test snapshots.
The POD basis/mean are fit ONLY on 0:4900 nearwall samples.
Fixed affine DMD fits nearwall training only; sliding-window affine DMD
fits target measurements up to each forecast origin (causal online adaptation).
Errors are compared in the original nondimensional U,V physical grid.
No cross-plane snapshot matching or claim of physical registration.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'; FIG=ROOT/'figures'
TRAIN, VAL, END = 4900, 5950, 7000
HS=(1,5,10,25,50,100)
FS=700.0
STRIDE=25
WIN=150
DIMS=(5,10,20,40)
RIDGES=(1e-6,1e-3,1e-1)
SELECT_H=(5,10,25,50)


def fit(data,ridge):
    x,y=data[:-1],data[1:]
    mx,my=x.mean(axis=0),y.mean(axis=0)
    a,b=x-mx,y-my
    scale=max(float(np.sum(a*a)/a.shape[1]),1e-12)
    k=np.linalg.solve(a.T@a+ridge*scale*np.eye(a.shape[1]),a.T@b)
    return k,my-mx@k


def forecasts(initial,k,b):
    state=initial.copy()
    result={}
    for h in range(1,max(HS)+1):
        state=state@k+b
        if h in HS: result[h]=state.copy()
    return result


def records_for_split(coeff, truth, mean, basis, d, ridge, split):
    begin,end=split
    yy=coeff[:,:d]
    fixed=fit(yy[:TRAIN],ridge)
    origins=np.arange(begin,end-max(HS),STRIDE,dtype=int)
    records=[]
    for t in origins:
        loc=fit(yy[t-WIN+1:t+1],ridge)
        forecasts_by_method={'pod_fixed':forecasts(yy[t],*fixed),
                             'pod_adaptive':forecasts(yy[t],*loc)}
        for h in HS:
            true=truth[t+h]
            persistence=truth[t]
            for method,pred in [('raw_persistence',persistence),
                                ('pod_persistence',mean+yy[t]@basis[:d]),
                                ('pod_fixed',mean+forecasts_by_method['pod_fixed'][h]@basis[:d]),
                                ('pod_adaptive',mean+forecasts_by_method['pod_adaptive'][h]@basis[:d]),
                                ('pod_oracle',mean+yy[t+h]@basis[:d])]:
                error=pred-true
                records.append(dict(split='validation' if begin==TRAIN else 'test',
                                    dim=d,ridge=ridge,method=method,origin=int(t),
                                    horizon=int(h),mse_uv=float(np.mean(error**2)),
                                    mse_u=float(np.mean(error[0::2]**2)),
                                    mse_v=float(np.mean(error[1::2]**2))))
    return records,len(origins)


def aggregate(rows,hs=HS):
    return {h:{m:float(np.sqrt(np.mean([r['mse_uv'] for r in rows if r['horizon']==h and r['method']==m])))
               for m in ('raw_persistence','pod_persistence','pod_fixed','pod_adaptive','pod_oracle')}
            for h in hs}


def randomized_pod(x,n_components=48,seed=42):
    # Randomized range finder: QR of X.T @ (X @ Omega), with power iterations.
    # Work in feature space (1440 columns), avoid computing a full 4900x1440 SVD.
    rng=np.random.default_rng(seed)
    omega=rng.standard_normal((x.shape[1],n_components+10)).astype(np.float64)
    q,_=np.linalg.qr(x.T@(x@omega),mode='reduced')
    for _ in range(2):
        q,_=np.linalg.qr(x.T@(x@q),mode='reduced')
    small=x@q
    _u,s,vt=np.linalg.svd(small,full_matrices=False)
    basis=vt@q.T
    return basis[:n_components],s[:n_components]


def save_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def main():
    RES.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
    with np.load(RES/'Step04_nearwall_0p1_sharedgrid.npz',allow_pickle=False) as f:
        uv=np.array(f['uv_star'],dtype=np.float32)
        fs=float(f['fs_hz'])
    if uv.shape!=(7000,40,18,2) or abs(fs-FS)>0.01 or not np.isfinite(uv).all():
        raise ValueError('Unexpected source shape, sampling rate, or non-finite data.')
    x=uv.reshape(END,-1).astype(np.float64)
    mean=x[:TRAIN].mean(axis=0)
    basis,singular=randomized_pod(x[:TRAIN]-mean,40)
    # POD projection is defined by TRAIN-derived mean/basis for all splits.
    coeff=(x-mean)@basis.T
    explained=singular**2/np.sum((x[:TRAIN]-mean)**2)
    tuning=[]
    for d in DIMS:
        for ridge in RIDGES:
            rows,n=records_for_split(coeff,x,mean,basis,d,ridge,(TRAIN,VAL))
            mets=aggregate(rows,SELECT_H)
            score=float(np.mean([mets[h]['pod_adaptive'] for h in SELECT_H]))
            tuning.append(dict(dim=d,ridge=ridge,window=WIN,
                               validation_adaptive_rmse=score,validation_origins=n))
        print('Validation finished for POD dimension',d,flush=True)
    # Primary fixed-20D ablation, matching Step11B. Ridge selected only on validation.
    chosen=min((r for r in tuning if r['dim']==20),key=lambda z:z['validation_adaptive_rmse'])
    d,ridge=int(chosen['dim']),float(chosen['ridge'])
    rows,ntest=records_for_split(coeff,x,mean,basis,d,ridge,(VAL,END))
    # Store TEST per-origin errors to support paired statistical comparisons.
    save_csv(RES/'Step12_POD_DMD_test_origins.csv',rows)
    save_csv(RES/'Step12_POD_DMD_validation_tuning.csv',tuning)
    mets=aggregate(rows)
    summary=[]
    for h in HS:
        for method,v in mets[h].items():
            summary.append(dict(dim=d,window=WIN,ridge=ridge,horizon_frames=h,
                                horizon_seconds=h/FS,method=method,rmse_Ulid=v,test_origins=ntest))
    save_csv(RES/'Step12_POD_DMD_metrics.csv',summary)
    np.savez_compressed(RES/'Step12_nearwall_POD_trainonly.npz',
                        mean=mean.astype('float32'),components=basis.astype('float32'),
                        coefficients=coeff.astype('float32'),explained_variance_ratio=explained.astype('float32'),
                        training_end=np.int32(TRAIN))
    fig,ax=plt.subplots(figsize=(9,5.5))
    labels={'raw_persistence':'Raw PIV persistence',
            'pod_persistence':'POD projected persistence',
            'pod_fixed':'POD + fixed DMD','pod_adaptive':'POD + adaptive DMD',
            'pod_oracle':'POD reconstruction (not a forecast)'}
    for method,label in labels.items():
        ax.plot([h/FS for h in HS],[mets[h][method] for h in HS],marker='o',label=label)
    ax.set(xlabel='Prediction horizon (s)',ylabel='RMSE / U_lid',
           title=f'Near-wall TEST: POD-DMD baselines (d={d}, window={WIN})')
    ax.grid(alpha=.25);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(FIG/'Fig20_POD_DMD_baseline.png',dpi=240);plt.close(fig)
    print(f'PASS Step12: dimension={d}, window={WIN}, validation-selected ridge={ridge:g}; test origins={ntest}')
    print(f'POD training variance captured: 20D={explained[:20].sum():.4f}; 40D={explained.sum():.4f} (randomized approximation)')
    for h in [10,50,100]:
        print(f'h={h}: raw persistence={mets[h]["raw_persistence"]:.5f}; '
              f'POD fixed={mets[h]["pod_fixed"]:.5f}; POD adaptive={mets[h]["pod_adaptive"]:.5f}; '
              f'POD oracle={mets[h]["pod_oracle"]:.5f}')
    print('Saved Fig20 and Step12 CSV/NPZ files.')
    print('CAUTION: POD is target-plane trained (not zero-shot), and data registration is provisional. Compare against shared VAE trained with target data.')

if __name__=='__main__':main()
