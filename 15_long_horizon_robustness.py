"""Step15: paired long-horizon uncertainty and structural preservation.
Uses Step14 origins/params; no refitting or test-based tuning.
Requires Step14 full results and trained Step10 checkpoint for flow snapshots.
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
FS=700.; ULID=0.819
HS=[100,200,300,400,500]
METHODS=['pod_adaptive','shared_adaptive']
B=3000; BLOCK=4; SEED=42

def module(name,file):
    spec=spec_from_file_location(name,ROOT/file)
    obj=module_from_spec(spec);spec.loader.exec_module(obj);return obj

def save_csv(path,rows):
    if rows:
        with open(path,'w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

def paired_analysis():
    path=RES/'Step14_long_horizon_origin_errors.csv'
    with open(path,encoding='utf-8',newline='') as f: raw=list(csv.DictReader(f))
    data={(r['method'],int(r['origin']),int(r['horizon'])):float(r['mse_uv']) for r in raw}
    origins=sorted({t for m,t,h in data if m=='raw_persistence' and h==500})
    if len(origins)!=22: raise ValueError(f'Expected 22 Step14 origins, got {len(origins)}')
    rng=np.random.default_rng(SEED); n=len(origins)
    indices=np.empty((B,n),dtype=int)
    for b in range(B):
        starts=rng.integers(0,n,size=int(np.ceil(n/BLOCK)))
        indices[b]=np.concatenate([(s+np.arange(BLOCK))%n for s in starts])[:n]
    out=[]
    for h in HS:
        p=np.array([data['raw_persistence',t,h] for t in origins]); p_rmse=np.sqrt(p.mean())
        for m in METHODS:
            if any((m,t,h) not in data for t in origins):
                print(f'SKIP {m}: missing complete Step14 data; rerun Step14 locally without --pod-only')
                continue
            q=np.array([data[m,t,h] for t in origins]); q_rmse=np.sqrt(q.mean())
            # Paired difference of aggregate RMSE, not arithmetic mean of per-origin RMSEs.
            delta=np.sqrt(p[indices].mean(axis=1))-np.sqrt(q[indices].mean(axis=1))
            lo,hi=np.quantile(delta,[.025,.975]); improvement=(p_rmse-q_rmse)/p_rmse*100
            wins=int(np.sum(q<p))
            out.append(dict(method=m,horizon_frames=h,horizon_s=h/FS,n_origins=n,
                            persistence_rmse=p_rmse,model_rmse=q_rmse,
                            difference_rmse=p_rmse-q_rmse,relative_improvement_pct=improvement,
                            better_origins=wins,bootstrap_low=lo,bootstrap_high=hi,
                            bootstrap_resamples=B,block_origins=BLOCK))
    save_csv(RES/'Step15_long_horizon_bootstrap.csv',out)
    fig,ax=plt.subplots(figsize=(9,5.4))
    for m,label in [('pod_adaptive','POD adaptive'),('shared_adaptive','Shared VAE adaptive')]:
        sub=[r for r in out if r['method']==m]
        ax.errorbar([r['horizon_s'] for r in sub],[r['difference_rmse'] for r in sub],
                    yerr=[[r['difference_rmse']-r['bootstrap_low'] for r in sub],
                          [r['bootstrap_high']-r['difference_rmse'] for r in sub]],
                    marker='o',capsize=4,label=label)
    ax.axhline(0,color='gray',ls='--');ax.grid(alpha=.25)
    ax.set(xlabel='Forecast horizon (s)',ylabel='Persistence RMSE - model RMSE (U/U_lid)',
           title='Paired moving-block bootstrap (22 common origins)')
    ax.legend();fig.tight_layout();fig.savefig(FIG/'Fig23_long_horizon_bootstrap.png',dpi=220);plt.close(fig)
    return out,origins

def structural_examples(origins):
    import torch
    torch.set_num_threads(2)
    with np.load(RES/'Step04_nearwall_0p1_sharedgrid.npz',allow_pickle=False) as f:
        truth=np.array(f['uv_star'],dtype=np.float32)
    with np.load(RES/'Step12_nearwall_POD_trainonly.npz',allow_pickle=False) as f:
        mean=np.array(f['mean'],dtype=np.float64)
        basis=np.array(f['components'][:20],dtype=np.float64)
        coef=np.array(f['coefficients'][:,:20],dtype=np.float64)
    with np.load(RES/'Step11_shared_pca_trainonly.npz',allow_pickle=False) as f:
        wall=np.array(f['nearwall_pca'][:,:20],dtype=np.float64)
        pc=np.array(f['components'][:20],dtype=np.float32)
        zmean=np.array(f['mean'],dtype=np.float32)
    ck=torch.load(ROOT/'models'/'Step10_shared_betaVAE_best.pth',map_location='cpu',weights_only=True)
    arch=module('vae_s15','05_beta_vae_train.py')
    net=arch.FlowVAE40x18(50).cpu().eval();net.load_state_dict(ck['model_state'],strict=True)
    normmean=ck['mean'].cpu().numpy().astype(np.float32)
    normstd=ck['std'].cpu().numpy().astype(np.float32)
    pod=module('pod_s15','12_pod_dmd_baseline.py'); koop=module('koop_s15','08B_adaptive_koopman.py')
    # Representative origins chosen deterministically from available timestamps, NOT by errors.
    chosen=[origins[len(origins)//4],origins[len(origins)//2],origins[3*len(origins)//4]]
    h_list=[200,300,500]
    all_rows=[]; panels=[]
    for t in chosen:
        kp,bp=pod.fit(coef[t-149:t+1],1e-6)
        kv,bv=koop.fit(wall[t-149:t+1],1e-6)
        pstate=coef[t].copy();vstate=wall[t].copy()
        forecasts={}
        for step in range(1,max(h_list)+1):
            pstate=pstate@kp+bp;vstate=vstate@kv+bv
            if step in h_list: forecasts[step]=(pstate.copy(),vstate.copy())
        for h in h_list:
            tru=truth[t+h]
            pred_pod=(mean+forecasts[h][0]@basis).reshape(40,18,2).astype(np.float32)
            zz=(forecasts[h][1].astype(np.float32)@pc+zmean)[None,:]
            with torch.inference_mode():
                pred_vae=net.decode(torch.from_numpy(zz)).numpy().transpose(0,2,3,1)[0]*normstd+normmean
            pred_raw=truth[t]
            # Spatial correlation of demeaned maps: diagnostic, not an instantaneous physical 'energy budget'.
            for method,pred in [('raw_persistence',pred_raw),('pod_adaptive',pred_pod),('shared_adaptive',pred_vae)]:
                a=(tru-tru.mean((0,1),keepdims=True)).ravel();b=(pred-pred.mean((0,1),keepdims=True)).ravel()
                corr=float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-15))
                energy_ratio=float(np.mean((pred-pred.mean((0,1),keepdims=True))**2)/
                                   (np.mean((tru-tru.mean((0,1),keepdims=True))**2)+1e-15))
                all_rows.append(dict(origin=int(t),horizon=h,method=method,
                    correlation=corr,spatial_variance_ratio=energy_ratio,
                    rmse_uv=float(np.sqrt(np.mean((pred-tru)**2)))))
            panels.append((t,h,tru,pred_raw,pred_pod,pred_vae))
    save_csv(RES/'Step15_structure_snapshots.csv',all_rows)
    # Rows selected from three prechosen origin/horizon pairs; color scales are shared.
    fig,axes=plt.subplots(3,4,figsize=(13,11),constrained_layout=True)
    for row,(t,h,tru,raw,podpred,vaepred) in enumerate(panels[:3]):
        fields=[tru[...,0],raw[...,0],podpred[...,0],vaepred[...,0]]
        vmin=min(float(x.min()) for x in fields);vmax=max(float(x.max()) for x in fields)
        for j,(a,fld) in enumerate(zip(axes[row],fields)):
            fld = np.squeeze(fld)
            img=a.imshow(fld,origin='lower',extent=(0,100,0,300),vmin=vmin,vmax=vmax,cmap='RdBu_r',aspect='auto')
            if row==0:a.set_title(['True U','Raw persistence','POD adaptive','Shared VAE adaptive'][j])
            if j==0:a.set_ylabel(f'origin={t}, h={h}\nY (mm)')
            if row==2:a.set_xlabel('X (mm)')
        fig.colorbar(img,ax=axes[row,:],fraction=.02,pad=.01,label='U / U_lid')
    fig.savefig(FIG/'Fig24_long_horizon_velocity_fields.png',dpi=200);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.3),constrained_layout=True)
    for method,label in [('raw_persistence','Persistence'),('pod_adaptive','POD adaptive'),('shared_adaptive','Shared VAE adaptive')]:
        sub=[r for r in all_rows if r['method']==method]
        xx=sorted(set(r['horizon'] for r in sub))
        axs[0].plot(np.array(xx)/FS,[np.mean([r['correlation'] for r in sub if r['horizon']==h]) for h in xx],'-o',label=label)
        axs[1].plot(np.array(xx)/FS,[np.mean([r['spatial_variance_ratio'] for r in sub if r['horizon']==h]) for h in xx],'-o',label=label)
    axs[0].set(xlabel='Forecast horizon (s)',ylabel='Spatial correlation')
    axs[1].set(xlabel='Forecast horizon (s)',ylabel='Predicted / true spatial variance')
    for a in axs:a.grid(alpha=.25);a.legend(fontsize=8)
    fig.savefig(FIG/'Fig25_structure_preservation.png',dpi=220);plt.close(fig)
    return len(all_rows)

def main():
    FIG.mkdir(exist_ok=True);RES.mkdir(exist_ok=True)
    rows,origins=paired_analysis()
    print(f'PASS: Step15 paired bootstrap, {len(origins)} matched origins; saved Fig23 and CSV')
    for r in rows:
        if r['horizon_frames'] in [200,300,500]:
            print(f"{r['method']} h={r['horizon_frames']}: gain={r['relative_improvement_pct']:+.2f}% "
                  f"wins={r['better_origins']}/22, CI=[{r['bootstrap_low']:+.5f},{r['bootstrap_high']:+.5f}]")
    try:
        n=structural_examples(origins)
        print(f'PASS: structural snapshots ({n} records), Fig24-Fig25 and CSV')
    except (FileNotFoundError,ModuleNotFoundError) as e:
        print(f'Structure diagnostics not generated: {e}. Copy model/inputs and rerun locally.')
    print('NOTE: block-bootstrap intervals are exploratory; no independent-replicate significance inference.')
    print('NOTE: samples across two planes are asynchronous; registration remains provisional.')

if __name__=='__main__':main()
