#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""0.850 -> 0.530 m/s anchored-delta control: frozen representation + frozen
source-condition Koopman, compared with a separately labelled *target-adaptive*
Koopman variant. 0.53 PIV is never used to fit source scalers, POD, PCA or
source Koopman. Target-adaptive updates only use observations up to the origin.

Source native 39x18 original 0.85 PIV; target standardized ROI from 0.53
(40x18), mapped in the same nonparametric 40->39 + orientation convention
as the prior frozen reconstruction test. Normalized cavity physical area is
0.1 m x 0.3 m, from the supplied experimental geometry.

Requires: numpy, scipy/sklearn, torch, matplotlib, and the existing
05_beta_vae_train.py, 08B_adaptive_koopman.py, analyze_085_original_arch.py.

Windows example:
py -3 .\\forecast_085_to_053_frozen_dynamics.py `
  --source .\\native_npz `
  --target .\\analysis_053\\053_two_planes_common_roi_40x18.npz `
  --pod .\\recalculation\\POD_original_training_protocol.npz `
  --runs .\\recalculation_50_refined .\\recalculation_50_seed43 .\\recalculation_50_seed44 `
  --seeds 42 43 44 `
  --out .\\transfer_085_to_053_dynamics
"""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import numpy as np
import torch
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SOURCE_TRAIN=1959
TARGET_TRAIN=1469
TARGET_TEST=1784
TARGET_END=2099
FS=700.0
PLANE_NAMES=('0.1','0.5')


def load_module(path,label):
    spec=spec_from_file_location(label,str(path))
    if spec is None or spec.loader is None:raise FileNotFoundError(path)
    mod=module_from_spec(spec);spec.loader.exec_module(mod);return mod


def csvwrite(path,rows):
    if not rows: raise ValueError('No rows')
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def read_source(directory):
    vals=[]
    for key in ('01','05'):
        p=Path(directory)/f'PIV_UV_{key}_native_grid.npz'
        with np.load(p,allow_pickle=False) as dat:
            u=np.asarray(dat['u_mms'],dtype=np.float32)
            v=np.asarray(dat['v_mms'],dtype=np.float32)
            fs=float(dat['sampling_Hz'])
        assert u.shape==v.shape==(2799,39,18),p
        assert np.isclose(fs,FS)
        vals.append(np.stack([u,v],axis=1)/850.0)
    return np.ascontiguousarray(np.stack(vals),dtype=np.float32)


def read_target(directory):
    with np.load(directory,allow_pickle=False) as d:
        arr=np.asarray(d['uv_mms'],dtype=np.float32)/530.0
        fs=float(d['fs_hz'])
    assert arr.shape==(2,TARGET_END,2,40,18),arr.shape
    assert np.isclose(fs,FS)
    # Identical deterministic mapping to the previous 0.850->0.530 frozen test.
    # No learned parameters, no access to the target forecast outcomes.
    idx=np.linspace(0,39,39)
    i=np.floor(idx).astype(int)
    j=np.minimum(i+1,39)
    w=(idx-i).astype(np.float32)
    arr=arr[:,:,:,i,:]*(1-w)[None,None,None,:,None]+arr[:,:,:,j,:]*w[None,None,None,:,None]
    return np.ascontiguousarray(arr[:,:,:,::-1,:],dtype=np.float32)


def encode(model,data,batch=128):
    output=[]
    with torch.inference_mode():
        for i in range(0,len(data),batch):
            x=torch.from_numpy(np.ascontiguousarray(data[i:i+batch]))
            z,_=model.encode(x)
            output.append(z.cpu().numpy())
    return np.concatenate(output).astype(np.float64)


def decode(model,z,mean,std,batch=128):
    outputs=[]
    with torch.inference_mode():
        for i in range(0,len(z),batch):
            x=torch.from_numpy(np.ascontiguousarray(z[i:i+batch],dtype=np.float32))
            outputs.append(model.decode(x).cpu().numpy())
    p=np.concatenate(outputs)*std+mean
    return np.asarray(p,dtype=np.float32)


def predict_many(start,k,b,horizons):
    state=np.asarray(start,dtype=np.float64).copy()
    ans={}
    check=set(horizons)
    for h in range(1,max(horizons)+1):
        state=state@k+b
        if h in check: ans[h]=state.copy()
    return ans


def measured_metrics(pred,true):
    delta=pred.astype(np.float64)-true.astype(np.float64)
    mse=float(np.mean(delta*delta))
    a=pred.astype(np.float64)-pred.mean(axis=(-2,-1),keepdims=True)
    b=true.astype(np.float64)-true.mean(axis=(-2,-1),keepdims=True)
    corr=float(np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-15))
    variance_ratio=float(np.mean(a*a)/(np.mean(b*b)+1e-15))
    return mse,corr,variance_ratio


def main(a):
    torch.set_num_threads(max(1,a.threads))
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    here=Path(__file__).resolve().parent
    arch=load_module(here/'05_beta_vae_train.py','s05_085_to_053')
    adapter=load_module(here/'analyze_085_original_arch.py','adapt_085_to_053')
    koop=load_module(here/'08B_adaptive_koopman.py','step08_085_to_053')
    source=read_source(a.source)
    target=read_target(Path(a.target))
    assert np.isfinite(source).all() and np.isfinite(target).all()
    hs=sorted(set(a.horizons))
    assert hs and 1<=min(hs) and max(hs)<=150
    origins=np.arange(TARGET_TEST,TARGET_END-max(hs),a.stride,dtype=int)
    if len(origins)<4:raise ValueError('Too few common forecast origins')
    if not len(a.runs)==len(a.seeds):raise ValueError('--runs and --seeds mismatch')
    print(f'SOURCE frozen train frames 0..{SOURCE_TRAIN-1}; TARGET test origins: {len(origins)}, '
          f'first={origins[0]}, last={origins[-1]}, horizon max={max(hs)}',flush=True)
    # Source-fitted POD and mean/std.  Never refit on target.
    with np.load(a.pod,allow_pickle=False) as f:
        v=np.asarray(f['components'][:20],dtype=np.float64)
        pod_mean=np.asarray(f['mean'],dtype=np.float32)
        pod_std=np.asarray(f['std'],dtype=np.float32)
    if v.shape!=(20,1404) or pod_mean.shape!=(1,2,39,18) or pod_std.shape!=(1,2,1,1):
        raise ValueError('Wrong source POD or preprocessing shape')
    source_z=(source-pod_mean[None])/pod_std[None]
    target_z=(target-pod_mean[None])/pod_std[None]
    pod_source=source_z.reshape(2,2799,-1).astype(np.float64)@v.T
    pod_target=target_z.reshape(2,TARGET_END,-1).astype(np.float64)@v.T
    results=[]
    histories=[]
    # Source-fitted measurement-independent methods are computed once.
    source_pod_koop=[koop.fit(seq[:SOURCE_TRAIN],a.ridge) for seq in pod_source]
    source_pod_radius=[float(max(abs(np.linalg.eigvals(kk)))) for kk,_ in source_pod_koop]
    all_methods=('POD','AE','beta-VAE')
    for runfolder,seed in zip(a.runs,a.seeds):
        runfolder=Path(runfolder)
        print(f'Loading frozen 0.850 weights: run={runfolder.name}, input seed={seed}',flush=True)
        models={}
        for method in ('AE','beta-VAE'):
            modelseed=seed+50+(10000 if method=='beta-VAE' else 0)
            ckpath=runfolder/f'original_arch_{method.replace("-","_")}_50d_seed{modelseed}.pth'
            if not ckpath.is_file():raise FileNotFoundError(ckpath)
            ck=torch.load(ckpath,map_location='cpu',weights_only=True)
            model=adapter.NativeAdapter(arch.FlowVAE40x18,50,variational=(method=='beta-VAE')).eval().cpu()
            model.load_state_dict(ck['state_dict'],strict=True)
            mean=ck['mean'].cpu().numpy().astype(np.float32)
            std=ck['std'].cpu().numpy().astype(np.float32)
            if mean.shape!=(1,2,39,18) or std.shape!=(1,2,1,1):raise ValueError('Unexpected source scaler')
            if not np.allclose(mean,pod_mean,atol=1e-7) or not np.allclose(std,pod_std,atol=1e-7):
                raise ValueError('Training normalizers do not match the source POD (critical)')
            source_scaled=np.ascontiguousarray((source-mean[None])/std[None],dtype=np.float32)
            target_scaled=np.ascontiguousarray((target-mean[None])/std[None],dtype=np.float32)
            src_lat=np.stack([encode(model,source_scaled[i]) for i in range(2)])
            tar_lat=np.stack([encode(model,target_scaled[i]) for i in range(2)])
            # Single frozen PCA: source train, jointly across two independent planes.
            pca=PCA(n_components=20,svd_solver='full')
            pca.fit(src_lat[:,:SOURCE_TRAIN].reshape(-1,50))
            sscore=pca.transform(src_lat.reshape(-1,50)).reshape(2,2799,20)
            tscore=pca.transform(tar_lat.reshape(-1,50)).reshape(2,TARGET_END,20)
            models[method]=dict(model=model,pca=pca,source_score=sscore,
                                target_score=tscore,target_lat=tar_lat,
                                std=std,mean=mean)
        for pi,plane in enumerate(PLANE_NAMES):
            truth=target[pi]
            score={
                'POD':pod_target[pi],
                'AE':models['AE']['target_score'][pi],
                'beta-VAE':models['beta-VAE']['target_score'][pi]
            }
            source_op={
                'POD':source_pod_koop[pi],
                'AE':koop.fit(models['AE']['source_score'][pi,:SOURCE_TRAIN],a.ridge),
                'beta-VAE':koop.fit(models['beta-VAE']['source_score'][pi,:SOURCE_TRAIN],a.ridge)
            }
            radii={method:float(max(abs(np.linalg.eigvals(k)))) for method,(k,_) in source_op.items()}
            for method in all_methods:
                histories.append(dict(run=runfolder.name,seed=seed,plane=plane,
                                      method=method,operator='source_fixed',
                                      spectral_radius=radii[method],training_velocity_mps=0.850))
            # Reference flow is source-conditioned and independent of target data.
            source_mean=source[pi,:SOURCE_TRAIN].mean(axis=0)
            target_train_mean=truth[:TARGET_TRAIN].mean(axis=0) # diagnostic target-assisted baseline
            for t in origins:
                prediction={}
                for name in all_methods:
                    seq=score[name]
                    prediction[(name,'source_fixed')]=predict_many(seq[t],*source_op[name],hs)
                    # The only target-adaptive option, clearly separated in all outputs.
                    local=koop.fit(seq[t-a.window+1:t+1],a.ridge)
                    prediction[(name,'target_online_adaptive')]=predict_many(seq[t],*local,hs)
                # Anchored-delta prediction: use the observed field at origin
                # as the anchor; predict only the modelled temporal increment.
                # No future ground truth is used in forming either prediction.
                current_recons={}
                for method in all_methods:
                    z_now=score[method][t]
                    if method=='POD':
                        current_recons[method]=(z_now@v).reshape(2,39,18)*pod_std[0]+pod_mean[0]
                    else:
                        dat=models[method]
                        z_full=dat['pca'].inverse_transform(z_now.reshape(1,-1))
                        current_recons[method]=decode(dat['model'],z_full,dat['mean'],dat['std'])[0]
                for h in hs:
                    future=truth[t+h]
                    simple={
                        'raw_persistence':truth[t],
                        'source_train_mean':source_mean,
                        'target_train_mean_diagnostic':target_train_mean,
                    }
                    for method in ('POD','AE','beta-VAE'):
                        futurecoef=score[method][t+h]
                        for typ in ('source_fixed','target_online_adaptive','oracle_PCA20'):
                            val=futurecoef if typ=='oracle_PCA20' else prediction[(method,typ)][h]
                            if method=='POD':
                                y=(val@v).reshape(2,39,18)*pod_std[0]+pod_mean[0]
                            else:
                                dat=models[method]
                                latent=dat['pca'].inverse_transform(val.reshape(1,-1))
                                y=decode(dat['model'],latent,dat['mean'],dat['std'])[0]
                            simple[f'{method}_{typ}']=y
                            if typ in ('source_fixed','target_online_adaptive'):
                                # Raw PIV observation at t plus decoded latent increment
                                # cancels static reconstruction/mean offset at origin.
                                simple[f'{method}_{typ}_anchored']=truth[t] + (y-current_recons[method])
                        if method!='POD':
                            dat=models[method]
                            full=dat['target_lat'][pi,t+h].reshape(1,50)
                            simple[f'{method}_oracle_full50']=decode(dat['model'],full,dat['mean'],dat['std'])[0]
                    for name,pred in simple.items():
                        if not np.isfinite(pred).all():raise FloatingPointError(f'Nonfinite predictions in {name}')
                        mse,corr,var=measured_metrics(pred,future)
                        results.append(dict(run=runfolder.name,seed=seed,plane=plane,
                                            origin=int(t),horizon=int(h),seconds=h/FS,
                                            method=name,mse_uv=mse,spatial_corr=corr,
                                            spatial_variance_ratio=var))
            print(f'  plane={plane}, origins={len(origins)}, horizons={hs}, '
                  f'source spectral radius POD={radii["POD"]:.4f}, AE={radii["AE"]:.4f}, '
                  f'beta-VAE={radii["beta-VAE"]:.4f}',flush=True)
    csvwrite(out/'per_origin_mse.csv',results)
    csvwrite(out/'source_operator_diagnostics.csv',histories)
    byrun=[]
    for runfolder,seed in zip(a.runs,a.seeds):
        for plane in PLANE_NAMES:
            for h in hs:
                labels=sorted({r['method'] for r in results})
                for label in labels:
                    matching=[r for r in results if r['run']==Path(runfolder).name and r['plane']==plane and r['horizon']==h and r['method']==label]
                    byrun.append(dict(run=Path(runfolder).name,seed=seed,plane=plane,horizon=h,
                                     seconds=h/FS,method=label,n_origins=len(matching),
                                     RMSE=float(np.sqrt(np.mean([r['mse_uv'] for r in matching]))),
                                     spatial_corr=float(np.mean([r['spatial_corr'] for r in matching])),
                                     spatial_variance_ratio=float(np.mean([r['spatial_variance_ratio'] for r in matching]))))
    csvwrite(out/'per_seed_summary.csv',byrun)
    summed=[]
    for plane in PLANE_NAMES:
        for h in hs:
            for label in sorted({r['method'] for r in byrun}):
                sel=[r for r in byrun if r['plane']==plane and r['horizon']==h and r['method']==label]
                rr=np.asarray([r['RMSE'] for r in sel],dtype=np.float64)
                base=np.asarray([r['RMSE'] for r in byrun if r['plane']==plane and r['horizon']==h and r['method']=='raw_persistence'])
                summed.append(dict(plane=plane,horizon=h,seconds=h/FS,method=label,
                                   n_seeds=len(rr),n_origins_per_seed=sel[0]['n_origins'],
                                   RMSE_mean=float(rr.mean()),RMSE_sd=float(rr.std(ddof=1)) if len(rr)>1 else None,
                                   skill_vs_persistence=float(1-rr.mean()/base.mean()),
                                   corr_mean=float(np.mean([r['spatial_corr'] for r in sel])),
                                   spatial_variance_ratio_mean=float(np.mean([r['spatial_variance_ratio'] for r in sel]))))
    csvwrite(out/'forecast_summary.csv',summed)
    methods=['raw_persistence',
             'POD_source_fixed','AE_source_fixed','beta-VAE_source_fixed',
             'POD_source_fixed_anchored','AE_source_fixed_anchored','beta-VAE_source_fixed_anchored',
             'POD_target_online_adaptive_anchored','AE_target_online_adaptive_anchored','beta-VAE_target_online_adaptive_anchored']
    fig,axes=plt.subplots(1,2,figsize=(13.0,4.4),layout='constrained')
    for i,plane in enumerate(PLANE_NAMES):
        ax=axes[i]
        for method in methods:
            rr=sorted((r for r in summed if r['plane']==plane and r['method']==method),key=lambda x:x['horizon'])
            ax.plot([r['seconds'] for r in rr],[r['RMSE_mean'] for r in rr],marker='o',markersize=3,label=method)
        ax.set(xlabel='Forecast horizon (s)',ylabel='RMSE / Uref',title=f'z/W = {plane}')
        ax.tick_params(direction='in');ax.grid(alpha=0.2)
    axes[1].legend(fontsize=7,loc='best')
    fig.savefig(out/'forecast_anchor_correction_comparison.png',dpi=200)
    plt.close(fig)
    meta={
        'purpose':'0.850->0.530 m/s frozen representation and frozen source-fitted Koopman prediction',
        'source_velocity_mps':0.85,'target_velocity_mps':0.53,
        'source_train_frames':SOURCE_TRAIN,'target_train_diagnostic_end':TARGET_TRAIN,
        'target_test_start':TARGET_TEST,'target_record_end':TARGET_END,
        'n_common_test_origins':len(origins),'origin_start':int(origins[0]),'origin_last':int(origins[-1]),
        'horizons':hs,'stride':a.stride,'window':a.window,'ridge':a.ridge,
        'grid':'source 39x18, target relative ROI 40x18 -> 39x18 + vertical orientation matched',
        'physical_domain_m':'L=0.10,H=0.30',
        'frozen_objects':'0.850 source channel mean, std, POD, AE/beta-VAE checkpoints, PCA20, and source fixed Koopman operators',
        'target_input_at_prediction_origin':'observed current target state permitted',
        'target_online_adaptive':'clearly separate: re-fits local operator from target past 150 frames up to origin',
        'target_train_mean_diagnostic':'target assisted benchmark, not source-zero-shot',
        'warning':'17 overlap-correlated origins for h=150, three seeds are not independent physical experiments'
    }
    (out/'run_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print('ALL COMPLETE:',out.resolve())
    print('Anchored-delta methods are prediction variants, NOT the original frozen Koopman forecasts.')
    for plane in PLANE_NAMES:
        print('== Anchored delta vs persistence at longest horizon: plane',plane,'==')
        h=max(hs)
        for meth in ['raw_persistence','POD_source_fixed','POD_source_fixed_anchored',
                     'AE_source_fixed','AE_source_fixed_anchored',
                     'beta-VAE_source_fixed','beta-VAE_source_fixed_anchored',
                     'POD_target_online_adaptive_anchored','AE_target_online_adaptive_anchored',
                     'beta-VAE_target_online_adaptive_anchored']:
            r=next(x for x in summed if x['plane']==plane and x['horizon']==h and x['method']==meth)
            print(f'  {meth:42}  RMSE={r["RMSE_mean"]:.6f}  skill={r["skill_vs_persistence"]:+.3f}')
    for plane in PLANE_NAMES:
        print('--- Plane',plane,'---')
        for h in (1,50,100,150):
            if h not in hs:continue
            for meth in ('raw_persistence','POD_source_fixed','AE_source_fixed','beta-VAE_source_fixed',
                         'POD_target_online_adaptive','AE_target_online_adaptive','beta-VAE_target_online_adaptive'):
                r=next(r for r in summed if r['plane']==plane and r['horizon']==h and r['method']==meth)
                print(f'h={h:3d} {meth:<31} RMSE={r["RMSE_mean"]:.6f} skill={r["skill_vs_persistence"]:+.3f}')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',required=True,help='Folder with 0.85 native_npz source PIV')
    ap.add_argument('--target',required=True,help='0.53 two-plane common ROI NPZ')
    ap.add_argument('--pod',required=True,help='0.85 POD_original_training_protocol.npz')
    ap.add_argument('--runs',required=True,nargs='+',help='0.85 model directories (one per seed)')
    ap.add_argument('--seeds',required=True,nargs='+',type=int,help='original top-level random seed, e.g. 42 43 44')
    ap.add_argument('--out',default='transfer_085_to_053_dynamics')
    ap.add_argument('--window',default=150,type=int)
    ap.add_argument('--ridge',default=1e-6,type=float)
    ap.add_argument('--stride',default=10,type=int)
    ap.add_argument('--horizons',default=[1,5,10,25,50,100,150],nargs='+',type=int)
    ap.add_argument('--threads',default=3,type=int)
    main(ap.parse_args())
