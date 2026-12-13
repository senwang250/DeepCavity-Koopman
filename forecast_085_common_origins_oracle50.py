#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""0.85 m/s deep-cavity: 50D native-grid AE/beta-VAE -> train-only PCA20 -> Koopman.

Uses frozen models already fitted with 0.85 m/s data. This is temporal forecasting,
NOT external Reynolds-number generalization. The local Koopman operator uses only
past observations up to the forecast origin. Two z-planes are separate recordings.

Common-origin & full-50D-oracle audit edition: the same forecast origins are used at every
horizon and full 50D posterior-mean reconstruction is reported separately from the 20D PCA oracle.
Oracles use observed FUTURE states and are NOT genuine forecasts.

Example (PowerShell):
py -3 .\forecast_085_common_origins_oracle50.py `
  --input .\native_npz `
  --pod .\recalculation\POD_original_training_protocol.npz `
  --runs .\recalculation_50_refined .\recalculation_50_seed43 .\recalculation_50_seed44 `
  --out .\forecast_085_pca20_koopman
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
import numpy as np
import torch
from sklearn.decomposition import PCA

TRAIN_END, VAL_END, END, FS = 1959, 2379, 2799, 700.0
HORIZONS_DEFAULT = (1, 5, 10, 25, 50, 100, 150, 200)


def module_from_file(alias, p):
    sp = spec_from_file_location(alias, p)
    if sp is None or sp.loader is None:
        raise FileNotFoundError(str(p))
    mod = module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def csv_write(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def field_stats(pred, true):
    e = pred.astype(np.float64) - true
    mse = float(np.mean(e*e))
    a = true.astype(np.float64) - true.mean(axis=(1, 2), keepdims=True)
    b = pred.astype(np.float64) - pred.mean(axis=(1, 2), keepdims=True)
    den = np.linalg.norm(a)*np.linalg.norm(b)
    corr = float(np.sum(a*b)/(den+1e-15))
    var_ratio = float(np.mean(b*b)/(np.mean(a*a)+1e-15))
    return mse, corr, var_ratio


def get_ckpt(run_folder, method, expected_seed):
    name = f'original_arch_{method.replace("-","_")}_50d_seed{expected_seed}.pth'
    p = run_folder / name
    if not p.is_file():
        raise FileNotFoundError(f'缺少模型权重：{p}')
    ck = torch.load(p, map_location='cpu', weights_only=True)
    if ck['dim'] != 50 or ck['method'] != method:
        raise ValueError(f'权重类型不匹配：{p}')
    return ck


def encode_all(model, normalized):
    # normalized: [2, 2799, 2, 39, 18]
    out = []
    model.eval()
    with torch.inference_mode():
        for plane in normalized:
            latent=[]
            for start in range(0,len(plane),128):
                batch=torch.from_numpy(np.ascontiguousarray(plane[start:start+128]))
                mu,_=model.encode(batch)
                latent.append(mu.cpu().numpy())
            out.append(np.concatenate(latent,axis=0))
    return np.stack(out).astype(np.float64)


def decode_pca20(model, pca, lat20, mean, std):
    if len(lat20)==0:
        return np.empty((0,2,39,18), dtype=np.float32)
    full = pca.inverse_transform(np.asarray(lat20,dtype=np.float64)).astype(np.float32)
    out=[]
    with torch.inference_mode():
        for j in range(0,len(full),128):
            raw=model.decode(torch.from_numpy(np.ascontiguousarray(full[j:j+128]))).numpy()
            out.append(raw*std+mean)
    return np.concatenate(out).astype(np.float32)


def decode_full50(model, full_latent, mean, std):
    """Diagnostic-only future-state oracle: no forecast causality claim."""
    full=np.asarray(full_latent,dtype=np.float32)
    parts=[]
    with torch.inference_mode():
        for j in range(0,len(full),128):
            raw=model.decode(torch.from_numpy(np.ascontiguousarray(full[j:j+128]))).numpy()
            parts.append(raw*std+mean)
    return np.concatenate(parts).astype(np.float32)


def rollout(x, k, b, horizons):
    # Exact affine autonomous recurrence used by original Step08B.
    state=np.array(x, dtype=np.float64, copy=True)
    ret={}
    hmax=max(horizons)
    for h in range(1,hmax+1):
        state=state@k+b
        if h in horizons:
            ret[h]=state.copy()
    return ret


def run(args):
    root=Path(__file__).resolve().parent
    original = module_from_file('oldarch_step05_forecast',root/'05_beta_vae_train.py')
    adapter_mod = module_from_file('native_adapter_forecast',root/'analyze_085_original_arch.py')
    koop=module_from_file('old_koop_step08b_forecast',root/'08B_adaptive_koopman.py')
    data=adapter_mod.load_original_native(args.input)
    assert data.shape == (2,2799,2,39,18)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    with np.load(args.pod,allow_pickle=False) as f:
        pod_basis=np.asarray(f['components'][:20],dtype=np.float64)
        pod_mean=np.asarray(f['mean'],dtype=np.float32)
        pod_std=np.asarray(f['std'],dtype=np.float32)
    if pod_basis.shape!=(20,1404) or pod_mean.shape!=(1,2,39,18) or pod_std.shape!=(1,2,1,1):
        raise ValueError('POD文件形状不符合预期，必须使用recalculation中的50维POD结果。')
    std_data=np.ascontiguousarray((data-pod_mean[None])/pod_std[None],dtype=np.float32)
    pod_coeff=std_data.reshape(2,END,-1).astype(np.float64)@pod_basis.T
    runs=[Path(s) for s in args.runs]
    if not runs: raise ValueError('请提供至少一个--runs模型输出目录')
    hs=sorted(set(int(h) for h in args.horizons))
    if any(h<1 or h>=END-VAL_END for h in hs):
        raise ValueError('预测步长必须介于1和419帧之间；推荐最长200帧。')
    rng=np.arange(VAL_END,END-min(hs),args.stride,dtype=int)
    # Fixed evaluation cohort: every forecast horizon uses exactly the same
    # test origins; the maximum horizon stays within the test split.
    common_origins=np.arange(VAL_END,END-max(hs),args.stride,dtype=int)
    if len(common_origins)<1:
        raise ValueError('测试区间不足以支持当前最大预测步长与stride。')
    print(f'COMMON ORIGINS: {len(common_origins)} origins for every horizon: ' 
          f'first={int(common_origins[0])}, last={int(common_origins[-1])}, ' 
          f'max_h={max(hs)}',flush=True)
    rows=[]
    for runid,run_folder in enumerate(runs):
        run_label=run_folder.name
        seed_id=args.seeds[runid] if args.seeds else (42+runid)
        print(f'读取 {run_label}，命令随机种子={seed_id}',flush=True)
        representations={}
        for method in ('AE','beta-VAE'):
            model_seed=seed_id+50+(10000 if method=='beta-VAE' else 0)
            ck=get_ckpt(run_folder,method,model_seed)
            mean=ck['mean'].cpu().numpy().astype('float32')
            std=ck['std'].cpu().numpy().astype('float32')
            if not(np.allclose(mean,pod_mean,atol=1e-7) and np.allclose(std,pod_std,atol=1e-7)):
                raise ValueError(f'{run_label}预处理参数与POD不一致，禁止混用。')
            model=adapter_mod.NativeAdapter(original.FlowVAE40x18,50,variational=(method=='beta-VAE')).cpu().eval()
            model.load_state_dict(ck['state_dict'],strict=True)
            latent=encode_all(model,std_data)
            pca=PCA(n_components=20,svd_solver='full')
            # Train-only joint PCA, no future/validation/test information.
            pca.fit(latent[:,:TRAIN_END].reshape(-1,50))
            scores=pca.transform(latent.reshape(-1,50)).reshape(2,END,20)
            representations[method]=(model,pca,scores,mean,std,latent)
        for iplane,plane in enumerate(('0.1','0.5')):
            actual=data[iplane]
            mean_train=actual[:TRAIN_END].mean(axis=0)
            # Shared POD basis; fixed/adaptive operators fitted separately on each plane.
            pod_scores=pod_coeff[iplane]
            all_methods={'POD':pod_scores,'AE':representations['AE'][2][iplane],
                         'beta-VAE':representations['beta-VAE'][2][iplane]}
            fixed={key:koop.fit(value[:TRAIN_END],args.ridge) for key,value in all_methods.items()}
            for h in hs:
                origins=common_origins
                preds={'raw_persistence':[], 'train_mean':[], 'POD_oracle':[],
                       'POD_fixed':[], 'POD_adaptive':[],
                       'AE_oracle_PCA20':[], 'AE_oracle_full50':[], 'AE_fixed':[], 'AE_adaptive':[],
                       'beta-VAE_oracle_PCA20':[], 'beta-VAE_oracle_full50':[], 'beta-VAE_fixed':[], 'beta-VAE_adaptive':[]}
                targets=[]
                for t in origins:
                    targets.append(actual[t+h])
                    preds['raw_persistence'].append(actual[t])
                    preds['train_mean'].append(mean_train)
                    for key,scores in all_methods.items():
                        ko_fixed=fixed[key]
                        ko_adaptive=koop.fit(scores[t-args.window+1:t+1],args.ridge)
                        projected_oracle=scores[t+h]
                        pf=rollout(scores[t],*ko_fixed,[h])[h]
                        pa=rollout(scores[t],*ko_adaptive,[h])[h]
                        if key=='POD':
                            for suffix,co in [('oracle',projected_oracle),('fixed',pf),('adaptive',pa)]:
                                normed=(co@pod_basis).reshape(2,39,18)
                                preds[f'POD_{suffix}'].append((normed*pod_std[0]+pod_mean[0]).astype('float32'))
                        else:
                            for suffix,co in [('oracle_PCA20',projected_oracle),('fixed',pf),('adaptive',pa)]:
                                preds[f'{key}_{suffix}'].append(co)
                # Efficient batched decode for learned representations.
                for key in ('AE','beta-VAE'):
                    model,pca,scores,mean,std,lat50=representations[key]
                    for suffix in ('oracle_PCA20','fixed','adaptive'):
                        name=f'{key}_{suffix}'
                        preds[name]=decode_pca20(model,pca,np.stack(preds[name]),mean,std)
                    preds[f'{key}_oracle_full50']=decode_full50(model,lat50[iplane,origins+h],mean,std)
                targets=np.stack(targets)
                for method,fields in preds.items():
                    p=np.stack(fields)
                    for ii,t in enumerate(origins):
                        mse,corr,var=field_stats(p[ii],targets[ii])
                        rows.append(dict(run=run_label,seed=seed_id,plane=plane,method=method,
                                         origin=int(t),horizon=int(h),seconds=h/FS,
                                         mse_uv=mse,spatial_corr=corr,spatial_variance_ratio=var))
                print(f'  z/W={plane} h={h} frames ({h/FS:.4f}s): {len(origins)} origins',flush=True)
    csv_write(out/'forecast_each_origin.csv',rows)
    per_run=[]
    for run_folder in runs:
        runname=run_folder.name
        for plane in ('0.1','0.5'):
            for h in hs:
                for method in sorted({r['method'] for r in rows}):
                    subset=[r for r in rows if r['run']==runname and r['plane']==plane and r['horizon']==h and r['method']==method]
                    per_run.append(dict(run=runname,plane=plane,horizon=h,seconds=h/FS,
                                        method=method,n_origins=len(subset),
                                        RMSE=float(np.sqrt(np.mean([r['mse_uv'] for r in subset]))),
                                        spatial_corr_mean=float(np.mean([r['spatial_corr'] for r in subset])),
                                        spatial_variance_ratio_mean=float(np.mean([r['spatial_variance_ratio'] for r in subset]))))
    csv_write(out/'forecast_RMSE_per_run.csv',per_run)
    summary=[]
    for plane in ('0.1','0.5'):
        for h in hs:
            for method in sorted({r['method'] for r in per_run}):
                subset=[r for r in per_run if r['plane']==plane and r['horizon']==h and r['method']==method]
                rr=np.asarray([r['RMSE'] for r in subset])
                summary.append(dict(plane=plane,horizon=h,seconds=h/FS,method=method,
                                    n_runs=len(rr),n_origins_per_run=subset[0]['n_origins'],
                                    RMSE_mean=float(rr.mean()),
                                    RMSE_sd=float(rr.std(ddof=1)) if len(rr)>1 else float('nan'),
                                    spatial_corr_mean=float(np.mean([r['spatial_corr_mean'] for r in subset])),
                                    spatial_variance_ratio_mean=float(np.mean([r['spatial_variance_ratio_mean'] for r in subset]))))
    csv_write(out/'forecast_summary.csv',summary)
    # Plot test error without using plotted results to re-tune model parameters.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods=('raw_persistence','train_mean','POD_adaptive','AE_adaptive','beta-VAE_adaptive')
    fig,axes=plt.subplots(1,2,figsize=(12,4.2),layout='constrained')
    for ia,plane in enumerate(('0.1','0.5')):
        ax=axes[ia]
        for method in methods:
            sub=sorted([r for r in summary if r['plane']==plane and r['method']==method],key=lambda x:x['horizon'])
            xx=np.array([r['seconds'] for r in sub]);yy=np.array([r['RMSE_mean'] for r in sub])
            ax.plot(xx,yy,marker='o',markersize=3,label=method)
        ax.set_title(f'z/W = {plane}');ax.set_xlabel('Forecast horizon (s)')
        ax.set_ylabel('RMSE / Uref');ax.tick_params(direction='in')
        ax.grid(alpha=.2)
    axes[1].legend(loc='best',fontsize=8)
    fig.savefig(out/'forecast_RMSE_two_planes.png',dpi=220)
    plt.close(fig)
    (out/'run_metadata.json').write_text(json.dumps({
      'dataset':'0.850 m/s, two separate 2799-frame PIV records at 700 Hz, native 39x18',
      'chronological_split':[TRAIN_END,VAL_END,END],
      'PCA':'20 components fit on pooled train-only 50D encoder means',
      'koopman':'original Step08B affine causal fixed and adaptive regression',
      'window':args.window,'ridge':args.ridge,'horizons':hs,'stride':args.stride,
      'origin_policy':'common test origins for all forecast horizons',
      'diagnostic_oracles':'future true latent states are only used to separate 50D reconstruction, PCA20 truncation, and Koopman forecast errors',
      'n_common_origins':len(common_origins),
      'interpretation':'0.85-trained new models; not zero-shot transfer of original published 0.819 checkpoint',
      'warning':'Overlapping forecast origins are correlated; seed SD is not an independent experimental confidence interval.'
    },ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'ALL COMPLETE: {out.resolve()}')
    print('输出文件: forecast_summary.csv, forecast_RMSE_per_run.csv, forecast_each_origin.csv, forecast_RMSE_two_planes.png')


def main():
    p=argparse.ArgumentParser(description='Frozen 0.85 AE/VAE -> PCA20 -> causal Koopman, plus POD baseline')
    p.add_argument('--input',type=Path,default=Path('native_npz'))
    p.add_argument('--pod',type=Path,default=Path('recalculation/POD_original_training_protocol.npz'))
    p.add_argument('--runs',nargs='+',required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44])
    p.add_argument('--out',type=Path,default=Path('forecast_085_pca20_koopman'))
    p.add_argument('--window',type=int,default=150)
    p.add_argument('--ridge',type=float,default=1e-6)
    p.add_argument('--stride',type=int,default=10)
    p.add_argument('--horizons',nargs='+',type=int,default=list(HORIZONS_DEFAULT))
    p.add_argument('--threads',type=int,default=4)
    args=p.parse_args()
    if len(args.seeds)!=len(args.runs): raise ValueError('--seeds的数量必须和--runs文件夹数量相同')
    if args.window>VAL_END: raise ValueError('window过大')
    torch.set_num_threads(max(1,args.threads))
    run(args)


if __name__=='__main__':
    main()
