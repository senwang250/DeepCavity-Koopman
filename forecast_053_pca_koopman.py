#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""0.53 train-only pooled PCA20 + original affine fixed/adaptive Koopman.
Uses same forecast-origin cohort across all horizons; source input is 0.53-trained,
NOT external 0.85->0.53 generalization. Oracles use observed future latents.
"""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from collections import defaultdict
import argparse,json,csv
import numpy as np
import torch
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HS=(1,5,10,25,50,100,150)
TRAIN,VAL,END=1469,1784,2099

def importfile(path,label):
 spec=spec_from_file_location(label,path);m=module_from_spec(spec);spec.loader.exec_module(m);return m

def savecsv(file,rows):
 with open(file,'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def predict_op(lat0,k,b,h):
 p=lat0.copy()
 for _ in range(h):p=p@k+b
 return p

def spatial_stats(p,t):
 err=p.astype('float64')-t
 a=t-t.mean(axis=(1,2),keepdims=True);b=p-p.mean(axis=(1,2),keepdims=True)
 return float(np.mean(err*err)),float(np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-15)),float(np.mean(b*b)/(np.mean(a*a)+1e-15))

def main(args):
 torch.set_num_threads(3)
 here=Path(__file__).parent
 arch=importfile(here/'05_beta_vae_train.py','flowvae_053_dynamic')
 koop=importfile(here/'08B_adaptive_koopman.py','koop_053_dynamic')
 out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
 with np.load(args.input,allow_pickle=False) as f:
  raw=np.array(f['uv_mms'],dtype='float32')/530.0
 assert raw.shape==(2,2099,2,40,18)
 raw=raw[:,:,:,::-1,:].copy() # same orientation as training script
 podfile=Path(args.modeldir)/'POD_053_shared_trainonly.npz'
 with np.load(podfile,allow_pickle=False) as f:
  basis=np.array(f['components'][:20],dtype=np.float64)
  mean=np.array(f['mean'],dtype=np.float32);std=np.array(f['std'],dtype=np.float32)
 z=np.ascontiguousarray((raw-mean[None])/std[None],dtype=np.float32)
 coef=z.reshape(2,END,-1).astype('float64')@basis.T
 origins=np.arange(VAL,END-max(args.horizons),args.stride,dtype=int)
 print('COMMON ORIGINS',len(origins),'max horizon',max(args.horizons),flush=True)
 allrows=[]
 for seed in args.seeds:
  rep={}
  for method in ('AE','beta-VAE'):
   f=Path(args.modeldir)/f'053_{method.replace("-","_")}_d50_seed{seed}.pth'
   if not f.is_file(): raise FileNotFoundError(f)
   ck=torch.load(f,map_location='cpu',weights_only=True)
   model=arch.FlowVAE40x18(50) if method=='beta-VAE' else importfile(here/'train_053_original_arch.py','ae_053_dynamic').AE40(arch.FlowVAE40x18,50)
   model.load_state_dict(ck['state_dict'],strict=True);model.cpu().eval()
   norm=np.ascontiguousarray((raw-ck['mean'].numpy()[None])/ck['std'].numpy()[None],dtype=np.float32)
   lat=[]
   with torch.inference_mode():
    for plane in norm:
     zz=[]
     for j in range(0,END,128):
      mu,_=model.encode(torch.from_numpy(np.ascontiguousarray(plane[j:j+128])))
      zz.append(mu.numpy())
     lat.append(np.concatenate(zz))
   lat=np.stack(lat).astype('float64')
   pca=PCA(n_components=20,svd_solver='full')
   pca.fit(lat[:,:TRAIN].reshape(-1,50))
   score=pca.transform(lat.reshape(-1,50)).reshape(2,END,20)
   rep[method]=dict(model=model,pca=pca,score=score,latent=lat,mean=ck['mean'].numpy(),std=ck['std'].numpy())
  for pi,plane in enumerate(('0.1','0.5')):
   truth=raw[pi]; train_mean=raw[pi,:TRAIN].mean(0)
   score={'POD':coef[pi],'AE':rep['AE']['score'][pi],'beta-VAE':rep['beta-VAE']['score'][pi]}
   fixed={name:koop.fit(a[:TRAIN],args.ridge) for name,a in score.items()}
   for h in args.horizons:
    preds=defaultdict(list)
    for t in origins:
     preds['raw_persistence'].append(truth[t]);preds['train_mean'].append(train_mean)
     for name,seq in score.items():
      fix=predict_op(seq[t],*fixed[name],h)
      adap=predict_op(seq[t],*koop.fit(seq[t-args.window+1:t+1],args.ridge),h)
      oracle=seq[t+h]
      for mode,latent20 in [('fixed',fix),('adaptive',adap),('oracle_PCA20',oracle)]:
       if name=='POD':
        y=(latent20@basis).reshape(2,40,18)*std[0]+mean[0]
        preds[f'POD_{mode if mode!="oracle_PCA20" else "oracle"}'].append(y)
       else:
        a=rep[name];zfull=a['pca'].inverse_transform(latent20.reshape(1,-1)).astype('float32')
        with torch.inference_mode():
         y=a['model'].decode(torch.from_numpy(zfull)).numpy()[0]*a['std'][0]+a['mean'][0]
        preds[f'{name}_{mode}'].append(y)
      if name!='POD':
       a=rep[name];lattrue=a['latent'][pi,t+h].astype('float32')
       with torch.inference_mode():
        full=a['model'].decode(torch.from_numpy(lattrue[None])).numpy()[0]*a['std'][0]+a['mean'][0]
       preds[f'{name}_oracle_full50'].append(full)
    for name,arr in preds.items():
     arr=np.asarray(arr)
     for i,t in enumerate(origins):
      mse,corr,sv=spatial_stats(arr[i],truth[t+h])
      allrows.append(dict(seed=seed,plane=plane,horizon=h,seconds=h/700.0,method=name,origin=int(t),mse_uv=mse,spatial_corr=corr,spatial_variance_ratio=sv))
   print('COMPLETE seed',seed,'plane',plane,flush=True)
 savecsv(out/'053_Koopman_origin_errors.csv',allrows)
 grouped=defaultdict(list)
 for r in allrows: grouped[(r['seed'],r['plane'],r['horizon'],r['method'])].append(r)
 per=[]
 for (seed,plane,h,name),items in grouped.items():
  per.append(dict(seed=seed,plane=plane,horizon=h,method=name,n_origins=len(items),RMSE=float(np.sqrt(np.mean([v['mse_uv'] for v in items]))),
     spatial_corr_mean=float(np.mean([v['spatial_corr'] for v in items])),spatial_variance_ratio_mean=float(np.mean([v['spatial_variance_ratio'] for v in items]))))
 savecsv(out/'053_Koopman_per_seed.csv',per)
 grouped=defaultdict(list)
 for r in per: grouped[(r['plane'],r['horizon'],r['method'])].append(r)
 summary=[]
 for (plane,h,name),items in grouped.items():
  rr=np.array([r['RMSE'] for r in items]);summary.append(dict(plane=plane,horizon=h,seconds=h/700.0,method=name,n_seeds=len(rr),n_origins=len(origins),RMSE_mean=float(rr.mean()),RMSE_sd=float(rr.std(ddof=1)) if len(rr)>1 else None,
      spatial_corr_mean=float(np.mean([r['spatial_corr_mean'] for r in items])),spatial_variance_ratio_mean=float(np.mean([r['spatial_variance_ratio_mean'] for r in items]))))
 savecsv(out/'053_Koopman_summary.csv',summary)
 fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained')
 show=('raw_persistence','train_mean','POD_adaptive','AE_adaptive','beta-VAE_adaptive')
 for i,plane in enumerate(('0.1','0.5')):
  for name in show:
   ss=sorted([r for r in summary if r['plane']==plane and r['method']==name],key=lambda r:r['horizon'])
   ax[i].plot([r['seconds'] for r in ss],[r['RMSE_mean'] for r in ss],'-o',ms=4,label=name)
  ax[i].set_xlabel('Forecast horizon (s)');ax[i].set_ylabel('RMSE / Uref');ax[i].set_title(f'0.530 m/s, z/W={plane}');ax[i].grid(alpha=.25)
 ax[1].legend(loc='best',fontsize=7);fig.savefig(out/'053_Koopman_RMSE.png',dpi=200);plt.close(fig)
 (out/'metadata.json').write_text(json.dumps(dict(training_velocity='0.530m/s',horizons=list(args.horizons),
  seeds=args.seeds,samples=len(origins),sample_step=args.stride,
  note='same-condition temporal generalization. NOT frozen 0.85->0.53.',oracles='future state reconstruction, not true forecast',fs_assumed=700),indent=2))
 for r in summary:
  if r['horizon'] in (1,50,100,150) and r['method'] in show:print(r,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input',default='analysis_053/053_two_planes_common_roi_40x18.npz');p.add_argument('--modeldir',default='analysis_053_models')
 p.add_argument('--out',default='analysis_053_forecast');p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]);p.add_argument('--horizons',nargs='+',type=int,default=list(HS));p.add_argument('--window',type=int,default=150);p.add_argument('--ridge',type=float,default=1e-6);p.add_argument('--stride',type=int,default=10);main(p.parse_args())
