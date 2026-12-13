#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Use user's refined batch16 three-seed 0.85 checkpoints on 0.53 PIV, no target fitting.
PROVISIONAL fractional-ROI registration only: strict comparison needs physical x/y registration.
Runs in Windows PowerShell once 053_two_planes_common_roi_40x18.npz is copied locally.
"""
import argparse,csv,json
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import numpy as np
import torch

def load(path,label):
 spec=spec_from_file_location(label,path);m=module_from_spec(spec);spec.loader.exec_module(m);return m

def quality(p,t):
 e=p-t;a=p-p.mean(axis=0,keepdims=True);b=t-t.mean(axis=0,keepdims=True)
 r1=np.mean(a[:,0]*a[:,1],axis=0);r2=np.mean(b[:,0]*b[:,1],axis=0)
 return {'RMSE':float(np.sqrt(np.mean(e*e,dtype=np.float64))),
  'K2D_ratio':float(np.mean(a*a)/np.mean(b*b)),
  'Ruv_map_NRMSE':float(np.sqrt(np.mean((r1-r2)**2))/(np.sqrt(np.mean(r2*r2))+1e-12))}

def inputfields(path):
 with np.load(path,allow_pickle=False) as f:arr=np.asarray(f['uv_mms'],dtype=np.float32)/530.
 assert arr.shape==(2,2099,2,40,18)
 # Relative FOV coordinate: downsample y in a shape preserving way, then reverse
 src=np.linspace(0,39,39)
 i=np.floor(src).astype(int);j=np.minimum(i+1,39);w=(src-i).astype(np.float32)
 arr=arr[:,:,:,i,:]*(1-w)[None,None,None,:,None]+arr[:,:,:,j,:]*w[None,None,None,:,None]
 return np.ascontiguousarray(arr[:,:,:,::-1,:],dtype=np.float32)

def main(a):
 torch.set_num_threads(3)
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 data=inputfields(a.input)[:,1784:]
 with np.load(a.pod,allow_pickle=False) as f:
  basis=f['components'][:50].astype(np.float32);mean=f['mean'];std=f['std']
 assert basis.shape==(50,1404)
 rows=[]
 for i,plane in enumerate(('0.1','0.5')):
  y=data[i]
  z=((y-mean)/std).reshape(len(y),-1)
  pred=(z@basis.T@basis).reshape(y.shape)*std+mean
  rows.append(dict(seed='fixed',method='POD_50_frozen',plane=plane,**quality(pred,y)))
  rows.append(dict(seed='fixed',method='source_train_mean',plane=plane,**quality(np.broadcast_to(mean[0],y.shape),y)))
 original=load(Path(__file__).parent/'05_beta_vae_train.py','vae_arch_refined_085')
 adapter=load(Path(__file__).parent/'analyze_085_original_arch.py','adapter_085')
 if len(a.seeds)!=len(a.runs):raise ValueError('--seeds and --runs counts mismatch')
 for runpath,seed in zip(a.runs,a.seeds):
  for method in ('AE','beta-VAE'):
   file=Path(runpath)/f'original_arch_{method.replace("-","_")}_50d_seed{seed+50+(10000 if method=="beta-VAE" else 0)}.pth'
   if not file.is_file():raise FileNotFoundError(file)
   ck=torch.load(file,map_location='cpu',weights_only=True)
   model=adapter.NativeAdapter(original.FlowVAE40x18,50,variational=method=='beta-VAE').cpu().eval()
   model.load_state_dict(ck['state_dict'],strict=True)
   mu=ck['mean'].cpu().numpy();sd=ck['std'].cpu().numpy()
   for i,plane in enumerate(('0.1','0.5')):
    y=data[i];z=(y-mu)/sd;outs=[]
    with torch.inference_mode():
     for j in range(0,len(z),128):
      lat,_=model.encode(torch.from_numpy(np.ascontiguousarray(z[j:j+128])))
      outs.append(model.decode(lat).numpy())
    pred=np.concatenate(outs)*sd+mu
    rows.append(dict(seed=seed,method=method+'_50_frozen',plane=plane,**quality(pred,y)))
 with (out/'frozen_transfer_per_seed.csv').open('w',encoding='utf-8-sig',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 sums=[]
 for plane in ('0.1','0.5'):
  for method in ('AE_50_frozen','beta-VAE_50_frozen','POD_50_frozen','source_train_mean'):
   items=[r for r in rows if r['plane']==plane and r['method']==method]
   vals=np.asarray([r['RMSE'] for r in items]);
   sums.append(dict(plane=plane,method=method,n=len(vals),RMSE_mean=float(np.mean(vals)),RMSE_sd=float(np.std(vals,ddof=1)) if len(vals)>1 else None,
    K2D_ratio_mean=float(np.mean([r['K2D_ratio'] for r in items])),Ruv_map_NRMSE_mean=float(np.mean([r['Ruv_map_NRMSE'] for r in items]))))
 with (out/'frozen_transfer_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(sums[0]));writer.writeheader();writer.writerows(sums)
 (out/'limitations.json').write_text(json.dumps({'target_training':False,'target_records':'last 315 frames only',
  'alignment':'relative normalized FOV, 40x18->39x18 vertical interpolation and flip, NOT verified common physical x/y coordinates',
  'reference_normalization':'target divided by 530 mm/s; frozen 0.85 mean/std used',
  'important':'This is a preliminary numerical external transfer, NOT definitive physical cross-Re validation.'},indent=2))
 for item in sums:print(item,flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('--input',required=True);ap.add_argument('--pod',required=True)
 ap.add_argument('--runs',nargs='+',required=True);ap.add_argument('--seeds',type=int,nargs='+',required=True)
 ap.add_argument('--out',default='transfer_085_to_053_refined')
 main(ap.parse_args())
