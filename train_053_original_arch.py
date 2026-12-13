#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""0.530 m/s pooled two-plane dimension-matched POD, AE, beta-VAE.
Uses unchanged FlowVAE40x18 convolutional backbone from user's 05_beta_vae_train.py.
Input already interpolated on overlap of 0.53 planes ONLY. Never mixes 0.85 training.
"""
from __future__ import annotations
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import argparse,random,csv,json,time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.utils.extmath import randomized_svd

def read_module(p):
    spec=spec_from_file_location('original_flowvae_053',p);m=module_from_spec(spec);spec.loader.exec_module(m);return m

def write_csv(path,rows):
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def metrics(rec,true):
    e=rec-true
    a=rec-rec.mean(0,keepdims=True);b=true-true.mean(0,keepdims=True)
    energy=float(np.mean(np.sum(a*a,axis=1))/np.mean(np.sum(b*b,axis=1)))
    r1=np.mean(a[:,0]*a[:,1],axis=0);r2=np.mean(b[:,0]*b[:,1],axis=0)
    return {'RMSE':float(np.sqrt(np.mean(e*e,dtype=np.float64))),
            'K2D_ratio':energy,'Ruv_map_NRMSE':float(np.sqrt(np.mean((r1-r2)**2))/(np.sqrt(np.mean(r2*r2))+1e-12))}

class AE40(nn.Module):
    def __init__(self,base,dim):
        super().__init__();base=base(dim)
        self.encoder=base.encoder;self.fc_mu=base.fc_mu;self.fc_decode=base.fc_decode;self.decoder=base.decoder
    def encode(self,x):return self.fc_mu(self.encoder(x).flatten(1)),None
    def decode(self,z):return self.decoder(self.fc_decode(z).reshape(-1,64,5,3))
    def forward(self,x):
        mu,_=self.encode(x);return self.decode(mu),mu,None

def run(args):
    start=time.time();torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    out=Path(args.out);out.mkdir(exist_ok=True,parents=True)
    x=np.load(args.input,allow_pickle=False)['uv_mms'].astype(np.float32)/530.0
    # shape [2,2099,2,40,18]. Flip vertical index to match 0.85 source convention for future transfer.
    assert x.shape==(2,2099,2,40,18),x.shape
    x=x[:,:,:,::-1,:].copy()
    nt,nv=1469,315;ntest=315
    train=x[:,:nt].reshape(-1,2,40,18)
    mu=train.mean(axis=0,keepdims=True,dtype=np.float64).astype('float32')
    sd=np.sqrt(np.mean((train-mu)**2,axis=(0,2,3),keepdims=True,dtype=np.float64)).astype('float32')
    sd=np.maximum(sd,1e-6)
    z=np.ascontiguousarray((x-mu[None])/sd[None],dtype=np.float32)
    train_tensor=torch.from_numpy(z[:,:nt].reshape(-1,2,40,18).copy())
    val_tensor=torch.from_numpy(z[:,nt:nt+nv].reshape(-1,2,40,18).copy())
    dl_val=DataLoader(TensorDataset(val_tensor),batch_size=128,shuffle=False)
    print('Input',x.shape,'train/val/test',nt,nv,ntest,'channel std',sd.flatten(),flush=True)
    all_res=[];logs=[]
    if args.resume and (out/'053_matched_models_results.csv').is_file():
        with (out/'053_matched_models_results.csv').open(encoding='utf-8-sig',newline='') as f:
            all_res=list(csv.DictReader(f))
        if (out/'053_training_log.csv').is_file():
            with (out/'053_training_log.csv').open(encoding='utf-8-sig',newline='') as f:
                logs=list(csv.DictReader(f))
        print('RESUME: pre-existing models',len(all_res),'metric rows',flush=True)
    if not args.no_pod and not any(r['method']=='POD' for r in all_res):
        # Shared POD fit on the SAME standardized two-plane training set used by AE/VAE.
        xx=train_tensor.numpy().reshape(2*nt,-1)
        _,s,vh=randomized_svd(xx,n_components=max(args.dims),n_iter=7,n_oversamples=16,random_state=42)
        for d in args.dims:
            for plane_i,tag in enumerate(['0.1','0.5']):
                raw=x[plane_i,nt+nv:]
                zm=z[plane_i,nt+nv:].reshape(ntest,-1)
                y=(zm@vh[:d].T@vh[:d]).reshape(ntest,2,40,18)*sd+mu
                all_res.append(dict(method='POD',dim=d,seed='NA',plane=tag,best_epoch='',**metrics(y,raw)))
        np.savez_compressed(out/'POD_053_shared_trainonly.npz',components=vh,mean=mu,std=sd,
            train_end=nt,val_end=nt+nv,FS=700.0,Uref_mms=530.0)
    mod=read_module(Path(__file__).resolve().parent/'05_beta_vae_train.py')
    for method in args.models:
        for d in args.dims:
            seeds=[args.seed,args.seed+1,args.seed+2] if d==50 and args.three_seed50 else [args.seed]
            for s in seeds:
                seed=s+d+(10000 if method=='beta-VAE' else 0)
                if any(r['method']==method and int(r['dim'])==d and int(r['seed'])==seed for r in all_res):
                    print('SKIPPING already complete',method,d,s,flush=True)
                    continue
                torch.manual_seed(seed)
                model=mod.FlowVAE40x18(d) if method=='beta-VAE' else AE40(mod.FlowVAE40x18,d)
                model.cpu();opt=torch.optim.Adam(model.parameters(),lr=1e-3)
                dl_train=DataLoader(TensorDataset(train_tensor),batch_size=args.batch,shuffle=True)
                best=1e40;patience=0;best_state=None;best_epoch=None
                for ep in range(1,args.epochs+1):
                    beta=1e-4*min(1.,ep/10.) if method=='beta-VAE' else 0.
                    model.train();tot=0.;count=0
                    for (batch,) in dl_train:
                        opt.zero_grad(set_to_none=True)
                        if method=='beta-VAE':
                            y,lat,logvar=model(batch)
                            kl=-.5*(1+logvar-lat.square()-logvar.exp()).sum(1).mean()
                        else:
                            y,lat,_=model(batch);kl=0.
                        loss=(y-batch).square().mean()+beta*kl
                        loss.backward();opt.step()
                        tot+=float(loss.detach())*len(batch);count+=len(batch)
                    model.eval();err=0.;n=0
                    with torch.inference_mode():
                        for (batch,) in dl_val:
                            zz,_=model.encode(batch);yy=model.decode(zz)
                            err+=float((yy-batch).square().mean())*len(batch);n+=len(batch)
                    vmse=err/n
                    logs.append(dict(method=method,dim=d,seed=seed,epoch=ep,train_loss=tot/count,val_mse=vmse))
                    if vmse<best-1e-7:
                        best=vmse;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};best_epoch=ep;patience=0
                    else:patience+=1
                    if ep==1 or ep%10==0 or patience>=args.patience:
                        print(f'{method} d={d} s={s} ep={ep} val={vmse:.5f} best={best:.5f} elapsed={time.time()-start:.1f}s',flush=True)
                    if patience>=args.patience: break
                model.load_state_dict(best_state);model.eval()
                for plane_i,tag in enumerate(['0.1','0.5']):
                    raw=x[plane_i,nt+nv:]
                    norm=z[plane_i,nt+nv:]
                    parts=[]
                    with torch.inference_mode():
                        for i in range(0,len(norm),128):
                            xx=torch.from_numpy(np.ascontiguousarray(norm[i:i+128]))
                            lat,_=model.encode(xx)
                            parts.append(model.decode(lat).numpy())
                    rec=np.concatenate(parts)*sd+mu
                    all_res.append(dict(method=method,dim=d,seed=seed,plane=tag,best_epoch=best_epoch,**metrics(rec,raw)))
                modelname=f'053_{method.replace("-","_")}_d{d}_seed{s}.pth'
                torch.save(dict(method=method,dim=d,seed=seed,architecture='original FlowVAE40x18, native 40x18',
                  state_dict=best_state,mean=torch.from_numpy(mu),std=torch.from_numpy(sd),
                  best_epoch=best_epoch,train_frames=nt,val_end=nt+nv,Uref_mms=530.0),out/modelname)
                print(f'COMPLETE {method} d={d}, seed={s}',flush=True)
                write_csv(out/'053_matched_models_results.csv',all_res)
                write_csv(out/'053_training_log.csv',logs)
    (out/'run_metadata.json').write_text(json.dumps(dict(planes=['0.1','0.5'],velocity_ref=530,
      frames_each=2099,grid='40x18 within-0.53 overlap',vertical_array_order='descending y, matches native 0.85 convention',
      split=[1469,315,315],shared_train=True,seed=args.seed,batch=args.batch,epochs=args.epochs,
      important='All learned models trained on 0.53; not frozen 0.85 cross-condition transfer.'),indent=2))
    print('ALL COMPLETE',out,flush=True)
    for r in all_res:print(r,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',default='analysis_053/053_two_planes_common_roi_40x18.npz');p.add_argument('--out',default='analysis_053_models');p.add_argument('--models',nargs='+',choices=['AE','beta-VAE'],default=['AE','beta-VAE'])
    p.add_argument('--dims',nargs='+',type=int,default=[5,10,20,50]);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--batch',type=int,default=16);p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--patience',type=int,default=15);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--three-seed50',action='store_true');p.add_argument('--no-pod',action='store_true');p.add_argument('--resume',action='store_true')
    run(p.parse_args())
