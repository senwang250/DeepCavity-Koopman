#!/usr/bin/env python3
# Reproduction bridge for 0.850 m/s deep cavity, native 39 x 18 grid.
# Reuses the actual FlowVAE40x18 backbone from the user's 05_beta_vae_train.py.
# No interpolation: pad a terminal grid row for network I/O only, crop it after decode.
from __future__ import annotations
import argparse, csv, json, random, time
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.utils.extmath import randomized_svd

def load_backbone():
    original = Path(__file__).resolve().parent / '05_beta_vae_train.py'
    if not original.is_file():
        raise FileNotFoundError(f'请将05_beta_vae_train.py与本脚本放在同一目录: {original}')
    sp=spec_from_file_location('original_step05',original); mod=module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod.FlowVAE40x18

class NativeAdapter(nn.Module):
    """Same convolutional backbone and decoder as original Step05/10.
       Only a non-learned final-row replicate padding and output crop are added.
       The actual 39-by-18 field is unchanged in the loss/evaluation.
    """
    def __init__(self, original_cls, dim=50, variational=True):
        super().__init__()
        self.variational=variational
        base=original_cls(dim)
        self.encoder=base.encoder
        self.fc_mu=base.fc_mu
        if variational: self.fc_logvar=base.fc_logvar
        self.fc_decode=base.fc_decode
        self.decoder=base.decoder
    def encode(self,x):
        x=nn.functional.pad(x,(0,0,0,1),mode='replicate')
        h=self.encoder(x).flatten(1)
        mu=self.fc_mu(h)
        lv=self.fc_logvar(h) if self.variational else None
        return mu,lv
    def decode(self,z):
        x=self.fc_decode(z).reshape(-1,64,5,3)
        return self.decoder(x)[:,:,:39,:]
    def forward(self,x,stochastic=True):
        mu,lv=self.encode(x)
        z=mu+torch.exp(0.5*lv)*torch.randn_like(mu) if self.variational and stochastic else mu
        return self.decode(z),mu,lv

def load_original_native(folder):
    planes=[]
    for tag in ('01','05'):
        f=Path(folder)/f'PIV_UV_{tag}_native_grid.npz'
        with np.load(f, allow_pickle=False) as a:
            assert int(a['sampling_Hz'])==700, f'Frequency mismatch: {f}'
            u=a['u_mms'].astype(np.float32)
            v=a['v_mms'].astype(np.float32)
            assert u.shape == v.shape == (2799,39,18)
            if 'Uref_mms' in a.files: assert abs(float(a['Uref_mms'])-850)<1e-3
            planes.append(np.stack([u,v],axis=1)/850.0)
    dat=np.stack(planes) # [plane=2, frame=2799, channels=2, h39, w18]
    assert np.isfinite(dat).all()
    return dat

def rmse_phys(pred,true):
    return float(np.sqrt(np.mean((pred-true)**2,dtype=np.float64)))

def physical_stats(pred,true):
    # Test-set physical turbulence statistics: each signal de-meaned in time.
    p=pred-pred.mean(axis=0,keepdims=True)
    t=true-true.mean(axis=0,keepdims=True)
    k_hat=0.5*np.mean(p*p,axis=0).sum(axis=0).mean()
    k_true=0.5*np.mean(t*t,axis=0).sum(axis=0).mean()
    r_hat=np.mean(p[:,0]*p[:,1],axis=0)
    r_true=np.mean(t[:,0]*t[:,1],axis=0)
    return {'K2D_ratio':float(k_hat/k_true),'Ruv_map_NRMSE':float(np.sqrt(np.mean((r_hat-r_true)**2))/(np.sqrt(np.mean(r_true*r_true))+1e-12))}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',required=True,help='Folder containing PIV_UV_01_native_grid.npz and PIV_UV_05_native_grid.npz')
    ap.add_argument('--out',required=True)
    ap.add_argument('--models', nargs='+', default=['POD','AE','beta-VAE'], choices=['POD','AE','beta-VAE'])
    ap.add_argument('--dims',nargs='+',type=int,default=[50],help='5 10 20 50; start with 50')
    ap.add_argument('--epochs',type=int,default=35)
    ap.add_argument('--batch',type=int,default=64)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--patience',type=int,default=10)
    args=ap.parse_args()
    assert all(x in [5,10,20,50] for x in args.dims)
    torch.set_num_threads(args.threads)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    dat=load_original_native(args.input)
    train_end,val_end=1959,2379
    pooled=dat[:,:train_end].reshape(-1,2,39,18)
    mean=pooled.mean(axis=0,keepdims=True,dtype=np.float64).astype(np.float32)
    std=np.maximum(np.sqrt(np.mean((pooled-mean)**2,axis=(0,2,3),keepdims=True,dtype=np.float64)).astype(np.float32),1e-6)
    z=np.ascontiguousarray((dat-mean[None,:,:,:,:])/std[None,:,:,:,:],dtype=np.float32)
    print('Input',dat.shape,'train/val/test',train_end,val_end-train_end,2799-val_end,'std',std.reshape(-1).tolist(),flush=True)
    results=[]; logs=[]; start=time.time()
    if 'POD' in args.models:
        # The same train-only centering + channel scaling as nonlinear models.
        x=z[:,:train_end].reshape(-1,1404)
        _,_,v=randomized_svd(x,n_components=max(args.dims),n_iter=7,n_oversamples=20,random_state=args.seed)
        for d in args.dims:
            for i,plane in enumerate(['0.1','0.5']):
                orig=z[i,val_end:].reshape(-1,1404)
                rec=(orig@v[:d].T@v[:d]).reshape(-1,2,39,18)*std+mean
                tru=dat[i,val_end:]
                results.append({'method':'POD','dim':d,'plane':plane,'seed':args.seed,'best_epoch':'',
                                'RMSE':rmse_phys(rec,tru),**physical_stats(rec,tru)})
            print('POD',d,'complete',flush=True)
        np.savez_compressed(out/'POD_original_training_protocol.npz',components=v,mean=mean,std=std)
    base=load_backbone() if any(m in args.models for m in ['AE','beta-VAE']) else None
    train=torch.from_numpy(np.ascontiguousarray(z[:,:train_end].reshape(-1,2,39,18)))
    val=torch.from_numpy(np.ascontiguousarray(z[:,train_end:val_end].reshape(-1,2,39,18)))
    train_loader=DataLoader(TensorDataset(train),batch_size=args.batch,shuffle=True)
    val_loader=DataLoader(TensorDataset(val),batch_size=128)
    for method in args.models:
        if method=='POD': continue
        for d in args.dims:
            seed=args.seed+10000*int(method=='beta-VAE')+d
            torch.manual_seed(seed)
            model=NativeAdapter(base,d,variational=(method=='beta-VAE')).cpu()
            opt=torch.optim.Adam(model.parameters(),lr=1e-3)
            best=float('inf');best_state=None;best_epoch=0;stale=0
            for epoch in range(1,args.epochs+1):
                model.train(); totals=0.; klav=0.; seen=0
                beta=1e-4*min(1.,epoch/10.) if method=='beta-VAE' else 0.
                for (batch,) in train_loader:
                    opt.zero_grad(set_to_none=True)
                    dec,mu,lv=model(batch,stochastic=True)
                    recon=(dec-batch).square().mean()
                    kl=(-0.5*(1+lv-mu.square()-lv.exp()).sum(1)).mean() if lv is not None else recon.new_zeros(())
                    loss=recon+beta*kl
                    loss.backward();opt.step()
                    totals+=float(recon.detach())*len(batch);klav+=float(kl.detach())*len(batch);seen+=len(batch)
                model.eval();vl=0.;vn=0
                with torch.inference_mode():
                    for (batch,) in val_loader:
                        pred,_,_=model(batch,stochastic=False)
                        vl+=float((pred-batch).square().mean())*len(batch);vn+=len(batch)
                vmse=vl/vn
                logs.append({'method':method,'dim':d,'seed':seed,'epoch':epoch,'beta':beta,
                             'train_mse':totals/seen,'train_kl':klav/seen,'val_mse':vmse})
                if vmse<best-1e-7:
                    best=vmse;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};best_epoch=epoch;stale=0
                else:stale+=1
                if epoch==1 or epoch%5==0 or stale>=args.patience:
                    print(f'{method} d={d} ep={epoch:02d}, tr={totals/seen:.5f}, val={vmse:.5f}, best={best:.5f}, time={time.time()-start:.1f}s',flush=True)
                if stale>=args.patience:break
            model.load_state_dict(best_state);model.eval()
            for i,plane in enumerate(['0.1','0.5']):
                tru=dat[i,val_end:]
                xx=z[i,val_end:]
                pred=[]
                with torch.inference_mode():
                    for t in range(0,len(xx),128):
                        p,_,_=model(torch.from_numpy(np.ascontiguousarray(xx[t:t+128])),stochastic=False)
                        pred.append(p.numpy())
                rec=np.concatenate(pred)*std+mean
                results.append({'method':method,'dim':d,'plane':plane,'seed':seed,'best_epoch':best_epoch,
                                'RMSE':rmse_phys(rec,tru),**physical_stats(rec,tru)})
            torch.save({'state_dict':best_state,'original_architecture':'FlowVAE40x18 (conv 16,32,64; transposed-conv decoder)',
                        'native_adapter':'pad final row from 39 to 40 during encode; crop during decode',
                        'dim':d,'seed':seed,'method':method,'best_epoch':best_epoch,
                        'mean':torch.from_numpy(mean),'std':torch.from_numpy(std),
                        'train_frames':train_end,'val_end':val_end,'Uref_mm_s':850.0},out/f'original_arch_{method.replace("-","_")}_{d}d_seed{seed}.pth')
            print(method,d,'COMPLETE',flush=True)
    for name,rows in [('original_arch_085_results.csv',results),('original_arch_085_training_log.csv',logs)]:
        if rows:
            with (out/name).open('w',newline='',encoding='utf-8-sig') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'run_metadata.json').write_text(json.dumps({'input':'0.850 m/s 2 planes native grid 39x18',
            'split':'1959/420/420 chronological, each plane independently acquired',
            'architecture_source':'05_beta_vae_train.py','original_network_modified':'only non-parametric boundary padding and output cropping',
            'training_batch':args.batch,'training_epochs_cap':args.epochs,'seed':args.seed,
            'notes':'This is a NEW 0.85 trained model, NOT the published 0.819 weights, NOT a cross-condition transfer test.'},ensure_ascii=False,indent=2))
    print('RESULTS',out.resolve(),flush=True)
    for r in results: print(r,flush=True)

if __name__=='__main__':main()
