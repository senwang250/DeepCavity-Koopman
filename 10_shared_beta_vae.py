"""Step 10: shared-domain beta-VAE; compare against frozen center-only Step05.
Does not overwrite Step05 outputs. Preliminary ROI registration ONLY.
Run: python 10_shared_beta_vae.py --epochs 1
     python 10_shared_beta_vae.py --epochs 50
"""
from pathlib import Path
import argparse, csv, time, random
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from importlib.util import spec_from_file_location, module_from_spec

BASE=Path(__file__).resolve().parent
RESULTS=BASE/'results'; MODELS=BASE/'models'; FIGS=BASE/'figures'
for p in (RESULTS,MODELS,FIGS):p.mkdir(exist_ok=True)
sp=spec_from_file_location('step05',BASE/'05_beta_vae_train.py')
mod=module_from_spec(sp);sp.loader.exec_module(mod)
FlowVAE40x18=mod.FlowVAE40x18

def read(name):
    path=RESULTS/name
    with np.load(path,allow_pickle=False) as f: a=f['uv_star'].astype('float32')
    if a.shape!=(7000,40,18,2) or not np.isfinite(a).all(): raise ValueError(f'Invalid {path}: {a.shape}')
    return a

def to_tensor(a, mean, sd):
    return torch.from_numpy(np.ascontiguousarray(((a-mean)/sd).transpose(0,3,1,2)))

def mse(model, t):
    model.eval(); ss=0.; n=0
    with torch.inference_mode():
        for (x,) in DataLoader(TensorDataset(t),batch_size=64,shuffle=False):
            y=model.decode(model.encode(x)[0]); ss+=(y-x).square().mean((1,2,3)).sum().item();n+=len(x)
    return ss/n

def physical_rmse(model, t, sd):
    model.eval(); ss=0.;n=0
    scale=torch.from_numpy(sd.reshape(1,2,1,1).copy())
    with torch.inference_mode():
        for (x,) in DataLoader(TensorDataset(t),batch_size=64,shuffle=False):
            y=model.decode(model.encode(x)[0]);ss+=(((y-x)*scale)**2).sum().item();n+=x.numel()
    return (ss/n)**0.5

def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=1);p.add_argument('--batch-size',type=int,default=16);p.add_argument('--threads',type=int,default=2)
    args=p.parse_args()
    if args.epochs<1:raise ValueError('epochs >= 1 required')
    torch.set_num_threads(args.threads);torch.manual_seed(42);random.seed(42);np.random.seed(42)
    center=read('Step04_center_0p5_sharedgrid.npz')
    wall=read('Step04_nearwall_0p1_sharedgrid.npz')
    # Shared scaling, fitted only on training frames from both planes.
    pooled=np.concatenate((center[:4900],wall[:4900]),axis=0)
    mean=pooled.mean(axis=0,keepdims=True,dtype=np.float64).astype('float32')
    sd=np.sqrt(np.mean((pooled-mean)**2,axis=(0,1,2),keepdims=True,dtype=np.float64)).astype('float32')
    sd=np.maximum(sd,1e-6)
    del pooled
    train=torch.cat([to_tensor(center[:4900],mean,sd),to_tensor(wall[:4900],mean,sd)])
    vc=to_tensor(center[4900:5950],mean,sd);vw=to_tensor(wall[4900:5950],mean,sd)
    tc=to_tensor(center[5950:],mean,sd);tw=to_tensor(wall[5950:],mean,sd)
    model=FlowVAE40x18(50).cpu()
    with torch.no_grad():
        out,mu,_=model(torch.zeros(2,2,40,18));assert out.shape==(2,2,40,18) and mu.shape==(2,50)
    print('Shape check passed; balanced training examples:',len(train),'center',4900,'nearwall',4900,flush=True)
    dl=DataLoader(TensorDataset(train),batch_size=args.batch_size,shuffle=True,num_workers=0)
    opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    best=float('inf');best_ep=None;rows=[];start=time.time()
    path=MODELS/'Step10_shared_betaVAE_best.pth'
    for ep in range(1,args.epochs+1):
        model.train();beta=1e-4*min(1.,ep/10.);losses=np.zeros(2);n=0
        for (x,) in dl:
            opt.zero_grad(set_to_none=True);y,mu,lv=model(x)
            rec=(y-x).square().mean();kl=(-0.5*(1+lv-mu.square()-lv.exp()).sum(1)).mean()
            (rec+beta*kl).backward();opt.step();losses+=np.array([rec.item(),kl.item()])*len(x);n+=len(x)
        a,b=mse(model,vc),mse(model,vw);score=(a+b)/2
        rows.append([ep,beta,losses[0]/n,losses[1]/n,a,b,score])
        print(f'Epoch {ep}/{args.epochs}: train={losses[0]/n:.5f} val(center)={a:.5f} val(wall)={b:.5f} balanced={score:.5f} elapsed={time.time()-start:.1f}s',flush=True)
        if score<best:
            best=score;best_ep=ep
            torch.save(dict(model_state=model.state_dict(),mean=torch.from_numpy(mean.copy()),std=torch.from_numpy(sd.copy()),best_epoch=ep,latent_dim=50,architecture='FlowVAE40x18',training_domains=['centre','nearwall'],provisional_alignment=True),path)
    with (RESULTS/'Step10_shared_training_history.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['epoch','beta','train_mse','train_kl','val_center_mse','val_nearwall_mse','val_balanced_mse']);writer.writerows(rows)
    ck=torch.load(path,map_location='cpu',weights_only=True);model.load_state_dict(ck['model_state'])
    # Compare on same physical normalization U_lid, using each model's own train-only normalization.
    oldpath=MODELS/'Step05_center_betaVAE_best.pth'
    if not oldpath.exists():raise FileNotFoundError(f'Missing center-only checkpoint: {oldpath}')
    oldck=torch.load(oldpath,map_location='cpu',weights_only=True);old=FlowVAE40x18(50);old.load_state_dict(oldck['model_state']);old.eval()
    oldmean=oldck['mean'].numpy();oldsd=oldck['std'].numpy()
    summary=[]
    for plane,raw in [('center',center),('nearwall',wall)]:
        segment=raw[5950:]
        sharedt=to_tensor(segment,mean,sd);oldt=to_tensor(segment,oldmean,oldsd)
        summary.append([plane,physical_rmse(old,oldt,oldsd),physical_rmse(model,sharedt,sd),mse(old,oldt),mse(model,sharedt)])
    with (RESULTS/'Step10_shared_comparison.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['plane','center_only_physical_RMSE_over_Ulid','shared_physical_RMSE_over_Ulid','center_only_own_norm_MSE','shared_own_norm_MSE']);writer.writerows(summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=[r[0] for r in summary];x=np.arange(len(names));w=.34
    fig,ax=plt.subplots(figsize=(7,4.5))
    ax.bar(x-w/2,[r[1] for r in summary],w,label='Center-only beta-VAE (Step05)')
    ax.bar(x+w/2,[r[2] for r in summary],w,label='Shared beta-VAE (Step10)')
    ax.set_xticks(x,names);ax.set_ylabel('Held-out velocity RMSE / U_lid')
    ax.set_title('Fair physical-scale reconstruction comparison (test only)');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(FIGS/'Fig16_shared_VAE_comparison.png',dpi=200);plt.close(fig)
    print(f'PASS: Step10 complete. best epoch={best_ep}; checkpoint={path}',flush=True)
    for row in summary:print('TEST',row[0],f'center-only={row[1]:.6f}',f'shared={row[2]:.6f}',flush=True)
    print('CAUTION: source/target spatial registration is provisional; joint training is NOT zero-shot transfer.',flush=True)

if __name__=='__main__':main()
