"""Step 05: CPU-friendly beta-VAE baseline, based on first-paper FlowVAE architecture.
Run from anywhere: python 05_beta_vae_train.py --epochs 1
After checking: python 05_beta_vae_train.py --epochs 50
Important: shared-grid alignment is provisional, NOT physically verified.
"""
from pathlib import Path
import argparse, csv, random, time, os
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

BASE=Path(__file__).resolve().parent
DATA=BASE/'results'; MODELS=BASE/'models'; MODELS.mkdir(exist_ok=True)
CENTER=DATA/'Step04_center_0p5_sharedgrid.npz'
WALL=DATA/'Step04_nearwall_0p1_sharedgrid.npz'

class FlowVAE40x18(nn.Module):
    def __init__(self, latent_dim=50):
        super().__init__()
        self.encoder=nn.Sequential(
            nn.Conv2d(2,16,3,2,1),nn.ReLU(),
            nn.Conv2d(16,32,3,2,1),nn.ReLU(),
            nn.Conv2d(32,64,3,2,1),nn.ReLU())
        self.fc_mu=nn.Linear(64*5*3,latent_dim)
        self.fc_logvar=nn.Linear(64*5*3,latent_dim)
        self.fc_decode=nn.Linear(latent_dim,64*5*3)
        self.decoder=nn.Sequential(
            nn.ConvTranspose2d(64,32,3,2,1,output_padding=(1,0)),nn.ReLU(),
            nn.ConvTranspose2d(32,16,3,2,1,output_padding=(1,0)),nn.ReLU(),
            nn.ConvTranspose2d(16,2,3,2,1,output_padding=(1,1)))
    def encode(self,x):
        h=self.encoder(x).flatten(start_dim=1)
        return self.fc_mu(h),self.fc_logvar(h)
    def decode(self,z):
        return self.decoder(self.fc_decode(z).reshape(-1,64,5,3))
    def forward(self,x):
        mu,logvar=self.encode(x)
        z=mu+torch.exp(0.5*logvar)*torch.randn_like(mu) if self.training else mu
        return self.decode(z),mu,logvar

def load(path):
    if not path.exists():raise FileNotFoundError(f'Missing {path}; run 04_prepare_ai_data.py first')
    with np.load(path,allow_pickle=False) as f: arr=f['uv_star'].astype(np.float32)
    if arr.shape!=(7000,40,18,2) or not np.isfinite(arr).all():
        raise ValueError(f'Unexpected array shape/values: {path}: {arr.shape}')
    return arr

def eval_mse(model,loader,device):
    model.eval(); total=0.; n=0
    with torch.no_grad():
        for (x,) in loader:
            x=x.to(device); mu,_=model.encode(x)
            pred=model.decode(mu)
            total+=float((pred-x).square().mean(dim=(1,2,3)).sum()); n+=len(x)
    return total/n

def main():
    pa=argparse.ArgumentParser()
    pa.add_argument('--epochs',type=int,default=1)
    pa.add_argument('--batch-size',type=int,default=16)
    pa.add_argument('--threads',type=int,default=2)
    args=pa.parse_args()
    if args.epochs<1:raise ValueError('epochs must be >=1')
    torch.set_num_threads(max(1,args.threads)); torch.manual_seed(42); np.random.seed(42); random.seed(42)
    print('Loading centre and near-wall data (CPU baseline; no CUDA required)...',flush=True)
    center=load(CENTER)
    # DO NOT fit centering/scaling on validation or near-wall target data.
    ntr,nval=4900,1050
    mean=center[:ntr].mean(axis=0,keepdims=True,dtype=np.float64).astype(np.float32)
    # shared per-component scaling fitted on centre training portion ONLY
    sd=np.sqrt(np.mean((center[:ntr]-mean)**2,axis=(0,1,2),keepdims=True,dtype=np.float64)).astype(np.float32)
    sd=np.maximum(sd,1e-6)
    print('Train-only channel std:',sd.ravel().tolist(),flush=True)
    def transform(a):
        return np.ascontiguousarray(((a-mean)/sd).transpose(0,3,1,2),dtype=np.float32)
    train=transform(center[:ntr]); val=transform(center[ntr:ntr+nval]); test=transform(center[ntr+nval:])
    del center
    model=FlowVAE40x18().cpu()
    with torch.no_grad():
        y,mu,logvar=model(torch.zeros(2,2,40,18))
        print('Shape check:',tuple(y.shape),tuple(mu.shape),flush=True)
        assert y.shape==(2,2,40,18) and mu.shape==(2,50)
    train_loader=DataLoader(TensorDataset(torch.from_numpy(train)),batch_size=args.batch_size,shuffle=True,num_workers=0)
    val_loader=DataLoader(TensorDataset(torch.from_numpy(val)),batch_size=64,num_workers=0)
    test_loader=DataLoader(TensorDataset(torch.from_numpy(test)),batch_size=64,num_workers=0)
    opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    log=DATA/'Step05_training_history.csv'; history=[]; best=float('inf'); best_epoch=0
    start=time.time()
    for ep in range(1,args.epochs+1):
        model.train(); beta=1e-4*min(ep/10,1); sums=np.zeros(3); seen=0
        for (batch,) in train_loader:
            opt.zero_grad(set_to_none=True)
            pred,mu,lv=model(batch)
            recon=(pred-batch).square().mean()
            kl=(-0.5*(1+lv-mu.square()-lv.exp()).sum(dim=1)).mean()
            loss=recon+beta*kl
            loss.backward(); opt.step()
            b=len(batch); sums+=np.array([loss.item(),recon.item(),kl.item()])*b; seen+=b
        vmse=eval_mse(model,val_loader,'cpu')
        history.append([ep,beta,*list(sums/seen),vmse])
        print(f'Epoch {ep}/{args.epochs} | train MSE={sums[1]/seen:.6f} KL={sums[2]/seen:.4f} | val MSE={vmse:.6f} | elapsed={time.time()-start:.1f}s',flush=True)
        if vmse<best:
            best=vmse; best_epoch=ep
            torch.save({'model_state':model.state_dict(),'latent_dim':50,'mean':torch.from_numpy(mean.copy()),'std':torch.from_numpy(sd.copy()),
                        'best_epoch':ep,'train_frames':(0,4900),'val_frames':(4900,5950),
                        'architecture':'FlowVAE40x18','provisional_alignment':True},
                       MODELS/'Step05_center_betaVAE_best.pth')
    with log.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['epoch','beta','train_total','train_mse','train_kl','val_mse']);w.writerows(history)
    checkpoint=torch.load(MODELS/'Step05_center_betaVAE_best.pth',map_location='cpu',weights_only=True)
    model.load_state_dict(checkpoint['model_state'])
    print('Best epoch:',best_epoch,'center test MSE:',round(eval_mse(model,test_loader,'cpu'),6),flush=True)
    wall=load(WALL)
    # zero-shot near-wall analysis only: no parameter updates or data-driven normalisation from target
    target=transform(wall[5950:]);del wall
    target_loader=DataLoader(TensorDataset(torch.from_numpy(target)),batch_size=64,num_workers=0)
    print('Near-wall zero-shot last-1050-frames MSE:',round(eval_mse(model,target_loader,'cpu'),6),flush=True)
    print('PASS: 05 beta-VAE training complete. Outputs:',log,MODELS/'Step05_center_betaVAE_best.pth',flush=True)
    print('NOTE: provisional ROI registration; results are exploratory, not final paper claims.',flush=True)

if __name__=='__main__': main()
