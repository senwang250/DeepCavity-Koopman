"""Section 3.4, figures 11--15, original data, no training, PNG/PDF only.
Put beside original Step 01--19 scripts in DDeepCavity-Koopman.
For figure 13, model checkpoint and Step04/11 are required; recomputation follows audited Step17C.
"""
from pathlib import Path
import csv, argparse, importlib.util
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
ROOT=Path(__file__).resolve().parent;RES=ROOT/'results';OUT=ROOT/'manuscript_figures_section_3_4';FS=700.
C={'raw_persistence':'#6C6C6C','pod_adaptive':'#34917D','shared_adaptive':'#C16B3F','pod_fixed':'#315276','full_vae_oracle':'#806CAA','pca20_oracle':'#34917D','adaptive_forecast':'#C16B3F'}
LABEL={'raw_persistence':'Raw persistence','pod_adaptive':'POD-adaptive DMD','shared_adaptive':'Shared VAE-adaptive Koopman','full_vae_oracle':'50D VAE oracle','pca20_oracle':'20D PCA–VAE oracle','adaptive_forecast':'Adaptive Koopman forecast'}

def read(fn,required):
 p=RES/fn
 if not p.exists():raise FileNotFoundError(f'Missing original result {p}; run the original Step script first')
 with p.open(encoding='utf-8-sig',newline='') as f:r=list(csv.DictReader(f))
 if not r:raise ValueError(f'Empty CSV: {p}')
 miss=set(required)-set(r[0]);
 if miss:raise KeyError(f'{fn}: missing {miss}; columns are {list(r[0])}')
 return r

def style():
 plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],
 'mathtext.fontset':'custom','mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic','mathtext.bf':'Times New Roman:bold','mathtext.default':'it',
 'font.size':19,'axes.labelsize':23,'axes.titlesize':20,'legend.fontsize':16,'xtick.labelsize':18,'ytick.labelsize':18,
 'axes.grid':False,'axes.unicode_minus':False,'pdf.fonttype':42,'ps.fonttype':42})
def axis(a):
 a.grid(False,which='both');a.minorticks_off();a.tick_params(direction='out',width=1.3,length=6,pad=7)
 a.xaxis.set_major_locator(MaxNLocator(nbins=5));a.yaxis.set_major_locator(MaxNLocator(nbins=5))
 for s in a.spines.values():s.set_linewidth(1.3)
def panel(a,index):a.text(-.105,1.055,'('+chr(97+index)+')',transform=a.transAxes,fontsize=25,fontweight='bold')
def save(fig,i):
 OUT.mkdir(exist_ok=True)
 for suffix in ('.png','.pdf'):
  path=OUT/f'Fig{i:02d}{suffix}';fig.savefig(path,dpi=400,bbox_inches='tight',facecolor='white');print('Saved:',path)
 plt.close(fig)
def curve(ax,rows,methods,x='horizon_seconds',y='rmse_uv_Ulid',err=False):
 for m in methods:
  rr=sorted((z for z in rows if z['method']==m),key=lambda z:float(z[x]))
  if not rr:raise ValueError('Missing '+m)
  xx=[float(z[x]) for z in rr];yy=[float(z[y]) for z in rr]
  ax.plot(xx,yy,'-o',lw=2.5,ms=7.5,label=LABEL.get(m,m),color=C.get(m,'#284768'))
  if err: print(m,', '.join(f'{int(float(z.get("horizon_frames",z.get("horizon",0))))}f={float(z[y]):.5f}' for z in rr))

def fig11():
 r=read('Step14_long_horizon_summary.csv',['method','horizon_frames','horizon_seconds','n_origins','rmse_uv_Ulid','rmse_u_Ulid','rmse_v_Ulid'])
 rr=[z for z in r if int(z['horizon_frames']) in (100,200,300,400,500)]
 assert all(int(z['n_origins'])==22 for z in rr),'Step14: expected 22 origins'
 fig,ax=plt.subplots(1,2,figsize=(16.5,6.6));fig.subplots_adjust(left=.09,right=.98,bottom=.19,top=.91,wspace=.28)
 ms=['raw_persistence','pod_adaptive','shared_adaptive']
 curve(ax[0],rr,ms,y='rmse_uv_Ulid',err=True);curve(ax[1],rr,ms,y='rmse_v_Ulid')
 for j,a in enumerate(ax):
  axis(a);panel(a,j);a.set_xlabel(r'Forecast horizon $\tau$ (s)');a.legend(frameon=False,fontsize=14,loc='upper left')
 ax[0].set_ylabel(r'Velocity-field $\mathrm{RMSE}/U_{\mathrm{lid}}$');ax[1].set_ylabel(r'$v$-component $\mathrm{RMSE}/U_{\mathrm{lid}}$')
 t={m:{int(z['horizon_frames']):float(z['rmse_uv_Ulid']) for z in rr if z['method']==m} for m in ms}
 print('Fig11 500f shared reduction over persistence = %.2f%%'%(100*(t['raw_persistence'][500]-t['shared_adaptive'][500])/t['raw_persistence'][500]))
 save(fig,11)
def fig12():
 r=read('Step15_long_horizon_bootstrap.csv',['method','horizon_frames','difference_rmse','bootstrap_low','bootstrap_high','better_origins','n_origins'])
 methods=['pod_adaptive','shared_adaptive'];fig,axs=plt.subplots(1,2,figsize=(16.5,6.7));fig.subplots_adjust(left=.085,right=.98,bottom=.2,top=.92,wspace=.28)
 for m in methods:
  rr=sorted([z for z in r if z['method']==m],key=lambda z:int(z['horizon_frames']))
  if not rr:raise ValueError('Missing '+m)
  x=np.array([int(z['horizon_frames'])/FS for z in rr]);y=np.array([float(z['difference_rmse']) for z in rr]);
  lo=np.array([float(z['bootstrap_low']) for z in rr]);hi=np.array([float(z['bootstrap_high']) for z in rr])
  axs[0].errorbar(x,y,yerr=[np.maximum(y-lo,0),np.maximum(hi-y,0)],fmt='-o',lw=2.1,ms=7.5,capsize=4,color=C[m],label=LABEL[m])
  axs[1].plot(x,[int(z['better_origins']) for z in rr],'-o',lw=2.4,ms=7.5,color=C[m],label=LABEL[m])
  print('Fig12',m, ' | '.join(f'{z["horizon_frames"]}f: gain={float(z["difference_rmse"]):+.5f} CI=[{float(z["bootstrap_low"]):+.5f},{float(z["bootstrap_high"]):+.5f}] win={z["better_origins"]}/{z["n_origins"]}' for z in rr))
 axs[0].axhline(0,color='0.5',ls='--',lw=1.2)
 for j,a in enumerate(axs):axis(a);panel(a,j);a.set_xlabel(r'Forecast horizon $\tau$ (s)');a.legend(frameon=False,fontsize=14)
 axs[0].set_ylabel(r'Persistence minus model $\mathrm{RMSE}/U_{\mathrm{lid}}$');axs[1].set_ylabel('Origins with lower model error (of 22)');axs[1].set_ylim(-.6,22.8)
 save(fig,12)
 print('Fig12 NOTE: origins overlap in one acquisition; moving-block intervals are descriptive, not independent experiments.')

def loadmodule(filename,name):
 spec=importlib.util.spec_from_file_location(name,ROOT/filename);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def fig13():
 import torch
 torch.set_num_threads(2)
 with np.load(RES/'Step04_nearwall_0p1_sharedgrid.npz',allow_pickle=False) as f: truth=np.asarray(f['uv_star'],np.float32)
 with np.load(RES/'Step11_shared_pca_trainonly.npz',allow_pickle=False) as f:
  latent=np.asarray(f['nearwall_pca'][:,:20],np.float64);PC=np.asarray(f['components'][:20],np.float32);m=np.asarray(f['mean'],np.float32)
 t=6225;hs=[200,300,500]
 koop=loadmodule('08B_adaptive_koopman.py','koop34');arch=loadmodule('05_beta_vae_train.py','arch34')
 ck=torch.load(ROOT/'models'/'Step10_shared_betaVAE_best.pth',map_location='cpu',weights_only=True)
 net=arch.FlowVAE40x18(50).cpu().eval();net.load_state_dict(ck['model_state'],strict=True)
 K,b=koop.fit(latent[t-149:t+1],1e-6);s=latent[t].copy();states={}
 for h in range(1,max(hs)+1):
  s=s@K+b
  if h in hs:states[h]=(s.astype(np.float32)@PC+m)
 z=np.stack([states[h] for h in hs]).astype(np.float32)
 with torch.inference_mode():preds=net.decode(torch.from_numpy(z)).numpy().transpose(0,2,3,1)*ck['std'].numpy()+ck['mean'].numpy()
 if preds.shape!=(3,40,18,2):raise ValueError(f'Unexpected decoded field shape: {preds.shape}')
 actual=np.stack([truth[t+h] for h in hs]); val=max(np.max(np.abs(actual[...,0])),np.max(np.abs(preds[...,0])))
 ev=max(np.max(np.abs(preds[...,0]-actual[...,0])),1e-6)
 fig,axs=plt.subplots(3,3,figsize=(13,17.6));fig.subplots_adjust(left=.09,right=.94,top=.95,bottom=.065,wspace=.40,hspace=.28)
 for j,h in enumerate(hs):
  for i,arr in enumerate((actual,preds,preds-actual)):
   vmax=ev if i==2 else val
   a=axs[i,j];im=a.imshow(arr[j,...,0],origin='lower',extent=(0,1,0,3),interpolation='bilinear',cmap='RdBu_r',vmin=-vmax,vmax=vmax,aspect='equal')
   a.set_xticks([0,.5,1]);a.set_yticks([0,1,2,3]);a.set_xlabel(r'$x/L$');a.set_ylabel(r'$y/L$');axis(a);panel(a,3*i+j)
   fig.colorbar(im,ax=a,fraction=.042,pad=.04)
  axs[0,j].set_title(f'{h} frames ({h/FS:.3f} s)',pad=16)
  rmse=float(np.sqrt(np.mean((preds[j]-actual[j])**2)))
  print(f'Fig13 t={t} h={h} RMSE/U_lid={rmse:.6f}; example origin only')
 save(fig,13)
 print('Fig13 NOTE: plotted u velocity; displayed edge extent 0..1,0..3 is nominal; observed ROI is smaller.')

def fig14():
 r=read('Step17C_structure_summary.csv',['group','method','horizon','n','correlation','spatial_variance_ratio'])
 rr=[z for z in r if z['group']=='all_22'];ms=['raw_persistence','adaptive_forecast'];fig,axs=plt.subplots(1,2,figsize=(16.5,6.6));fig.subplots_adjust(left=.09,right=.98,bottom=.19,top=.91,wspace=.29)
 for j,key in enumerate(('correlation','spatial_variance_ratio')):
  for m in ms:
   s=sorted([z for z in rr if z['method']==m],key=lambda z:int(z['horizon']))
   if len(s)!=3 or any(int(z['n'])!=22 for z in s):raise ValueError(f'Fig14 missing corrected Step17C {m} data')
   axs[j].plot([int(z['horizon'])/FS for z in s],[float(z[key]) for z in s],'-o',lw=2.5,ms=8,label=LABEL[m],color=C[m])
   print('Fig14',m,key,[(z['horizon'],round(float(z[key]),5)) for z in s])
  axs[j].set_xlabel(r'Forecast horizon $\tau$ (s)');axis(axs[j]);panel(axs[j],j);axs[j].legend(frameon=False,fontsize=14)
 axs[0].set_ylabel('Spatial correlation');axs[1].set_ylabel('Predicted / observed spatial variance')
 save(fig,14)
 print('Fig14 uses corrected Step17C whole 22-origin cohort, NOT old Step15 structure metrics.')

def fig15():
 r=read('Step16_representation_dynamics_summary.csv',['horizon','method','n_origins','rmse'])
 ms=['raw_persistence','full_vae_oracle','pca20_oracle','adaptive_forecast']
 fig,ax=plt.subplots(figsize=(11.8,6.9));fig.subplots_adjust(left=.15,right=.97,bottom=.19,top=.92)
 for m in ms:
  rows=sorted([z for z in r if z['method']==m],key=lambda z:int(z['horizon']))
  if len(rows)!=3:raise ValueError('Fig15 expected three horizons for '+m)
  if any(int(z['n_origins'])!=22 for z in rows):raise ValueError('Fig15 origin cohort mismatch')
  ax.plot([int(z['horizon'])/FS for z in rows],[float(z['rmse']) for z in rows],'-o',lw=2.5,ms=9,color=C[m],label=LABEL[m])
  print('Fig15',m,[(int(z['horizon']),round(float(z['rmse']),6)) for z in rows])
 axis(ax);ax.set_xlabel(r'Forecast horizon $\tau$ (s)');ax.set_ylabel(r'Velocity-field $\mathrm{RMSE}/U_{\mathrm{lid}}$');ax.legend(frameon=False,fontsize=15)
 save(fig,15)
 print('Fig15 ORACLE: both oracle curves encode OBSERVED FUTURE data; never call them forecasts.')

FUNCS={11:fig11,12:fig12,13:fig13,14:fig14,15:fig15}
def main():
 p=argparse.ArgumentParser();p.add_argument('--only',default='11,12,13,14,15');args=p.parse_args();style()
 for no in [int(q.strip()) for q in args.only.split(',')]:
  if no not in FUNCS:raise ValueError(f'Unknown Fig {no}')
  try:
   FUNCS[no]();print(f'FIG {no} PASS')
  except Exception as e:
   print(f'FIG {no} FAIL {type(e).__name__}: {e}')
   raise
 print('COMPLETE: figure PNG/PDF only; metrics printed in terminal; no original files modified.')
if __name__=='__main__':main()
