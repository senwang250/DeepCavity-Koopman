"""Post-hoc physical-memory robustness audit, no model training/tuning.
Run in DDeepCavity-Koopman next to Steps 20/23. Requires numpy, matplotlib
and the legacy transfer helper (with its existing dependencies).
Uses the exact prior contour for replication; two predeclared nested contours
are sensitivity checks, not selected by forecasting skill. Short records use
legacy nominal geometry/orientation; do not treat as calibrated coordinates.
"""
from pathlib import Path
import argparse, csv, importlib.util, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
FS=700.; L=.1
BOUNDS=np.array([.17781488418579103,.7931361389160156,1.2042104339599609,2.5476972961425783])

def load(p):
    s=importlib.util.spec_from_file_location('nc24_'+p.stem,p); m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def write(p,rows):
    if not rows:return
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def contour(x,y,b,fac=1):
    b=np.array(b,dtype=float).reshape(2,2);c=b.mean(1,keepdims=True);q=(c+fac*(b-c)).ravel()
    i,j=[int(np.argmin(abs(x-a))) for a in q[:2]];k,l=[int(np.argmin(abs(y-a))) for a in q[2:]]
    if not(0<=i<j<len(x) and 0<=k<l<len(y)):raise ValueError('Degenerate contour')
    return i,j,k,l

def gamma(uv,x,y,idx):
    i,j,k,l=idx;trap=getattr(np,'trapezoid',None) or np.trapz
    return trap(uv[:,k,i:j+1,0],x[i:j+1],axis=1)+trap(uv[:,k:l+1,j,1],y[k:l+1],axis=1)-trap(uv[:,l,i:j+1,0],x[i:j+1],axis=1)-trap(uv[:,k:l+1,i,1],y[k:l+1],axis=1)

def acf(g,maxlag):
    z=np.asarray(g,float)-np.mean(g);n=len(z);maxlag=min(int(maxlag),n-2)
    if maxlag<1 or np.dot(z,z)<=1e-20: return np.full(max(1,maxlag+1),np.nan)
    a=np.array([np.dot(z[:n-h],z[h:])/(n-h) for h in range(maxlag+1)])
    return a/a[0]

def cross(a,th):
    q=np.flatnonzero(a<=th);return int(q[0]) if len(q) else None

def save(fig,out,name):
    fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=220);fig.savefig(out/(name+'.pdf'));plt.close(fig)

def dataset(root):
    r=root/'results'; old=load(root/'forecast_085_to_053_frozen_dynamics.py')
    for key,tag in [('0.1','nearwall_0p1'),('0.5','center_0p5')]:
        with np.load(r/f'Step04_{tag}_sharedgrid.npz',allow_pickle=False) as f:
            uv=f['uv_star'].astype(float);x=f['x_rel_mm'].astype(float)/100;y=f['y_rel_mm'].astype(float)/100
            assert uv.shape==(7000,40,18,2) and np.isclose(float(f['fs_hz']),FS)
        yield 81900,key,.819,4900,5950,uv,x,y,'Step04 relative ROI'
    for re,u,train,test,data in [(85000,.85,1959,2379,old.read_source(root/'native_npz')),(53000,.53,1469,1784,old.read_target(root/'analysis_053'/'053_two_planes_common_roi_40x18.npz'))]:
        for pi,key in enumerate(('0.1','0.5')):
            uv=data[pi].transpose(0,2,3,1)[:,::-1,:,:].astype(float)
            yield re,key,u,train,test,uv,np.linspace(0,1,18),np.linspace(0,3,39),'Step23 nominal 1x3 ROI'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);a=ap.parse_args();root=a.root.resolve();out=root/'NC_stage5_memory_audit';out.mkdir(exist_ok=True)
    rows=[];stats=[];geom=[];series={};curves={};primary={}
    for re,plane,u,tr,te,uv,x,y,grid in dataset(root):
        assert np.isfinite(uv).all() and np.all(np.diff(x)>0) and np.all(np.diff(y)>0)
        dt=u/(FS*L);n=len(uv);key=(re,plane);series[key]={};curves[key]={};fig,ax=plt.subplots(figsize=(4.5,8));mean=uv[:tr].mean(0);xx,yy=np.meshgrid(x,y);ax.pcolormesh(x,y,mean[...,0],shading='auto',cmap='RdBu_r');ax.quiver(xx[::2,::2],yy[::2,::2],mean[::2,::2,0],mean[::2,::2,1],scale=1.5)
        for name,fac,color in [('inner',.8,'#287d9b'),('primary',1.,'#d28d15'),('outer',1.2,'#705a8c')]:
            idx=contour(x,y,BOUNDS,fac);i,j,k,l=idx;g=gamma(uv,x,y,idx);series[key][name]=g
            geom.append(dict(Re=re,plane=plane,grid=grid,contour=name,x0=x[i],x1=x[j],y0=y[k],y1=y[l]))
            ax.plot([x[i],x[j],x[j],x[i],x[i]],[y[k],y[k],y[l],y[l],y[k]],color=color,label=name,lw=1.5)
            if name=='primary':primary[key]=(g,dt,tr,te)
            # Replication uses exact original maximum lag. Other segments use
            # conservative max lag n/3; equal-duration blocks span 10 convective units.
            width=int(np.floor(10/dt))+1
            segs=[('train',0,tr,min(1400,tr-2) if re==81900 else min(tr//2,1050)),('full',0,n,n//3),('validation',tr,te,(te-tr)//3),('test',te,n,(n-te)//3)]
            segs += [(f'equal_block_{b//width+1}',b,b+width,width//3) for b in range(0,n-width+1,width)]
            for seg,b,e,ml in segs:
                z=g[b:e];ac=acf(z,ml);h1=cross(ac,np.exp(-1));h0=cross(ac,0)
                rows.append(dict(Re=re,plane=plane,grid=grid,contour=name,segment=seg,start=b,end_exclusive=e,n_frames=len(z),duration_star=(len(z)-1)*dt,max_lag_star=(len(ac)-1)*dt,T1e_star=h1*dt if h1 is not None else np.nan,Tzero_star=h0*dt if h0 is not None else np.nan,T1e_s=h1/FS if h1 is not None else np.nan,Tzero_s=h0/FS if h0 is not None else np.nan,T1e_cross_observed=h1 is not None,Tzero_cross_observed=h0 is not None))
                if seg in ('train','validation','test','full'):
                    sd=float(np.std(g[:tr]));stats.append(dict(Re=re,plane=plane,contour=name,segment=seg,n_frames=len(z),gamma_mean=float(z.mean()),gamma_sd=float(z.std()),mean_shift_in_train_sd=float((z.mean()-g[:tr].mean())/sd) if sd>0 else np.nan,sd_ratio=float(z.std()/sd) if sd>0 else np.nan))
                if seg=='train':curves[key][name]=(np.arange(len(ac))*dt,ac)
        ax.set(title=f'Re={re}, z/W={plane}',xlabel='x/L',ylabel='y/L',aspect='equal');ax.legend(fontsize=8);save(fig,out,f'contours_{re}_{plane.replace(".","p")}')
        print('DONE',re,plane,'train gamma mean/sd',series[key]['primary'][:tr].mean(),series[key]['primary'][:tr].std(),flush=True)
    write(out/'acf_scales.csv',rows);write(out/'split_statistics.csv',stats);write(out/'contour_coordinates.csv',geom)
    fig,ax=plt.subplots(3,2,figsize=(11,9));fig2,ax2=plt.subplots(3,2,figsize=(11,8));
    for a,b,key in zip(ax.flat,ax2.flat,primary):
        g,dt,tr,te=primary[key];a.plot(np.arange(len(g))*dt,g,lw=.8,color='#333333');a.axvline(tr*dt,color='#3776a0');a.axvline(te*dt,color='#a86c36');a.set(title=f'Re={key[0]}, z/W={key[1]}',xlabel='t Uref/L',ylabel='Gamma/(Uref L)')
        for name,(lag,c) in curves[key].items():b.plot(lag,c,label=name)
        b.axhline(np.exp(-1),color='gray',lw=.8);b.axhline(0,color='gray',lw=.8);b.set(title=f'Re={key[0]}, z/W={key[1]}',xlabel='lag Uref/L',ylabel='Training ACF');b.legend(fontsize=8)
    save(fig,out,'NC24_circulation_records');save(fig2,out,'NC24_contour_acf')
    # Audit previous scalar forecasts without refitting. Report dynamic residual
    # skill against equilibrium and sign of observed changes in fixed 25-frame bins.
    diag=[]
    for plane in ('nearwall','center'):
        fpath=root/'results'/'NC_stage3_two_plane'/f'{plane}_test.npz'
        if not fpath.is_file():print('Optional Step22 missing:',fpath);continue
        with np.load(fpath,allow_pickle=False) as f:
            truth=f['truth'];initial=f['initial'][:,None];eq=f['gamma_equilibrium'];h=f['horizons']
            for method in ('scalar_delay','scalar_single','adaptive','pod_adaptive'):
                pred=f['gamma_'+method]
                for st in range(0,len(h),25):
                    sl=slice(st,min(st+25,len(h)));y=truth[:,sl];p=pred[:,sl];e=eq[:,sl];ini=initial
                    err=np.sqrt(np.mean((p-y)**2));base=np.sqrt(np.mean((e-y)**2));pers=np.sqrt(np.mean((ini-y)**2));d=(p-ini).mean(1);actual=(y-ini).mean(1)
                    c=np.corrcoef(d,actual)[0,1] if np.std(d)>1e-12 and np.std(actual)>1e-12 else np.nan
                    diag.append(dict(plane=plane,method=method,h_start=int(h[st]),h_end=int(h[min(st+25,len(h))-1]),rmse=err,skill_equilibrium=1-err/base if base>0 else np.nan,skill_persistence=1-err/pers if pers>0 else np.nan,change_corr_across_origins=c,change_sign_agreement=float(np.mean(np.sign(d)==np.sign(actual))),n_origins=len(y)))
    write(out/'step22_dynamic_bins.csv',diag)
    (out/'protocol.json').write_text(json.dumps(dict(bounds=BOUNDS.tolist(),contour_factors=[.8,1,1.2],common_block_duration_star=10,block_max_lag_fraction=1/3,notes='Post-hoc descriptive audit only. No model selection or independent confidence intervals. Missing ACF crossing is censored at reported max lag. Split ACF uses within-segment mean. Short-record nominal coordinates differ from Step04 relative coordinates.'),indent=2),encoding='utf-8')
    print('PASS Step24:',out)
if __name__=='__main__':main()
