#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""0.530 m/s deep-cavity raw PIV analysis. Only z/W=0.1 and 0.5.
Read just two selected folders directly from ZIP. No other measurement planes are extracted.
Keep native grids for physical statistics; within-0.53 paired shared-model alignment uses intersection ROI.
"""
from pathlib import Path
import argparse,zipfile,re,csv,json,io,time
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from sklearn.utils.extmath import randomized_svd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FRAME_RE=re.compile(r'(\d+)\.dat$',re.I)

def writecsv(p,rows):
    with open(p,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def load_plane(archive,tag):
    matched=[]
    for name in archive.namelist():
        if f'/流向{tag}/' not in name or not name.endswith('.dat'): continue
        mat=FRAME_RE.search(name)
        if mat: matched.append((int(mat.group(1)),name))
    matched.sort()
    ids=[i for i,_ in matched]
    if ids != list(range(1,len(ids)+1)): raise ValueError(f'Frame gap for {tag}, {len(ids)} frames')
    records=[];status={};meta=None;max_coord_drift=0.;bad=0
    for no,name in matched:
        lines=archive.read(name).decode('utf-8-sig',errors='replace').splitlines()
        # The first two lines are Tecplot VARIABLES and ZONE.
        zone=re.search(r'ZONE\s+I\s*=\s*(\d+)\s*,\s*J\s*=\s*(\d+)',lines[1],re.I)
        if not zone: raise ValueError(f'Malformed zone: {name}')
        nx,ny=int(zone.group(1)),int(zone.group(2))
        a=np.fromstring('\n'.join(lines[2:]),dtype=np.float64,sep=' ')
        if a.size!=nx*ny*7: raise ValueError(f'Unexpected data count in {name}: {a.size} vs {nx*ny*7}')
        a=a.reshape(ny,nx,7)
        if meta is None:
            x,y=a[:,:,0].copy(),a[:,:,1].copy();meta=(nx,ny)
            assert np.allclose(x[0,:],x[-1,:],atol=1e-5) and np.allclose(y[:,0],y[:,-1],atol=1e-5)
        else:
            if meta!=(nx,ny):raise ValueError('Grid changed between frames')
            max_coord_drift=max(max_coord_drift,float(np.max(np.abs(a[:,:,0]-x))),float(np.max(np.abs(a[:,:,1]-y))))
        frame=a[:,:,4:6].astype(np.float32)
        records.append(frame)
        flags,counts=np.unique(a[:,:,6],return_counts=True)
        for flag,count in zip(flags,counts):status[str(flag)]=status.get(str(flag),0)+int(count)
        if not np.all(np.isfinite(frame)):bad+=1
        if no%700==0: print(f'  z/W={tag}: {no}/{len(ids)} read',flush=True)
    velocity=np.stack(records)
    # Tecplot rows from top to bottom; reverse so that y is ascending.
    if y[0,0]>y[-1,0]:velocity=velocity[:,::-1,:,:]; x=x[::-1,:];y=y[::-1,:]
    if x[0,0]>x[0,-1]:velocity=velocity[:,:,::-1,:];x=x[:,::-1];y=y[:,::-1]
    assert np.all(np.diff(y[:,0])>0) and np.all(np.diff(x[0])>0)
    return dict(frames=len(ids),ny=ny,nx=nx,u=velocity[:,:,:,0],v=velocity[:,:,:,1],x=x,y=y,flags=status,coord_drift=max_coord_drift,bad_frames=bad)

def physstats(u,v,uref=530.0,cut=None):
    if cut is not None: u=u[cut];v=v[cut]
    mu=u.mean(0);mv=v.mean(0)
    uu=u-mu;vv=v-mv
    rmsu=np.sqrt(np.mean(uu**2,axis=0));rmsv=np.sqrt(np.mean(vv**2,axis=0))
    ruv=np.mean(uu*vv,axis=0)
    k=0.5*(rmsu**2+rmsv**2)
    return dict(mean_u_star=float(np.mean(mu)/uref),mean_v_star=float(np.mean(mv)/uref),
       rms_u_star=float(np.sqrt(np.mean(uu**2))/uref),rms_v_star=float(np.sqrt(np.mean(vv**2))/uref),
       K2D_star=float(k.mean()/uref**2),Ruv_star=float(ruv.mean()/uref**2),
       mean_abs_Ruv_star=float(np.mean(np.abs(ruv))/uref**2),
       u_mean_map=mu,v_mean_map=mv,u_rms_map=rmsu,v_rms_map=rmsv,ruv_map=ruv,k_map=k)

def maps(out, data,tag):
    u,v,x,y=data['u'],data['v'],data['x'],data['y']
    st=physstats(u,v)
    fields=[('Mean U / Uref',st['u_mean_map']/530),('u RMS / Uref',st['u_rms_map']/530),
        ('v RMS / Uref',st['v_rms_map']/530),('K2D / Uref²',st['k_map']/530**2),('Ruv / Uref²',st['ruv_map']/530**2)]
    fig,ax=plt.subplots(len(fields),1,figsize=(8,12),layout='constrained')
    for a,(label,f) in zip(ax,fields):
        im=a.pcolormesh(x,y,f,shading='auto',cmap='coolwarm' if label.startswith('Ruv') else 'viridis')
        a.set_title(label);a.set_ylabel('PIV y (mm)');a.set_xlabel('PIV x (mm)');a.tick_params(direction='in')
        fig.colorbar(im,ax=a,extend='neither')
    fig.suptitle(f'0.530 m/s, z/W={tag} — native PIV grid',fontsize=13)
    fig.savefig(out/f'plane_{tag}_native_physics.png',dpi=180);plt.close(fig)

def pod_independent(out,dat,tag,dims=(5,10,20,50),fs=700.,uref=530.):
    # Explicit chronological split 70/15/15.
    n=len(dat['u']);ntrain=int(round(n*0.7));nval=int(round(n*0.15))
    if ntrain+nval>=n: raise ValueError('Not enough frames')
    raw=np.stack([dat['u'],dat['v']],axis=-1).astype(np.float32)/uref
    ncell=raw.shape[1]*raw.shape[2]
    tr=raw[:ntrain].reshape(ntrain,2*ncell)
    # Per-component train-only std. Independent POD on each native plane: no need to unify grids.
    avg=tr.mean(0);sd=np.std(raw[:ntrain],axis=(0,1,2),keepdims=True)
    sd=np.maximum(sd,1e-8).astype(np.float32)
    tr_norm=((raw[:ntrain]-raw[:ntrain].mean(0,keepdims=True))/sd).reshape(ntrain,-1)
    U,S,VT=randomized_svd(tr_norm,n_components=max(dims),n_iter=7,random_state=42)
    te=raw[ntrain+nval:];z=(te-raw[:ntrain].mean(0,keepdims=True))/sd
    x=z.reshape(len(z),-1);t=z
    rows=[]
    for d in dims:
        rec=(x@VT[:d].T@VT[:d]).reshape(z.shape)*sd+raw[:ntrain].mean(0,keepdims=True)
        diff=rec-te
        err=float(np.sqrt(np.mean(diff*diff)))
        pp=rec-rec.mean(0,keepdims=True);tt=te-te.mean(0,keepdims=True)
        keep=float(np.mean(pp*pp)/np.mean(tt*tt))
        rhat=(pp[:,:,:,0]*pp[:,:,:,1]).mean(0);rtru=(tt[:,:,:,0]*tt[:,:,:,1]).mean(0)
        rerr=float(np.sqrt(np.mean((rhat-rtru)**2))/(np.sqrt(np.mean(rtru*rtru))+1e-12))
        train_fraction=float(np.sum(S[:d]**2)/np.sum(np.var(tr_norm,axis=0)*len(tr_norm)))
        rows.append(dict(plane=tag,d=d,train_frames=ntrain,val_frames=nval,test_frames=n-ntrain-nval,
          POD_RMSE=err,POD_K2D_ratio=keep,POD_Ruv_map_NRMSE=rerr,train_captured_energy=train_fraction))
    return rows

def make_shared(out,a,b):
    # Both source planes refer to the same measured cavity, but original pixel grids differ.
    # Only construct within 0.53 shared training grid on their ACTUAL overlap (mm).
    xmin=max(a['x'].min(),b['x'].min());xmax=min(a['x'].max(),b['x'].max())
    ymin=max(a['y'].min(),b['y'].min());ymax=min(a['y'].max(),b['y'].max())
    xs=np.linspace(xmin,xmax,18);ys=np.linspace(ymin,ymax,40)
    targets=np.stack(np.meshgrid(ys,xs,indexing='ij'),axis=-1).reshape(-1,2)
    outdat=[]
    for data in (a,b):
        ny,nx=data['u'].shape[1:]
        xp=data['x'][0];yp=data['y'][:,0]
        xy=np.stack([data['u'],data['v']],axis=-1)
        # Reuse same linear interpolation weights all frames.
        j=np.clip(np.searchsorted(xp,xs,side='right')-1,0,nx-2)
        i=np.clip(np.searchsorted(yp,ys,side='right')-1,0,ny-2)
        wx=((xs-xp[j])/(xp[j+1]-xp[j])).astype(np.float32)
        wy=((ys-yp[i])/(yp[i+1]-yp[i])).astype(np.float32)
        aa=xy[:,i[:,None],j[None,:],:];bb=xy[:,i[:,None],(j+1)[None,:],:]
        cc=xy[:,(i+1)[:,None],j[None,:],:];dd=xy[:,(i+1)[:,None],(j+1)[None,:],:]
        wx=wx[None,None,:,None];wy=wy[None,:,None,None]
        interp=((1-wy)*((1-wx)*aa+wx*bb)+wy*((1-wx)*cc+wx*dd))
        outdat.append(interp.transpose(0,3,1,2).astype('float32'))
    outdat=np.stack(outdat)
    np.savez_compressed(out/'053_two_planes_common_roi_40x18.npz',uv_mms=outdat,x_mm=xs,y_mm=ys,
      Uref_mms=530.0,fs_hz=700.0,plane_tags=np.array(['0.1','0.5']),
      note='within-0.53 two-plane physical overlap only; not registered to 0.85')
    return outdat,(xmin,xmax,ymin,ymax)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--zip',default='0.53-流向面.zip');ap.add_argument('--out',default='analysis_053')
    args=ap.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.zip) as z:
        data={tag:load_plane(z,tag) for tag in ('0.1','0.5')}
    quality=[];stats=[];pods=[]
    for tag,d in data.items():
        np.savez_compressed(out/f'PIV_053_z{tag.replace(".","")}_native.npz',u_mms=d['u'],v_mms=d['v'],x_mm=d['x'],y_mm=d['y'],sampling_Hz=700,Uref_mms=530)
        quality.append(dict(plane=tag,n_frames=d['frames'],ny=d['ny'],nx=d['nx'],valid_all=np.isfinite(d['u']).all() and np.isfinite(d['v']).all(),
          bad_frames=d['bad_frames'],flag_counts=json.dumps(d['flags']),max_grid_drift_mm=d['coord_drift'],
          x_min=float(d['x'].min()),x_max=float(d['x'].max()),y_min=float(d['y'].min()),y_max=float(d['y'].max())))
        for split,s in [('all',slice(None)),('first_half',slice(None,d['frames']//2)),('second_half',slice(d['frames']//2,None))]:
            obj=physstats(d['u'],d['v'],cut=s)
            stats.append(dict(plane=tag,subset=split,n_frames=len(d['u'][s]),**{k:v for k,v in obj.items() if not isinstance(v,np.ndarray)}))
        pods.extend(pod_independent(out,d,tag))
        maps(out,d,tag)
    writecsv(out/'raw_data_quality.csv',quality);writecsv(out/'native_physical_stats.csv',stats)
    writecsv(out/'native_POD_same_dimensions.csv',pods)
    common, roi=make_shared(out,data['0.1'],data['0.5'])
    (out/'metadata.json').write_text(json.dumps(dict(velocity_ref_mms=530,fs_hz_assumed=700,n_frames=2099,
        split_native_pod=[1469,315,315],shared_roi_mm=roi,
        shared_shape=common.shape,excluded_planes=['0.3','0.7','0.9'],
        important='Measured x is PIV camera coordinate, NOT yet calibrated to the different 0.85 PIV camera x origin. Do not claim strict cross-condition geometric registration.'),indent=2))
    print('DATA READY',out,flush=True)
    for row in quality:print('QUALITY',row,flush=True)
    for row in stats:print('PHYSICS',row,flush=True)
    for row in pods:print('POD',row,flush=True)

if __name__=='__main__':main()
