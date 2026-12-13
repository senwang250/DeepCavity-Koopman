"""Step 04: inspect PIV grids and prepare provisional shared-grid AI inputs.
Requires numpy, matplotlib. Run beside the two supplied NPZ files.
IMPORTANT: relative-box registration is preliminary, not physical calibration.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
FIG = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
U_REF_MM_S = 819.0
L_MM, H_MM = 100.0, 300.0
FS = 700.0
# Target grid excludes outermost edge; avoid accidental extrapolation.
NX, NY = 18, 40
MARGIN_MM = 1.0
FILES = {'center_0p5':'PIV_plane_0p5_first10s.npz',
         'nearwall_0p1':'PIV_plane_0p1_first10s.npz'}


def read_grid(path):
    with np.load(path, allow_pickle=False) as dat:
        uv = dat['uv'].astype(np.float32)
        x = dat['x_mm'].astype(np.float64)
        y = dat['y_mm'].astype(np.float64)
        valid = dat['valid_frame'].astype(bool)
        fs = float(dat['fs_hz'])
    assert uv.ndim == 3 and uv.shape[2] == 2
    assert uv.shape[0] == len(valid) and uv.shape[1] == len(x) == len(y)
    assert abs(fs - FS) < 1e-5, f'Unexpected frequency: {fs}'
    assert valid.all(), 'Invalid frames found: inspect before proceeding.'
    assert np.isfinite(uv).all(), 'NaN/Inf in velocity array.'
    x0, y0 = x.min(), y.min()
    xr, yr = np.unique(np.round(x-x0, 4)), np.unique(np.round(y-y0, 4))
    nx, ny = len(xr), len(yr)
    assert nx*ny == len(x), 'Not a complete rectangular grid.'
    # Determine original point index by nearest grid coordinate; verify geometry.
    ix = np.argmin(np.abs((x-x0)[:,None]-xr[None,:]), axis=1)
    iy = np.argmin(np.abs((y-y0)[:,None]-yr[None,:]), axis=1)
    assert len(np.unique(iy*nx+ix)) == len(x), 'Duplicate grid indices.'
    assert np.max(np.abs(x-x0-xr[ix])) < 0.002
    assert np.max(np.abs(y-y0-yr[iy])) < 0.002
    ordered = np.empty_like(uv)
    # flatten grid indexing is iy*nx + ix, row-major in y then x
    ordered[:, iy*nx+ix, :] = uv
    return ordered.reshape(len(uv),ny,nx,2),xr,yr,fs,(x0,y0)


def bilinear(sample, xs, ys, tx, ty):
    # vectorized interpolator shared by all snapshots; no extrapolation
    assert tx.min() >= xs.min() and tx.max() <= xs.max()
    assert ty.min() >= ys.min() and ty.max() <= ys.max()
    j = np.searchsorted(xs, tx, side='right')-1
    i = np.searchsorted(ys, ty, side='right')-1
    j=np.clip(j,0,len(xs)-2); i=np.clip(i,0,len(ys)-2)
    wx=(tx-xs[j])/(xs[j+1]-xs[j])
    wy=(ty-ys[i])/(ys[i+1]-ys[i])
    a=sample[:, i[:,None], j[None,:], :]
    b=sample[:, i[:,None], (j+1)[None,:], :]
    c=sample[:, (i+1)[:,None], j[None,:], :]
    d=sample[:, (i+1)[:,None], (j+1)[None,:], :]
    wx=wx[None,None,:,None].astype(np.float32)
    wy=wy[None,:,None,None].astype(np.float32)
    return ((1-wy)*((1-wx)*a+wx*b)+wy*((1-wx)*c+wx*d)).astype(np.float32)


def main():
    datasets = {k:read_grid(ROOT / v) for k,v in FILES.items()}
    width=min(v[1][-1] for v in datasets.values())
    height=min(v[2][-1] for v in datasets.values())
    tx=np.linspace(MARGIN_MM,width-MARGIN_MM,NX)
    ty=np.linspace(MARGIN_MM,height-MARGIN_MM,NY)
    print('COMMON preliminary ROI (mm):',round(width,3),'x',round(height,3))
    print('TARGET:',NY,'x',NX,'; Uref:',U_REF_MM_S,'mm/s')
    print('CAUTION: Box-relative origins aligned by assumption, not physical fiducials.')
    records=[]
    fig,axes=plt.subplots(1,2,figsize=(7.5,8),sharex=True,sharey=True)
    for ax,(name,(arr,xs,ys,fs,original_origin)) in zip(axes,datasets.items()):
        mapped=bilinear(arr,xs,ys,tx,ty)
        # NO temporal mean subtraction, standardisation, PCA or model fitting here.
        # These must be fitted using TRAINING data only in the model script.
        scaled=mapped/U_REF_MM_S
        assert mapped.shape==(7000,NY,NX,2)
        assert np.isfinite(scaled).all()
        dest=OUT/f'Step04_{name}_sharedgrid.npz'
        np.savez_compressed(dest,uv_star=scaled,uv_mm_s=mapped,
                            x_rel_mm=tx.astype('float32'),y_rel_mm=ty.astype('float32'),
                            x_over_L=(tx/L_MM).astype('float32'),
                            y_over_H=(ty/H_MM).astype('float32'),
                            fs_hz=np.array(fs,dtype='float32'),
                            original_min_xy_mm=np.asarray(original_origin,dtype='float32'))
        mean=scaled.mean(axis=0)
        ax.pcolormesh(tx,ty,mean[:,:,0],cmap='RdBu_r',shading='auto',vmin=-.08,vmax=.08)
        ax.set_title(name)
        ax.set_xlabel('Relative X (mm)')
        ax.set_aspect('equal')
        records.append([name,arr.shape[0],arr.shape[1],arr.shape[2],xs[-1],ys[-1],
                        original_origin[0],original_origin[1],scaled.shape[1],scaled.shape[2],
                        float(np.sqrt(np.mean(mean[:,:,0]**2)))])
        print(f'{name}: {arr.shape} => {scaled.shape}; saved {dest.name}')
    axes[0].set_ylabel('Relative Y (mm)')
    fig.suptitle('Preliminary shared ROI: box-relative coordinates only')
    fig.tight_layout()
    image_path=FIG/'Fig07_preliminary_common_grid.png'
    fig.savefig(image_path,dpi=180)
    plt.close(fig)
    csv_path=OUT/'Step04_grid_diagnostics.csv'
    with csv_path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(['plane','frames','original_ny','original_nx','X_span_mm',
                         'Y_span_mm','X_origin_mm','Y_origin_mm','common_ny',
                         'common_nx','RMS_of_mean_U_star'])
        writer.writerows(records)
    print('PASS: Step04 provisional inputs & diagnostic figure generated.')
    print('Outputs:',csv_path,image_path)
    print('IMPORTANT: Confirm cavity boundaries before treating grid as exact physical registration.')

if __name__=='__main__':
    main()
