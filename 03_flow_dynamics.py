from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch

ROOT = Path(__file__).resolve().parent
FIG = ROOT / 'figures'
RES = ROOT / 'results'
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
FILES = {'Center_z0.5':'PIV_plane_0p5_first10s.npz', 'NearWall_z0.1':'PIV_plane_0p1_first10s.npz'}
U_LID = 819.0  # mm/s


def grid_shape(x,y):
    xu,xi = np.unique(np.round(x,5), return_inverse=True)
    yu,yi = np.unique(np.round(y,5), return_inverse=True)
    if len(xu)*len(yu)!=len(x) or np.unique(yi*len(xu)+xi).size!=len(x):
        raise ValueError('Not a complete rectangular grid; check grid and coordinates')
    return xu,yu,xi,yi


def autocorr(series, max_lag):
    a = np.asarray(series,dtype=np.float64)
    a = a - a.mean()
    n=len(a)
    fftn=1 << ((2*n-1).bit_length())
    ft=np.fft.rfft(a, n=fftn)
    ac=np.fft.irfft(ft*np.conj(ft),n=fftn)[:max_lag+1]
    ac=ac / np.arange(n,n-max_lag-1,-1)
    return ac/ac[0] if ac[0]>1e-20 else np.full_like(ac,np.nan)

results={}
for name,filename in FILES.items():
    with np.load(ROOT / filename,allow_pickle=False) as data:
        uv=data['uv'].astype(np.float64)
        x=data['x_mm'].astype(np.float64)
        y=data['y_mm'].astype(np.float64)
        valid=data['valid_frame']
        fs=float(data['fs_hz'])
    if not np.all(valid):
        raise ValueError(f'{name}: invalid frame flags require review')
    if not np.isfinite(uv).all():
        raise ValueError(f'{name}: non-finite velocities require review')
    xu,yu,xi,yi=grid_shape(x,y)
    n=len(uv)
    u=uv[:,:,0]
    v=uv[:,:,1]
    um=u.mean(axis=0)
    vm=v.mean(axis=0)
    U=np.full((len(yu),len(xu)), np.nan)
    V=np.full_like(U,np.nan)
    U[yi,xi]=um
    V[yi,xi]=vm
    if not np.isfinite(U).all():
        raise ValueError('Grid mapping incomplete')
    # Selected point: nearest actual grid position to centre of measured field.
    target=((x.min()+x.max())/2, (y.min()+y.max())/2)
    idx=np.argmin((x-target[0])**2+(y-target[1])**2)
    signal=u[:,idx]
    max_lag=min(n//4,int(2*fs))
    ac=autocorr(signal,max_lag)
    freq,psd=welch(signal-signal.mean(),fs=fs,nperseg=min(2048,n),detrend='constant')
    # First non-positive crossing; if absent, report nan rather than extrapolate.
    crossings=np.where(ac[1:]<=0)[0]
    first_zero=(crossings[0]+1) if len(crossings) else None
    tau=float(np.trapezoid(ac[:first_zero+1], dx=1/fs)) if first_zero else np.nan
    # Rightmost interior and rightmost columns: diagnostic only.
    right=U[:,-1]
    inner=U[:,-2]
    right_diff=float(np.sqrt(np.mean((right-inner)**2)))
    results[name]=dict(x=xu-xu.min(),y=yu-yu.min(),U=U,V=V,
                       fs=fs,ac=ac,freq=freq,psd=psd,tau=tau,
                       point=(x[idx],y[idx]),right_diff=right_diff,
                       u_point=signal)
    print(f'{name}: {n} frames; {len(xu)} x {len(yu)} grid; fs={fs:.1f} Hz')
    print(f'  reference point (original mm): {x[idx]:.2f}, {y[idx]:.2f}')
    print(f'  ACF first-zero integral time = {tau:.5f} s (NaN = no crossing)')
    print(f'  rightmost vs adjacent U-column RMSE = {right_diff:.3f} mm/s')

# Figure 03: mean in-plane velocity and streamlines (diagnostic)
fig,axs=plt.subplots(1,2,figsize=(10,8),constrained_layout=True)
maxspd=max(np.hypot(q['U'],q['V']).max() for q in results.values())
for ax,(name,d) in zip(axs,results.items()):
    X,Y=np.meshgrid(d['x'],d['y'])
    speed=np.hypot(d['U'],d['V'])
    pcm=ax.pcolormesh(X,Y,speed,cmap='viridis',vmin=0,vmax=maxspd,shading='auto')
    ax.streamplot(d['x'],d['y'],d['U'],d['V'],color='white',density=1.0,linewidth=.8,arrowsize=.8)
    ax.set_title(name)
    ax.set_xlabel('Relative X (mm)')
    ax.set_ylabel('Relative Y (mm)')
    ax.set_aspect('equal')
fig.colorbar(pcm,ax=axs,label='Mean in-plane speed (mm/s)',shrink=.75)
fig.savefig(FIG/'Fig03_mean_streamlines.png',dpi=220)
plt.close(fig)

# Figure 04: mean streamwise velocity with shared color limits
fig,axs=plt.subplots(1,2,figsize=(10,8),constrained_layout=True)
lim=max(np.abs(q['U']).max() for q in results.values())
for ax,(name,d) in zip(axs,results.items()):
    X,Y=np.meshgrid(d['x'],d['y'])
    pcm=ax.pcolormesh(X,Y,d['U'],shading='auto',cmap='RdBu_r',vmin=-lim,vmax=lim)
    ax.set_title(name)
    ax.set_xlabel('Relative X (mm)')
    ax.set_ylabel('Relative Y (mm)')
    ax.set_aspect('equal')
fig.colorbar(pcm,ax=axs,label='Mean U (mm/s)',shrink=.75)
fig.savefig(FIG/'Fig04_mean_U_shared_scale.png',dpi=220)
plt.close(fig)

# Figure 05: normalized ACF for representative point
fig,ax=plt.subplots(figsize=(9,5))
for name,d in results.items():
    lag=np.arange(len(d['ac']))/d['fs']
    ax.plot(lag,d['ac'],label=name,lw=1.5)
ax.axhline(0,color='gray',lw=.8)
ax.set_xlabel('Lag (s)')
ax.set_ylabel('Velocity-fluctuation ACF')
ax.legend()
ax.grid(alpha=.25)
fig.tight_layout()
fig.savefig(FIG/'Fig05_velocity_ACF.png',dpi=220)
plt.close(fig)

# Figure 06: Welch PSD of representative point, excluding zero frequency
fig,ax=plt.subplots(figsize=(9,5))
for name,d in results.items():
    f,p=d['freq'],d['psd']
    ax.semilogy(f[1:],np.maximum(p[1:],1e-18),label=name)
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('PSD of U (mm²/s²/Hz)')
ax.legend()
ax.grid(alpha=.25)
fig.tight_layout()
fig.savefig(FIG/'Fig06_velocity_PSD.png',dpi=220)
plt.close(fig)

with open(RES/'Step03_diagnostics.csv','w',newline='',encoding='utf-8-sig') as fh:
    writer=csv.writer(fh)
    writer.writerow(['plane','fs_hz','x_reference_mm','y_reference_mm','acf_integral_s','right_column_rmse_mm_s'])
    for name,d in results.items():
        writer.writerow([name,d['fs'],*d['point'],d['tau'],d['right_diff']])
print('Finished. Figures: Fig03–Fig06. Summary: results/Step03_diagnostics.csv')
