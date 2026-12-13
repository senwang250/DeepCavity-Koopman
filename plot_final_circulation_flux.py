"""Publication figure from saved Step28 test predictions; no fitting or simulation.
Default: project/NC_stage9_momentum_flux; --data and --out override paths.
"""
from pathlib import Path
import argparse
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from matplotlib import font_manager


def records(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    p.add_argument('--data', type=Path, default=root/'NC_stage9_momentum_flux')
    p.add_argument('--out', type=Path, default=root/'figures'/'Final_manuscript')
    args = p.parse_args()
    data, out = args.data, args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = records(data/'per_origin.csv')
    scores = records(data/'scores.csv')
    lags = [r for r in records(data/'lag_selection.csv') if r['selected'].lower() == 'true']
    assert len(lags)==1 and lags[0]['lags_star']=='(0.0,)', lags
    cases = [(r, z) for r in (53000,81900,85000) for z in ('0.1','0.5')]
    result=[]
    for re, z in cases:
        rr=sorted([r for r in rows if int(r['Re'])==re and float(r['plane'])==float(z) and r['segment']=='test'],key=lambda r:int(r['origin']))
        with np.load(data/f'{re}_{z}_predictions.npz',allow_pickle=False) as d:
            t=d['test_origins'].astype(int); g=d['gamma'].copy(); H=int(d['H']); dt=float(d['dt']); assert np.array_equal(d['lag_frames'],[0])
        assert len(t)=={53000:15,81900:108,85000:43}[re]
        np.testing.assert_array_equal(t,[int(r['origin']) for r in rr])
        np.testing.assert_array_equal(t+H,[int(r['target_frame']) for r in rr])
        y,b,f=(np.array([float(r[k]) for r in rr]) for k in ('true_change','history_change','flux_change'))
        np.testing.assert_allclose(y,g[t+H]-g[t],atol=1e-12,rtol=1e-10)
        np.testing.assert_allclose(g[t],[float(r['gamma_initial']) for r in rr],atol=1e-12,rtol=1e-10)
        assert np.isfinite(np.stack([y,b,f])).all()
        e=np.sqrt(np.mean((np.stack([np.zeros_like(y),b,f])-y)**2,axis=1))
        for name,val in zip(('persistence','gamma_history','gamma_history_plus_flux'),e):
            s=[r for r in scores if int(r['Re'])==re and float(r['plane'])==float(z) and r['segment']=='test' and r['method']==name]
            assert len(s)==1
            np.testing.assert_allclose(val,float(s[0]['rmse']),atol=1e-12,rtol=1e-10)
        gain=100*(1-e[2]/e[1]); result.append(dict(re=re,z=z,t=t,g=g,H=H,dt=dt,y=y,b=b,f=f,e=e,gain=gain))
        print(f'{re} {z}: n={len(t)}, RMSE={e}, gain={gain:+.4f}%')
    family='Times New Roman' if any(f.name=='Times New Roman' for f in font_manager.fontManager.ttflist) else 'Liberation Serif'
    plt.rcParams.update({'font.family':family,'mathtext.fontset':'stix','font.size':12,'axes.labelsize':13,'axes.titlesize':13,'axes.linewidth':.9,'xtick.direction':'in','ytick.direction':'in','legend.fontsize':10,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
    blue='#17689B'; orange='#C65325'; gray='#A1A1A1'; black='#202020'
    fig,ax=plt.subplots(2,2,figsize=(11.0,7.6),layout='constrained')
    labels=[f'{r["re"]:,}\n{r["z"]}' for r in result]; x=np.arange(6); E=np.array([r['e'] for r in result]); G=np.array([r['gain'] for r in result])
    a=ax[0,0]
    for i,(name,col) in enumerate(zip(('Persistence','Circulation history','+ instantaneous flux'),(gray,blue,orange))):
        a.bar(x+(i-1)*.25,E[:,i],width=.23,color=col,label=name)
    a.set(xticks=x,xticklabels=labels,ylabel=r'RMSE of $\Delta\Gamma^*$',xlabel=r'$Re$ / $z/W$',ylim=(0,.038))
    a.legend(loc='upper left',ncol=1,frameon=False,handlelength=1.3, labelspacing=.24)
    a=ax[0,1]; a.bar(x,G,width=.58,color=[blue if v>=0 else orange for v in G]);a.axhline(0,color='.25',lw=.8)
    a.set(xticks=x,xticklabels=labels,ylabel='RMSE reduction (%)',xlabel=r'$Re$ / $z/W$',ylim=(-38,12))
    for xx,v in zip(x,G):
        a.text(xx,v+(.8 if v>=0 else -.8),f'{v:+.2f}',ha='center',va='bottom' if v>=0 else 'top',fontsize=10)
    c=result[2];t,g,H,dt=c['t'],c['g'],c['H'],c['dt'];o=6225
    sel=(t>=o-2*H)&(t+H<=o+500); tt=t[sel]; r=np.arange(tt[0],tt[-1]+H+1)
    a=ax[1,0];a.plot((r-o)*dt,g[r],color=black,lw=1.2,label='PIV');a.plot((tt+H-o)*dt,g[tt]+c['b'][sel],color=blue,lw=1.6,label='Circulation history');a.plot((tt+H-o)*dt,g[tt]+c['f'][sel],color=orange,lw=1.3,ls='--',label='+ instantaneous flux');a.axvline(0,color='.45',lw=.8);a.axvline(H*dt,color='.6',lw=.8,ls=':');a.set(xlabel=r'Target time relative to frame 6225, $t^*$',ylabel=r'$\Gamma^*$');a.legend(loc='upper left',frameon=False,handlelength=1.6,labelspacing=.25)
    a=ax[1,1];a.plot((tt-o)*dt,c['y'][sel],color=black,lw=1.4);a.plot((tt-o)*dt,c['b'][sel],color=blue,lw=1.6);a.plot((tt-o)*dt,c['f'][sel],color=orange,lw=1.3,ls='--');a.axhline(0,color='.6',lw=.8);a.axvline(0,color='.45',lw=.8);a.set(xlabel=r'Issue time relative to frame 6225, $t^*$',ylabel=r'$\Delta\Gamma^*$')
    for i,a in enumerate(ax.flat):
        a.text(-.13,1.035,f'({chr(97+i)})',transform=a.transAxes,fontweight='bold',fontsize=14,va='bottom')
        a.tick_params(which='major',length=5,top=True,right=True)
        a.tick_params(which='minor',length=2.5,top=True,right=True)
        a.yaxis.set_minor_locator(AutoMinorLocator(2))
        if i>=2:a.xaxis.set_minor_locator(AutoMinorLocator(2))
    fig.savefig(out/'figure_circulation_flux.pdf',bbox_inches='tight');fig.savefig(out/'figure_circulation_flux.png',dpi=600,bbox_inches='tight');plt.close(fig)
    with (out/'figure_circulation_flux_values.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['Re','z/W','n_test_origins','horizon_frames','horizon_star','persistence_rmse','history_rmse','history_plus_flux_rmse','rmse_reduction_percent'])
        for c in result:w.writerow([c['re'],c['z'],len(c['t']),c['H'],c['H']*c['dt'],*c['e'],c['gain']])
    print('PASS: all six conditions reproduce Step28 scores. Font:',family,'Output:',out)

if __name__=='__main__':main()
