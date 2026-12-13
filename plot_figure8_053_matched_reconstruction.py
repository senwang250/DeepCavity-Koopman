#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 8: Dimension-matched reconstruction of 0.530 m/s deep-cavity PIV.

Run:
    python plot_figure8_053_matched_reconstruction.py \
        --csv 053_final_model_summary.csv \
        --out Figure_8_matched_dimension_reconstruction

Only the 50-dimensional AE and beta-VAE entries have three-seed standard
 deviations. Other entries are one training run, so no error bars are drawn.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=Path, default=Path('053_final_model_summary.csv'))
    parser.add_argument('--out', type=Path, default=Path('Figure_8_matched_dimension_reconstruction'))
    args = parser.parse_args()
    d = pd.read_csv(args.csv, encoding='utf-8-sig')
    req = {'method', 'dim', 'plane', 'RMSE_mean', 'RMSE_sd', 'n'}
    if not req.issubset(d.columns):
        raise ValueError(f'Missing columns: {sorted(req - set(d.columns))}')
    plt.rcParams.update({
        'font.family':'serif',
        'font.serif':['Times New Roman','Tinos','Liberation Serif','DejaVu Serif'],
        'mathtext.fontset':'stix',
        'font.size':15,
        'axes.labelsize':17,
        'xtick.labelsize':15,
        'ytick.labelsize':15,
        'axes.linewidth':1.25,
        'xtick.direction':'in',
        'ytick.direction':'in',
        'xtick.major.size':6,
        'ytick.major.size':6,
        'xtick.major.width':1.1,
        'ytick.major.width':1.1,
        'savefig.dpi':500,
        'svg.fonttype':'none',
    })
    markers = {'POD':'o','AE':'s','beta-VAE':'^'}
    colors = {'POD':'#242D35','AE':'#256C90','beta-VAE':'#CA713E'}
    labels = {'POD':'POD','AE':'AE', 'beta-VAE':r'$\beta$-VAE'}
    dims = [5,10,20,50]
    x = np.arange(len(dims))
    fig, axarr = plt.subplots(1,2,figsize=(13.0,5.2),sharey=False,constrained_layout=True)
    for ax, plane, letter, title in zip(axarr,[0.1,0.5],['a','b'],['Near-wall plane','Middle plane']):
        subset=d[np.isclose(d['plane'].astype(float),plane)]
        for method in ['POD','AE','beta-VAE']:
            s=subset[subset['method'].eq(method)].set_index('dim').reindex(dims)
            if s['RMSE_mean'].isna().any():
                raise ValueError(f'Missing dimension {method} plane {plane}')
            y=s['RMSE_mean'].to_numpy(dtype=float)
            n=s['n'].to_numpy(dtype=float)
            std=s['RMSE_sd'].to_numpy(dtype=float)
            err=np.where((n>1)&np.isfinite(std),std,0.0)
            ax.errorbar(x,y,yerr=err, color=colors[method], label=labels[method],
                        marker=markers[method], linewidth=2.2, markersize=8.5,
                        markerfacecolor='white', markeredgewidth=2,
                        elinewidth=1.6, capsize=4, capthick=1.4)
        ax.set_xticks(x, [str(t) for t in dims])
        ax.set_xlim(-0.18,3.18)
        ax.set_xlabel('Representation dimension')
        ax.set_ylabel(r'Normalized reconstruction RMSE')
        ax.set_title(f'({letter}) {title} ($z/W={plane:.1f}$)', loc='left',fontsize=16,pad=12)
        ax.tick_params(top=True,right=True)
        ax.grid(False)
        ax.ticklabel_format(axis='y',style='plain',useOffset=False)
        if plane==0.1: ax.set_ylim(0.008,0.018)
        else: ax.set_ylim(0.0135,0.023)
        ax.legend(frameon=False,fontsize=14,loc='upper right',ncol=1,
                  handlelength=1.8,handletextpad=.5,borderpad=.1)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    png=args.out.with_suffix('.png')
    svg=args.out.with_suffix('.svg')
    fig.savefig(png,dpi=500,bbox_inches='tight',pad_inches=0.07)
    fig.savefig(svg,bbox_inches='tight',pad_inches=0.07)
    plt.close(fig)
    print(f'Created {png} and {svg}')

if __name__=='__main__':
    main()
