"""Aggregate matched-dimension metrics by plane, method and dimension after training."""
import argparse
from pathlib import Path
import pandas as pd

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('analysis_053_models/053_matched_models_results.csv'))
    p.add_argument('--out',type=Path,default=Path('analysis_053_models/053_final_model_summary.csv'))
    a=p.parse_args(); d=pd.read_csv(a.input)
    g=d.groupby(['dim','plane','method'],sort=True)
    out=g.agg(n=('RMSE','size'),RMSE_mean=('RMSE','mean'),RMSE_sd=('RMSE','std'),K2D_ratio_mean=('K2D_ratio','mean'),K2D_ratio_sd=('K2D_ratio','std'),Ruv_map_NRMSE_mean=('Ruv_map_NRMSE','mean'),Ruv_map_NRMSE_sd=('Ruv_map_NRMSE','std')).reset_index()
    a.out.parent.mkdir(parents=True,exist_ok=True);out.to_csv(a.out,index=False)
if __name__=='__main__':main()
