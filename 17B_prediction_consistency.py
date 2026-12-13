"""Step 17B: independent numerical audit of Step15 vs Step16 predictions.

Run this script in the DDeepCavity-Koopman project directory.
Does not modify pre-existing results, models or figures. CPU inference only.
"""
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location
import csv
import hashlib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
RES = ROOT / 'results'
MODEL = ROOT / 'models' / 'Step10_shared_betaVAE_best.pth'
ORIGINS = (6075, 6225, 6350)
HORIZONS = (200, 300, 500)
D = 20
WINDOW = 150
RIDGE = 1e-6


def load_module(alias, name):
    spec = spec_from_file_location(alias, ROOT / name)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load {name}')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def csv_lookup(name):
    file = RES / name
    if not file.exists():
        print(f'WARNING: CSV missing: {file}')
        return {}
    with file.open('r', encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    entries = {}
    for row in rows:
        if 'origin' not in row or 'horizon' not in row or 'method' not in row:
            raise ValueError(f'Unexpected CSV columns in {name}: {list(row)}')
        key = (int(row['origin']), int(row['horizon']), row['method'])
        if key in entries:
            raise ValueError(f'Duplicate key in {name}: {key}')
        entries[key] = row
    return entries


def diagnostics(true, pred):
    true = np.asarray(true, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if true.shape != (40, 18, 2) or pred.shape != true.shape:
        raise ValueError(f'Unexpected maps {true.shape}, {pred.shape}')
    a = true - true.mean(axis=(0, 1), keepdims=True)
    b = pred - pred.mean(axis=(0, 1), keepdims=True)
    return {
        'rmse': float(np.sqrt(np.mean((pred - true)**2))),
        'corr': float(np.sum(a*b) / (np.linalg.norm(a)*np.linalg.norm(b)+1e-15)),
        'variance': float(np.mean(b*b) / (np.mean(a*a)+1e-15)),
    }


def field_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def main():
    torch.set_num_threads(2)
    print('Step17B independent audit; read-only existing data; CPU; no training')
    with np.load(RES / 'Step04_nearwall_0p1_sharedgrid.npz', allow_pickle=False) as f:
        truth = np.asarray(f['uv_star'], dtype=np.float32)
    with np.load(RES / 'Step11_shared_pca_trainonly.npz', allow_pickle=False) as f:
        wall = np.asarray(f['nearwall_pca'][:, :D], dtype=np.float64)
        pc = np.asarray(f['components'][:D], dtype=np.float32)
        zmean = np.asarray(f['mean'], dtype=np.float32)
    assert truth.shape[1:] == (40,18,2), truth.shape
    assert pc.shape == (D, 50), pc.shape
    assert zmean.shape == (50,), zmean.shape
    koop = load_module('koop_step17b', '08B_adaptive_koopman.py')
    arch = load_module('vae_step17b', '05_beta_vae_train.py')
    ck = torch.load(MODEL, map_location='cpu', weights_only=True)
    net = arch.FlowVAE40x18(50).cpu().eval()
    net.load_state_dict(ck['model_state'], strict=True)
    avg = ck['mean'].detach().cpu().numpy().astype(np.float32)
    std = ck['std'].detach().cpu().numpy().astype(np.float32)
    csv15 = csv_lookup('Step15_structure_snapshots.csv')
    csv16 = csv_lookup('Step16_representation_dynamics_origin.csv')
    print(f'Input hashes: truth={field_hash(truth)}, wall={field_hash(wall)}, PCA={field_hash(pc)}')
    print(f'Parameters: D={D}, window={WINDOW}, ridge={RIDGE}, origins={ORIGINS}, horizons={HORIZONS}')
    pairs = []
    z50 = []
    for t in ORIGINS:
        if t < WINDOW - 1 or t + max(HORIZONS) >= len(truth):
            raise ValueError(f'Origin {t} outside valid range')
        k, b = koop.fit(wall[t-WINDOW+1:t+1], RIDGE)
        state = wall[t].copy()
        for h in range(1, max(HORIZONS)+1):
            state = state @ k + b
            if h in HORIZONS:
                pairs.append((t,h))
                z50.append(state.astype(np.float32) @ pc + zmean)
    z50 = np.stack(z50).astype(np.float32)
    with torch.inference_mode():
        batch = net.decode(torch.from_numpy(np.ascontiguousarray(z50))).cpu().numpy()
        singles = np.concatenate([
            net.decode(torch.from_numpy(np.ascontiguousarray(z50[i:i+1]))).cpu().numpy()
            for i in range(len(z50))
        ], axis=0)
    batch = batch.transpose(0,2,3,1)*std+avg
    singles = singles.transpose(0,2,3,1)*std+avg
    delta = batch.astype(np.float64) - singles.astype(np.float64)
    print(f'Batch vs individual decode: max_abs={np.max(np.abs(delta)):.9g}, '
          f'RMSE={np.sqrt(np.mean(delta**2)):.9g}')
    print('Per-origin comparison (new recomputation vs saved CSVs):')
    print(' origin    h    mode       RMSE       corr       variance  '
          'corr15     corr16     var15      var16')
    results = []
    for i, (t,h) in enumerate(pairs):
        for method, pred in [('raw_persistence', truth[t]),
                             ('adaptive_forecast', batch[i])]:
            d = diagnostics(truth[t+h], pred)
            key16 = (t,h,method)
            key15 = (t,h,'raw_persistence' if method=='raw_persistence' else 'shared_adaptive')
            r15 = csv15.get(key15)
            r16 = csv16.get(key16)
            corr15 = float(r15['correlation']) if r15 else float('nan')
            corr16 = float(r16['corr']) if r16 else float('nan')
            var15 = float(r15['spatial_variance_ratio']) if r15 else float('nan')
            var16 = float(r16['spatial_variance_ratio']) if r16 else float('nan')
            print(f'{t:7d} {h:4d} {method:>16} {d["rmse"]:10.6f} {d["corr"]:10.6f} '
                  f'{d["variance"]:10.6f} {corr15:10.6f} {corr16:10.6f} '
                  f'{var15:10.6f} {var16:10.6f}')
            results.append(dict(origin=t, horizon=h, method=method,
                                recomputed_rmse=d['rmse'], recomputed_corr=d['corr'],
                                recomputed_variance=d['variance'],
                                csv15_corr=corr15, csv16_corr=corr16,
                                csv15_variance=var15, csv16_variance=var16))
    out = RES/'Step17B_prediction_audit.csv'
    with out.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print('Saved:', out)
    print('Interpretation: compare recomputed metrics against csv15/csv16 on the SAME row.')
    print('WARNING: This script checks a fresh one-pass fit/decode. It does NOT prove that old scripts produced identical prediction arrays.')

if __name__ == '__main__':
    main()
