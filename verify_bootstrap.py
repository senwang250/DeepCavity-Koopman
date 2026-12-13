"""Verify the repaired Step15 bootstrap against saved project results, without overwriting them."""
from pathlib import Path
import argparse
import csv
import importlib.util
import shutil
import tempfile
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    args = p.parse_args()
    root = args.root.resolve()
    source = root / 'results' / 'Step14_long_horizon_origin_errors.csv'
    expected = root / 'results' / 'Step15_long_horizon_bootstrap.csv'
    if not source.is_file() or not expected.is_file():
        raise FileNotFoundError(f'Required saved inputs: {source}, {expected}')
    spec = importlib.util.spec_from_file_location('step15', Path(__file__).with_name('15_long_horizon_robustness.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with tempfile.TemporaryDirectory(prefix='deepcavity_verify_') as tmp:
        mod.RES = Path(tmp)
        mod.FIG = mod.RES
        shutil.copy2(source, mod.RES / source.name)
        actual, origins = mod.paired_analysis()
        with expected.open(encoding='utf-8-sig', newline='') as f:
            historical = list(csv.DictReader(f))
        key = lambda r: (r['method'], int(r['horizon_frames']))
        old = {key(r): r for r in historical}
        new = {key(r): r for r in actual}
        assert len(old) == len(historical) == len(new) == len(actual) == 10
        assert old.keys() == new.keys()
        for k, r in new.items():
            for field, value in r.items():
                if field == 'method':
                    assert value == old[k][field]
                else:
                    np.testing.assert_allclose(float(value), float(old[k][field]), rtol=1e-10, atol=1e-12, err_msg=f'{k}: {field}')
        np.testing.assert_array_equal(origins, np.arange(5950, 6500, 25))
        r = new[('shared_adaptive', 500)]
        print(f"500-frame RMSE improvement: {r['difference_rmse']:.12f}")
        print(f"95% interval: [{r['bootstrap_low']:.12f}, {r['bootstrap_high']:.12f}]")
        print(f"Wins: {r['better_origins']}/{len(origins)}")
        print('PASS: all 10 bootstrap rows match the saved results. Original project unchanged.')

if __name__ == '__main__':
    main()
