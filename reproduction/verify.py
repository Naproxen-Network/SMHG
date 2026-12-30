"""Verify the reference data and optionally repeat selected numerical analyses."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def check_files():
    records = (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    for record in records:
        expected, name = record.split('  ', 1)
        digest = hashlib.sha256()
        with (ROOT / name).open('rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f'File differs from reference: {name}')
    print(f'Checked {len(records)} reference files.', flush=True)


def run(script):
    subprocess.run([sys.executable, str(script)], check=True, cwd=ROOT.parent)


def compare_csv(original, fresh):
    with original.open(newline='') as src, fresh.open(newline='') as out:
        a, b = list(csv.reader(src)), list(csv.reader(out))
    if len(a) != len(b):
        raise ValueError(f'Row count changed in {original.name}')
    for i, (x, y) in enumerate(zip(a, b), start=1):
        if len(x) != len(y):
            raise ValueError(f'Column count changed in {original.name} row {i}')
        for j, (u, v) in enumerate(zip(x, y), start=1):
            if u != v and not math.isclose(float(u), float(v), rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f'{original.name} row {i} column {j}: {u} vs {v}')


def check_table():
    source = ROOT / 'table2'
    with TemporaryDirectory() as temp:
        copy = Path(temp) / 'table2'
        shutil.copytree(source, copy, ignore=shutil.ignore_patterns('*.csv', '__pycache__'))
        run(copy / 'analyse.py')
        for name in ['estimates', 'curves', 'batches', 'leave_one_batch_out']:
            compare_csv(source / f'{name}.csv', copy / f'{name}.csv')
        with (copy / 'estimates.csv').open() as f:
            pooled = [r for r in csv.DictReader(f)
                      if r['cohort'] == 'pooled' and r['contrast'] == 'persistent_minus_iid']
        with (copy / 'leave_one_batch_out.csv').open() as f:
            omissions = list(csv.DictReader(f))
        if len(pooled) != 6 or any(int(r['n']) != 1728 for r in pooled) or len(omissions) != 54:
            raise ValueError('Unexpected Table 2 sample sizes')
        print('Verified Table 2 summaries for six networks and 54 batch omissions.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--numerical', action='store_true', help='Recompute selected summaries.')
    options = parser.parse_args()
    check_files()
    if options.numerical:
        check_table()
        run(ROOT / 'structure' / 'congress.py')
        run(ROOT / 'synchronization' / 'verify.py')
        print('All selected numerical checks passed.')
