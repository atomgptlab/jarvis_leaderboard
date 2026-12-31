"""Reproduce SitePair-KR on the public mag2d_chem train/test split.

Requires Python 3.10+ and NumPy. No packages are installed by this script.
Offline mode: set MAG2D_ZIP and MAG2D_SPLIT to the two published archives.
"""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from sitepair import signature, predict

HERE = Path(__file__).resolve().parent
CSV = 'AI-SinglePropertyPrediction-magnetic_moment-mag2d_chem-test-mae.csv'
SPLIT = 'mag2d_chem_magnetic_moment.json'
FEATURES = 'mag2d_chem.json'
BENCHMARK = 'benchmarks/AI/SinglePropertyPrediction/' + SPLIT + '.zip'
SOURCE = 'https://ndownloader.figshare.com/files/40720004'
URL = ('https://raw.githubusercontent.com/atomgptlab/jarvis_leaderboard/'
       '2a29d295627b55ce7ba6813f0855582e582a38a8/jarvis_leaderboard/' + BENCHMARK)
DATA_SHA = '34dbcc45d81146f4f24d8ddf57b609aa665bc8abbc70f775f280c28267c72c76'
SPLIT_SHA = '28336c72961e809c83993b294a281db92f1501a016a56f20edb9ed38d6aad3e4'


def original(env, name, sha, url, local=None):
    path = os.environ.get(env)
    if path:
        data = Path(path).read_bytes()
    elif local is not None and local.is_file():
        data = local.read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            data = response.read(1_000_000)
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f'Unexpected archive for {name}')
    with ZipFile(io.BytesIO(data)) as archive:
        return json.loads(archive.read(name))


def infer(formula, train, test_ids):
    if set(train) & set(test_ids) or len(set(test_ids)) != 46:
        raise ValueError('Unexpected ID split')
    query = [signature(formula[k]) for k in test_ids]
    excluded = set(query)
    fit = [k for k in train if signature(formula[k]) not in excluded]
    x = [signature(formula[k]) for k in fit]
    if len(fit) != 179 or set(x) & excluded:
        raise ValueError('Unexpected overlap after grouping by formula')
    y = np.array([train[k] for k in fit], dtype=float)
    pred = predict(x, y, query)
    if len(pred) != len(test_ids) or not np.isfinite(pred).all():
        raise ValueError('Invalid predictions')
    return {k: float(v) for k, v in zip(test_ids, pred)}


def report(pred):
    target = HERE / (CSV + '.zip')
    if not target.is_file():
        stream = io.StringIO()
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['id', 'prediction'])
        writer.writerows((k, f'{v:.10f}') for k, v in pred.items())
        member = ZipInfo(CSV)
        member.create_system = 3
        member.external_attr = 0o100644 << 16
        with ZipFile(target, 'x') as archive:
            archive.writestr(member, stream.getvalue().encode(), ZIP_DEFLATED)
    with ZipFile(target) as archive:
        if archive.namelist() != [CSV]:
            raise ValueError('Unexpected file in archive')
        rows = list(csv.DictReader(io.StringIO(archive.read(CSV).decode())))
    saved = {row['id']: float(row['prediction']) for row in rows}
    if len(rows) != len(pred) or set(saved) != set(pred):
        raise ValueError('Missing or duplicated ID')
    err = max(abs(saved[k] - pred[k]) for k in pred)
    if err > 1e-8:
        raise ValueError(f'Replay mismatch {err:.4g}')
    print(f'Rows: {len(saved)}, maximum replay deviation: {err:.3g}')
    return saved


def main():
    # The public source contains other fields. Only ID and formula are used.
    formula = {str(a['id']): a['formula']
               for a in original('MAG2D_ZIP', FEATURES, DATA_SHA, SOURCE)}
    split = original('MAG2D_SPLIT', SPLIT, SPLIT_SHA, URL,
                     HERE.parents[1] / BENCHMARK)
    saved = report(infer(formula, split['train'], list(split['test'])))
    # Open test targets for scoring only, after comparing the frozen CSV.
    mae = np.mean([abs(saved[k] - float(v)) for k, v in split['test'].items()])
    print(f'MAE: {mae:.10f}, leaderboard precision: {mae:.4f}')


if __name__ == '__main__':
    main()
