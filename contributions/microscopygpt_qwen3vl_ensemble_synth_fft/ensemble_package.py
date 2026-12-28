"""Ensemble package builder: coordinatewise median lattice across model generation files.
Each input jsonl: records with id, question, generations list (1 greedy or N samples).
Per model per record: median lattice over its samples. Across models: median.
POSCAR: medoid complete generated structure (a closest to ensemble median a)
with ensemble median lattice applied. Writes 7 leaderboard csv.zip files.
Usage: python ensemble_package.py --out contribution_ensemble --inputs a.jsonl b.jsonl c.jsonl
Optional --score: if inputs carry answer, print fold validation MAE breakdown.
"""
import argparse, csv, io, json, math, os, zipfile
from collections import Counter, OrderedDict
import numpy as np
from common import parse_answer, parse_formula

def parse_generated(text):
    # handle optional Lattice prefix seen in v2 generations
    t = text.strip()
    for pref in ('Lattice:', 'Lattice', 'lattice:'):
        if t.startswith(pref):
            t = t[len(pref):].strip()
    try:
        return parse_answer(t)
    except Exception:
        return None

def lattice_vectors(a, b, c, alpha, beta, gamma):
    al, be, ga = [math.radians(x) for x in (alpha, beta, gamma)]
    va = (a, 0.0, 0.0)
    vb = (b * math.cos(ga), b * math.sin(ga), 0.0)
    cx = c * math.cos(be)
    cy = c * (math.cos(al) - math.cos(be) * math.cos(ga)) / max(math.sin(ga), 1e-9)
    cz2 = c * c - cx * cx - cy * cy
    return va, vb, (cx, cy, math.sqrt(cz2) if cz2 > 0 else 0.0)

def to_poscar(lat, ang, atoms):
    a, b, c = lat
    alpha, beta, gamma = [min(max(x, 30.0), 150.0) for x in ang]
    va, vb, vc = lattice_vectors(a, b, c, alpha, beta, gamma)
    order = list(OrderedDict.fromkeys(el for el, *_ in atoms))
    grouped = []
    for el in order:
        grouped.extend([at for at in atoms if at[0] == el])
    counts = Counter(el for el, *_ in atoms)
    lines = ['generated structure', '1.0']
    for v in (va, vb, vc):
        lines.append('  '.join(f'{x:.8f}' for x in v))
    lines.append(' '.join(order))
    lines.append(' '.join(str(counts[el]) for el in order))
    lines.append('Direct')
    for el, x, y, z in grouped:
        lines.append(f'{x % 1:.8f} {y % 1:.8f} {z % 1:.8f}')
    return '\n'.join(lines) + '\n'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', nargs='+', required=True)
    ap.add_argument('--out', default='contribution_ensemble')
    ap.add_argument('--score', action='store_true')
    args = ap.parse_args()
    models = []
    for path in args.inputs:
        recs = [json.loads(l) for l in open(path)]
        models.append(recs)
        print(path, len(recs), 'samples', len(recs[0]['generations']))
    ids = [r['id'] for r in models[0]]
    for recs in models[1:]:
        assert [r['id'] for r in recs] == ids, 'id order mismatch'
    props = ['a', 'b', 'c', 'alpha', 'beta', 'gamma']
    preds = {p: [] for p in props}
    poscars = []
    parse_fail = 0
    for idx in range(len(ids)):
        per_model = []
        all_structs = []
        for recs in models:
            parsed = []
            for g in recs[idx]['generations']:
                p = parse_generated(g)
                if p is None:
                    parse_fail += 1
                else:
                    parsed.append(p)
                    all_structs.append(p)
            if not parsed:
                parsed = [([4.0, 4.0, 19.0], [90, 90, 105], [('H', 0, 0, 0.5)])]
                all_structs.append(parsed[0])
            lat_med = np.median([p[0] for p in parsed], axis=0)
            ang_med = np.median([p[1] for p in parsed], axis=0)
            per_model.append(list(lat_med) + list(ang_med))
        ens = np.median(np.array(per_model), axis=0)
        for p, v in zip(props, ens):
            preds[p].append(float(v))
        best = min(all_structs, key=lambda p: abs(p[0][0] - ens[0]) + abs(p[0][1] - ens[1]))
        poscars.append(to_poscar(list(ens[:3]), list(ens[3:]), best[2]))
    print('records', len(ids), 'parse failures', parse_fail)
    if args.score and 'answer' in models[0][0]:
        true = {p: [] for p in props}
        for r in models[0]:
            lat, ang, atoms = parse_answer(r['answer'])
            for p, v in zip(props, list(lat) + list(ang)):
                true[p].append(v)
        for p in props:
            err = np.abs(np.array(preds[p]) - np.array(true[p]))
            print(f'{p} MAE {err.mean():.4f} medAE {np.median(err):.4f}')
        gamma = np.array(true['gamma']); aerr = np.abs(np.array(preds['a']) - np.array(true['a']))
        print(f"a hex MAE {aerr[gamma > 100].mean():.4f} (n={(gamma > 100).sum()}) "
              f"sq MAE {aerr[gamma <= 100].mean():.4f} (n={(gamma <= 100).sum()})")
        at = np.array(true['a'])
        for lo, hi in [(0, 3.5), (3.5, 4.5), (4.5, 6), (6, 99)]:
            m = (at >= lo) & (at < hi)
            if m.sum():
                print(f'a MAE [{lo},{hi}): {aerr[m].mean():.4f} (n={m.sum()})')
    os.makedirs(args.out, exist_ok=True)
    for p in props:
        fname = f'AI-AtomGen-stem_{p}-c2db-test-mae.csv'
        buf = io.StringIO(); w = csv.writer(buf); w.writerow(['id', 'prediction'])
        for i, v in zip(ids, preds[p]):
            w.writerow([i, f'{v:.6f}'])
        with zipfile.ZipFile(os.path.join(args.out, fname + '.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
            z.writestr(fname, buf.getvalue())
        print('wrote', fname + '.zip', len(ids))
    fname = 'AI-AtomGen-stem-c2db-test-rmse.csv'
    buf = io.StringIO(); w = csv.writer(buf); w.writerow(['id', 'prediction'])
    for i, pos in zip(ids, poscars):
        w.writerow([i, pos])
    with zipfile.ZipFile(os.path.join(args.out, fname + '.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr(fname, buf.getvalue())
    print('wrote', fname + '.zip', len(ids))
    # verify
    try:
        from pymatgen.io.vasp import Poscar
        ok = 0
        for pos in poscars:
            (getattr(Poscar, 'from_string', None) or Poscar.from_str)(pos); ok += 1
        print(f'pymatgen parse success {ok}/{len(poscars)}')
    except ImportError:
        print('pymatgen not available, parse validation skipped')

if __name__ == '__main__':
    main()
