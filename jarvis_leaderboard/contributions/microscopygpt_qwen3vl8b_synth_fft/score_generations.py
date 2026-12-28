"""Score VLM generations: parse structures, MAE for lattice parameters.

Usage: python score_generations.py --gen val_generations.jsonl
Also writes lattice csv.zip files when --write-csv-dir is given (test mode).
"""
import argparse, json, os, re, zipfile
import numpy as np
import pandas as pd
from common import parse_answer, parse_formula, formula_counts
from collections import Counter
import math

def validity_reason(parsed, formula):
    """Stoichiometry and minimum distance validity for a generated sample.
    Element counts must be a positive integer multiple of the formula unit.
    Minimum periodic in plane distance must exceed 0.8 angstrom approx."""
    lat, ang, atoms = parsed
    if formula:
        want = formula_counts(formula)
        got = Counter(el for el, *_ in atoms)
        if set(got) != set(want):
            return 'element_set'
        ratios = [got[el] / want[el] for el in want]
        if not all(abs(r - round(r)) < 1e-6 and r >= 1 for r in ratios):
            return 'stoichiometry'
        if len(set(round(r) for r in ratios)) != 1:
            return 'stoichiometry'
    a, b, c = lat
    al, be, ga = [math.radians(x) for x in ang]
    va = np.array([a, 0.0, 0.0])
    vb = np.array([b * math.cos(ga), b * math.sin(ga), 0.0])
    cx = c * math.cos(be)
    cy = c * (math.cos(al) - math.cos(be) * math.cos(ga)) / max(math.sin(ga), 1e-9)
    cz = math.sqrt(max(c * c - cx * cx - cy * cy, 0.0))
    vc = np.array([cx, cy, cz])
    frac = [np.array([x, y, z], dtype=float) for _, x, y, z in atoms]
    for i in range(len(frac)):
        for j in range(i + 1, len(frac)):
            df = frac[i] - frac[j]
            df -= np.round(df)  # minimum image in fractional space
            cart = df[0] * va + df[1] * vb + df[2] * vc
            if np.linalg.norm(cart) < 0.8:
                return 'min_distance'
    return None

def is_valid(parsed, formula):
    return validity_reason(parsed, formula) is None

def parse_generated(text):
    try:
        lat, ang, atoms = parse_answer(text)
        if len(lat) != 3 or len(ang) != 3 or not atoms:
            return None
        if not all(np.isfinite(lat + ang)):
            return None
        return lat, ang, atoms
    except Exception:
        return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen', required=True)
    ap.add_argument('--write-csv-dir', default='')
    ap.add_argument('--validity-filter', action='store_true',
                    help='drop samples failing stoichiometry or minimum '
                         'distance before median aggregation')
    ap.add_argument('--cluster', action='store_true',
                    help='mode first cluster aggregation in a, b, gamma, '
                         'median inside largest cluster')
    ap.add_argument('--mad-drop', action='store_true',
                    help='drop samples with a beyond 3 MAD from median a')
    args = ap.parse_args()
    recs = [json.loads(l) for l in open(args.gen)]
    props = ['a', 'b', 'c', 'alpha', 'beta', 'gamma']
    preds = {p: [] for p in props}; ids = []
    structures = []
    n_parse_fail = 0; n_gen = 0; reject_reasons = Counter()
    for r in recs:
        parsed = []
        for g in r['generations']:
            n_gen += 1
            p = parse_generated(g)
            if p is None:
                n_parse_fail += 1
            else:
                parsed.append(p)
        if args.validity_filter and parsed:
            formula = parse_formula(r['question'])
            valid = []
            for p in parsed:
                reason = validity_reason(p, formula)
                if reason is None:
                    valid.append(p)
                else:
                    reject_reasons[reason] += 1
            if valid:
                parsed = valid
        if not parsed:
            parsed = [([4.0, 4.0, 19.0], [90, 90, 105], [('H', 0, 0, 0.5)])]
        if args.mad_drop and len(parsed) > 3:
            avals = np.array([p[0][0] for p in parsed])
            med = np.median(avals)
            mad = np.median(np.abs(avals - med)) + 1e-9
            keep = [p for p in parsed if abs(p[0][0] - med) <= 3 * 1.4826 * mad]
            if len(keep) >= 2:
                parsed = keep
        if args.cluster and len(parsed) > 2:
            clusters = []
            for p in parsed:
                placed = False
                for cl in clusters:
                    q = cl[0]
                    if (abs(p[0][0] - q[0][0]) < 0.2
                            and abs(p[0][1] - q[0][1]) < 0.2
                            and abs(p[1][2] - q[1][2]) < 5):
                        cl.append(p); placed = True; break
                if not placed:
                    clusters.append([p])
            parsed = max(clusters, key=len)
        lat_med = np.median([p[0] for p in parsed], axis=0)
        ang_med = np.median([p[1] for p in parsed], axis=0)
        vals = list(lat_med) + list(ang_med)
        for p, v in zip(props, vals):
            preds[p].append(float(v))
        ids.append(r['id'])
        # medoid generation by lattice closeness
        dists = [abs(p[0][0] - lat_med[0]) + abs(p[0][1] - lat_med[1])
                 for p in parsed]
        best = parsed[int(np.argmin(dists))]
        structures.append({'id': r['id'],
                           'formula': parse_formula(r['question']),
                           'lattice_lengths': [round(float(v), 4) for v in lat_med],
                           'lattice_angles': [round(float(v), 3) for v in ang_med],
                           'atoms': [{'element': el,
                                      'frac_coords': [round(float(x), 4) for x in (x, y, z)]}
                                     for el, x, y, z in best[2]]})
    print(f'records {len(recs)} generations {n_gen} parse failures {n_parse_fail}')
    if reject_reasons:
        print('validity rejections', dict(reject_reasons))
    if recs and 'answer' in recs[0]:
        true = {p: [] for p in props}
        for r in recs:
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
                print(f'a MAE a in [{lo},{hi}): {aerr[m].mean():.4f} (n={m.sum()})')
    if args.write_csv_dir:
        os.makedirs(args.write_csv_dir, exist_ok=True)
        for p in props:
            fname = f'AI-AtomGen-stem_{p}-c2db-test-mae.csv'
            csv = pd.DataFrame({'id': ids, 'prediction': preds[p]}).to_csv(index=False)
            with zipfile.ZipFile(os.path.join(args.write_csv_dir, fname + '.zip'),
                                 'w', zipfile.ZIP_DEFLATED) as z:
                z.writestr(fname, csv)
            print('wrote', fname + '.zip', len(ids))
        with open(os.path.join(args.write_csv_dir, 'generated_structures.jsonl'), 'w') as f:
            for s in structures:
                f.write(json.dumps(s) + '\n')

if __name__ == '__main__':
    main()
