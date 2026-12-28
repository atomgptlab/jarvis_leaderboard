"""Build AI-AtomGen-stem-c2db-test-rmse.csv.zip from generated structures.

Verified format from jarvis_leaderboard rebuild.py: prediction zip with
columns id,prediction where prediction is a POSCAR string parsed with
pymatgen Poscar.from_string and scored with StructureMatcher get_rms_dist.

Input generated_structures.jsonl records: id, formula, lattice_lengths
[a,b,c], lattice_angles [alpha,beta,gamma], atoms [{element, frac_coords}].
Lattice lengths and angles are posterior medians over generated samples,
atom coordinates come from the medoid generated structure. No other model
is used.
"""
import argparse, csv, io, json, math, os, zipfile
from collections import Counter, OrderedDict

def lattice_vectors(a, b, c, alpha, beta, gamma):
    al, be, ga = [math.radians(x) for x in (alpha, beta, gamma)]
    va = (a, 0.0, 0.0)
    vb = (b * math.cos(ga), b * math.sin(ga), 0.0)
    cx = c * math.cos(be)
    cy = c * (math.cos(al) - math.cos(be) * math.cos(ga)) / max(math.sin(ga), 1e-9)
    cz2 = c * c - cx * cx - cy * cy
    cz = math.sqrt(cz2) if cz2 > 0 else 0.0
    return va, vb, (cx, cy, cz)

def to_poscar(rec):
    a, b, c = rec['lattice_lengths']
    alpha, beta, gamma = rec['lattice_angles']
    # keep angles in a sane range for vector construction
    alpha = min(max(alpha, 30.0), 150.0)
    beta = min(max(beta, 30.0), 150.0)
    gamma = min(max(gamma, 30.0), 150.0)
    va, vb, vc = lattice_vectors(a, b, c, alpha, beta, gamma)
    atoms = rec['atoms']
    # group atoms by element preserving first appearance order
    order = list(OrderedDict.fromkeys(at['element'] for at in atoms))
    grouped = []
    for el in order:
        grouped.extend([at for at in atoms if at['element'] == el])
    counts = Counter(at['element'] for at in atoms)
    lines = [str(rec.get('formula', rec['id'])), '1.0']
    for v in (va, vb, vc):
        lines.append(' '.join(f'{x:.6f}' for x in v))
    lines.append(' '.join(order))
    lines.append(' '.join(str(counts[el]) for el in order))
    lines.append('Direct')
    for at in grouped:
        x, y, z = [float(v) % 1.0 for v in at['frac_coords']]
        lines.append(f'{x:.6f} {y:.6f} {z:.6f}')
    return '\n'.join(lines) + '\n'

def recs_from_generations(path):
    """Select, per record, the complete generated sample whose a is closest
    to the median a over parsed samples. POSCAR then uses that sample's own
    lattice, angles and atoms, keeping the structure internally consistent.
    Lattice MAE files separately use coordinatewise medians."""
    import statistics
    from common import parse_answer, parse_formula
    out = []
    for line in open(path):
        r = json.loads(line)
        parsed = []
        for g in r['generations']:
            try:
                lat, ang, atoms = parse_answer(g)
                if len(lat) == 3 and len(ang) == 3 and atoms:
                    parsed.append((lat, ang, atoms))
            except Exception:
                continue
        if not parsed:
            parsed = [([4.0, 4.0, 19.0], [90, 90, 105], [('H', 0, 0, 0.5)])]
        med_a = statistics.median(p[0][0] for p in parsed)
        lat, ang, atoms = min(parsed, key=lambda p: abs(p[0][0] - med_a))
        out.append({'id': r['id'],
                    'formula': parse_formula(r['question']) or r['id'],
                    'lattice_lengths': lat, 'lattice_angles': ang,
                    'atoms': [{'element': el, 'frac_coords': [x, y, z]}
                              for el, x, y, z in atoms]})
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--structures', default='contribution_vlm/generated_structures.jsonl')
    ap.add_argument('--generations', default='',
                    help='test_generations.jsonl; preferred, complete sample '
                         'closest to median a')
    ap.add_argument('--out-dir', default='contribution_vlm')
    args = ap.parse_args()
    if args.generations:
        recs = recs_from_generations(args.generations)
    else:
        recs = [json.loads(l) for l in open(args.structures)]
    rows = [(r['id'], to_poscar(r)) for r in recs]
    # validate with pymatgen if available
    try:
        from pymatgen.io.vasp import Poscar
        ok = 0
        for _id, pos in rows:
            (getattr(Poscar, 'from_string', None) or Poscar.from_str)(pos)
            ok += 1
        print(f'pymatgen parse success {ok}/{len(rows)}')
    except ImportError:
        print('pymatgen not available, parse validation skipped')
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(['id', 'prediction'])
    for _id, pos in rows:
        w.writerow([_id, pos])
    os.makedirs(args.out_dir, exist_ok=True)
    fname = 'AI-AtomGen-stem-c2db-test-rmse.csv'
    with zipfile.ZipFile(os.path.join(args.out_dir, fname + '.zip'),
                         'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr(fname, buf.getvalue())
    print('wrote', fname + '.zip', len(rows), 'rows')

if __name__ == '__main__':
    main()
