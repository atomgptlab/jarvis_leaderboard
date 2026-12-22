"""Prepare VLM v2 data for MicroscopyGPT improvement run.

Changes from v1, all eligibility safe generative conditioning:
- Two separate images per record: STEM 256x256 and zero padded log FFT
  magnitude 256x256 (FFT padded to 1024, centre crop 256, Hann window,
  percentile normalisation). No peak numbers or text features.
- Synthetic renders from train structures only, fold aware. Source sampling
  oversamples hard cases: large a, a != b, a < b, square cells.
- Strain a and b with exact labels, fixed effective field of view, no
  rotation or flip augmentation. Small translation only.
- Gamma 119 snapped to 120 in training labels only (hexagonal convention
  cleaning). Validation answers keep original values for scoring.
- Answer format: Z line first, lattice lengths 2 decimals, angles integer,
  atom coordinates 3 decimals wrapped to [0,1).
Test mode reads only id, image, question columns.
"""
import argparse, io, json, os
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from common import parse_formula, parse_answer, formula_counts, ELEMENT_Z
from multiprocessing import Pool

L0 = 12.92
FORMAT_HINT = (" Output format: first line Z=<number of formula units>, "
               "second line lattice lengths a b c in angstrom with 2 decimals, "
               "third line angles alpha beta gamma in degrees, then one atom "
               "per line as element and fractional coordinates.")

def snap_gamma(ang):
    ang = list(ang)
    if abs(ang[2] - 119) < 0.5:
        ang[2] = 120.0
    return ang

def format_answer(lat, ang, atoms, formula):
    n_unit = sum(formula_counts(formula).values()) if formula else len(atoms)
    z = max(1, int(round(len(atoms) / max(1, n_unit))))
    ang = snap_gamma(ang)
    lines = [f'Z={z}',
             ' '.join(f'{v:.2f}' for v in lat),
             ' '.join(f'{v:.0f}' for v in ang)]
    for el, x, y, zc in atoms:
        lines.append(f'{el} {x % 1:.3f} {y % 1:.3f} {zc % 1:.3f}')
    return '\n'.join(lines) + '. The miller index is (0 0 1).'

def fft_image(arr):
    win = np.hanning(256)[:, None] * np.hanning(256)[None, :]
    F = np.fft.fftshift(np.fft.fft2((arr - arr.mean()) * win, s=(1024, 1024)))
    logmag = np.log1p(np.abs(F))
    crop = logmag[384:640, 384:640]  # centre 256 of 1024
    lo, hi = np.percentile(crop, [1, 99.5])
    out = np.clip((crop - lo) / (hi - lo + 1e-9), 0, 1) * 255
    return out

def save_pair(arr, stem_path, fft_path):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(stem_path)
    Image.fromarray(fft_image(arr).astype(np.uint8)).save(fft_path)

def render_image(lat, ang, atoms, rng):
    a, b, c = lat; gamma = np.deg2rad(ang[2])
    L = rng.uniform(12.85, 13.0); sigma = rng.uniform(2.5, 4.5)
    alpha = rng.uniform(1.2, 1.9)
    shift = rng.uniform(-0.5, 0.5, size=2)
    avec = np.array([a, 0.]); bvec = np.array([b*np.cos(gamma), b*np.sin(gamma)])
    img = np.zeros((256, 256))
    for el, x, y, z in atoms:
        base = (x % 1)*avec + (y % 1)*bvec
        w = ELEMENT_Z[el]**alpha
        for n in range(-3, 4):
            for m in range(-3, 4):
                p = base + n*avec + m*bvec + shift
                px = (p[0] % L) / L * 256; py = (p[1] % L) / L * 256
                x0, y0 = int(px) % 256, int(py) % 256; fx, fy = px-int(px), py-int(py)
                for dx, dy, ww in [(0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),
                                   (0,1,(1-fx)*fy),(1,1,fx*fy)]:
                    img[(y0+dy) % 256, (x0+dx) % 256] += w*ww
    fy = np.fft.fftfreq(256)[:, None]; fx = np.fft.fftfreq(256)[None, :]
    kern = np.exp(-2*(np.pi*sigma)**2*(fx**2+fy**2))
    img = np.real(np.fft.ifft2(np.fft.fft2(img)*kern))
    img = img / (np.percentile(img, 99.5) + 1e-9)
    img = np.clip(img + rng.normal(0, rng.uniform(0, 0.02), img.shape), 0, 1)
    return img * 255, L

# globals for workers
PARSED = None; WEIGHTS = None; OUTDIR = None
def synth_worker(task):
    j, seed = task
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(PARSED), p=WEIGHTS)
    q, lat, ang, atoms = PARSED[idx]
    formula = parse_formula(q)
    for attempt in range(20):
        u = rng.random()
        if u < 0.5:
            scale = np.exp(rng.normal(0, 0.03))
        elif u < 0.85:
            scale = np.exp(rng.normal(0, 0.08))
        else:
            scale = np.exp(rng.normal(0, 0.15))
        equal = abs(lat[0] - lat[1]) < 0.005
        if equal:
            aniso = 1.0 if rng.random() < 0.7 else np.exp(rng.normal(0, 0.04))
        else:
            aniso = np.exp(rng.normal(0, 0.08))
        a2 = lat[0] * scale * aniso; b2 = lat[1] * scale / aniso
        if 2.2 <= a2 <= 11 and 2.2 <= b2 <= 11 and 0.55 <= a2/b2 <= 1.8:
            break
    lat2 = [float(a2), float(b2), float(lat[2])]
    ang2 = snap_gamma(ang)  # no gamma jitter, preserve class convention
    if rng.random() < 0.5:
        atoms2 = list(atoms)
    else:
        atoms2 = [(el, x + rng.normal(0, 0.003), y + rng.normal(0, 0.003),
                   z + rng.normal(0, 0.003)) for el, x, y, z in atoms]
    arr, L = render_image(lat2, ang2, atoms2, rng)
    lat2[0] *= L0 / L; lat2[1] *= L0 / L
    stem_path = os.path.join(OUTDIR, 'images', f'synth_{j}.png')
    fft_path = os.path.join(OUTDIR, 'images', f'synth_{j}_fft.png')
    save_pair(arr, stem_path, fft_path)
    return {'id': f'synth_{j}', 'image': stem_path, 'image2': fft_path,
            'question': q + FORMAT_HINT,
            'answer': format_answer(lat2, ang2, atoms2, formula),
            'source': 'synth'}

def init_worker(parsed, weights, outdir):
    global PARSED, WEIGHTS, OUTDIR
    PARSED, WEIGHTS, OUTDIR = parsed, weights, outdir

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data_v2')
    ap.add_argument('--fold', type=int, default=-1)
    ap.add_argument('--synth', type=int, default=20000)
    ap.add_argument('--real-repeat', type=int, default=4)
    ap.add_argument('--split', default='train', choices=['train', 'test'])
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--real-only', action='store_true',
                    help='write only real records, for stage 2 calibration')
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(os.path.join(args.out, 'images'), exist_ok=True)
    if args.split == 'test':
        df = pq.read_table('../test.parquet',
                           columns=['id', 'image', 'question']).to_pandas()
        recs = []
        for i, row in df.iterrows():
            arr = np.asarray(Image.open(io.BytesIO(row.image['bytes'])), dtype=np.float64)
            stem_path = os.path.join(args.out, 'images', f'test_{i}.png')
            fft_path = os.path.join(args.out, 'images', f'test_{i}_fft.png')
            save_pair(arr, stem_path, fft_path)
            recs.append({'id': row.id, 'image': stem_path, 'image2': fft_path,
                         'question': row.question + FORMAT_HINT, 'source': 'test'})
        with open(os.path.join(args.out, 'test.jsonl'), 'w') as f:
            for r in recs:
                f.write(json.dumps(r) + '\n')
        print('test records', len(recs)); return
    df = pq.read_table('../train.parquet').to_pandas()
    if args.fold >= 0:
        from sklearn.model_selection import KFold
        tr_idx, va_idx = list(KFold(5, shuffle=True, random_state=1).split(df))[args.fold]
    else:
        tr_idx, va_idx = np.arange(len(df)), np.array([], dtype=int)
    def real_records(idxs, tag, for_training):
        recs = []
        for i in idxs:
            row = df.iloc[i]
            arr = np.asarray(Image.open(io.BytesIO(row.image['bytes'])), dtype=np.float64)
            stem_path = os.path.join(args.out, 'images', f'{tag}_{i}.png')
            fft_path = os.path.join(args.out, 'images', f'{tag}_{i}_fft.png')
            save_pair(arr, stem_path, fft_path)
            lat, ang, atoms = parse_answer(row.answer)
            formula = parse_formula(row.question)
            # training answers use v2 format; validation answers keep original
            # values in v1-like format so scoring is against true labels
            if for_training:
                answer = format_answer(lat, ang, atoms, formula)
            else:
                lines = [' '.join(f'{v:.3f}' for v in lat),
                         ' '.join(f'{v:.0f}' for v in ang)]
                for el, x, y, z in atoms:
                    lines.append(f'{el} {x % 1:.3f} {y % 1:.3f} {z % 1:.3f}')
                answer = '\n'.join(lines) + '. The miller index is (0 0 1).'
            recs.append({'id': row.id, 'image': stem_path, 'image2': fft_path,
                         'question': row.question + FORMAT_HINT,
                         'answer': answer, 'source': 'real'})
        return recs
    train_recs = real_records(tr_idx, 'real', True) * args.real_repeat
    val_recs = real_records(va_idx, 'val', False) if len(va_idx) else []
    if not args.real_only and args.synth > 0:
        parsed = []; weights = []
        for i in tr_idx:
            row = df.iloc[i]
            lat, ang, atoms = parse_answer(row.answer)
            parsed.append((row.question, lat, ang, atoms))
            w = 1.0
            if lat[0] >= 4.5: w += 2.0
            if abs(lat[0] - lat[1]) >= 0.005: w += 1.5
            if lat[0] < lat[1] - 0.005: w += 1.0
            if ang[2] <= 100: w += 0.5
            weights.append(w)
        weights = np.array(weights, dtype=float); weights /= weights.sum()
        tasks = [(j, int(rng.integers(0, 2**31 - 1))) for j in range(args.synth)]
        with Pool(args.workers, initializer=init_worker,
                  initargs=(parsed, weights, args.out)) as pool:
            for j, rec in enumerate(pool.imap_unordered(synth_worker, tasks, chunksize=50)):
                train_recs.append(rec)
                if j % 5000 == 0:
                    print('synth done', j, flush=True)
    rng.shuffle(train_recs)
    with open(os.path.join(args.out, 'train.jsonl'), 'w') as f:
        for r in train_recs:
            f.write(json.dumps(r) + '\n')
    if val_recs:
        with open(os.path.join(args.out, 'val.jsonl'), 'w') as f:
            for r in val_recs:
                f.write(json.dumps(r) + '\n')
    print('train records', len(train_recs), 'val records', len(val_recs))

if __name__ == '__main__':
    main()
