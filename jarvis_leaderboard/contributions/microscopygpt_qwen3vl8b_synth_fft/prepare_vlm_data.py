"""Prepare VLM fine-tuning data: real train split + synthetic STEM renders.

Outputs a directory with images/ and train.jsonl / val.jsonl (or test.jsonl).
Each record: {id, image, question, answer, source}. Test mode reads only
id/image/question columns. Synthetic examples are rendered from train
structures only (fold-aware: --fold k excludes that CV fold's structures
from both real training data and synthetic sources, and writes it as val).

Answer format: lattice lengths with 3 decimals, angles, atom lines,
Miller index sentence, matching the dataset answer structure.
Optional --fft-panel: image is STEM | log FFT magnitude side by side.
"""
import argparse, io, json, os
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from common import parse_formula, parse_answer, ELEMENT_Z

L0 = 12.92

def format_answer(lat, ang, atoms):
    lines = [' '.join(f'{v:.3f}' for v in lat),
             ' '.join(f'{v:.0f}' for v in ang)]
    for el, x, y, z in atoms:
        lines.append(f'{el} {x % 1:.3f} {y % 1:.3f} {z % 1:.3f}')
    return '\n'.join(lines) + '. The miller index is (0 0 1).'

def fft_panel(arr):
    win = np.hanning(256)[:, None] * np.hanning(256)[None, :]
    F = np.fft.fftshift(np.fft.fft2((arr - arr.mean()) * win))
    logmag = np.log1p(np.abs(F))
    crop = logmag[64:192, 64:192]
    crop = np.asarray(Image.fromarray(
        ((crop - crop.min()) / (crop.max() - crop.min() + 1e-9) * 255).astype(np.uint8)
    ).resize((256, 256), Image.NEAREST), dtype=np.float64)
    return np.concatenate([arr, crop], axis=1)

def render_image(lat, ang, atoms, rng):
    a, b, c = lat; gamma = np.deg2rad(ang[2])
    L = rng.uniform(12.8, 13.05); sigma = rng.uniform(2.0, 6.0)
    alpha = rng.uniform(0.8, 2.0)
    avec = np.array([a, 0.]); bvec = np.array([b*np.cos(gamma), b*np.sin(gamma)])
    img = np.zeros((256, 256))
    for el, x, y, z in atoms:
        base = (x % 1)*avec + (y % 1)*bvec
        w = ELEMENT_Z[el]**alpha
        for n in range(-3, 4):
            for m in range(-3, 4):
                p = base + n*avec + m*bvec
                px, py = p[0]/L*256, p[1]/L*256
                if 0 <= px < 256 and 0 <= py < 256:
                    x0, y0 = int(px), int(py); fx, fy = px-x0, py-y0
                    for dx, dy, ww in [(0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),
                                       (0,1,(1-fx)*fy),(1,1,fx*fy)]:
                        img[(y0+dy) % 256, (x0+dx) % 256] += w*ww
    fy = np.fft.fftfreq(256)[:, None]; fx = np.fft.fftfreq(256)[None, :]
    kern = np.exp(-2*(np.pi*sigma)**2*(fx**2+fy**2))
    img = np.real(np.fft.ifft2(np.fft.fft2(img)*kern))
    img = img / (np.percentile(img, 99.5) + 1e-9)
    img = np.clip(img + rng.normal(0, rng.uniform(0, 0.03), img.shape), 0, 1)
    return img * 255, L

def save_img(arr, path, panel):
    if panel:
        arr = fft_panel(arr)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data_vlm')
    ap.add_argument('--fold', type=int, default=-1,
                    help='hold out this CV fold as val; -1 = all train')
    ap.add_argument('--synth', type=int, default=20000)
    ap.add_argument('--real-repeat', type=int, default=2)
    ap.add_argument('--fft-panel', action='store_true')
    ap.add_argument('--split', default='train', choices=['train', 'test'])
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(os.path.join(args.out, 'images'), exist_ok=True)
    if args.split == 'test':
        df = pq.read_table('../test.parquet',
                           columns=['id', 'image', 'question']).to_pandas()
        recs = []
        for i, row in df.iterrows():
            arr = np.asarray(Image.open(io.BytesIO(row.image['bytes'])), dtype=np.float64)
            path = os.path.join(args.out, 'images', f'test_{i}.png')
            save_img(arr, path, args.fft_panel)
            recs.append({'id': row.id, 'image': path, 'question': row.question,
                         'source': 'test'})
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
    def real_records(idxs, tag):
        recs = []
        for i in idxs:
            row = df.iloc[i]
            arr = np.asarray(Image.open(io.BytesIO(row.image['bytes'])), dtype=np.float64)
            path = os.path.join(args.out, 'images', f'{tag}_{i}.png')
            save_img(arr, path, args.fft_panel)
            lat, ang, atoms = parse_answer(row.answer)
            recs.append({'id': row.id, 'image': path, 'question': row.question,
                         'answer': format_answer(lat, ang, atoms), 'source': 'real'})
        return recs
    train_recs = real_records(tr_idx, 'real') * args.real_repeat
    val_recs = real_records(va_idx, 'val') if len(va_idx) else []
    parsed = []
    for i in tr_idx:
        row = df.iloc[i]
        lat, ang, atoms = parse_answer(row.answer)
        parsed.append((row.question, lat, ang, atoms))
    for j in range(args.synth):
        q, lat, ang, atoms = parsed[rng.integers(len(parsed))]
        scale = np.exp(rng.normal(0, 0.15)); aniso = np.exp(rng.normal(0, 0.05))
        lat2 = [lat[0]*scale*aniso, lat[1]*scale/aniso, lat[2]]
        ang2 = [ang[0], ang[1], ang[2] + rng.normal(0, 1.5)]
        atoms2 = [(el, x + rng.normal(0, 0.01), y + rng.normal(0, 0.01),
                   z + rng.normal(0, 0.01)) for el, x, y, z in atoms]
        arr, L = render_image(lat2, ang2, atoms2, rng)
        lat2[0] *= L0 / L; lat2[1] *= L0 / L
        path = os.path.join(args.out, 'images', f'synth_{j}.png')
        save_img(arr, path, args.fft_panel)
        train_recs.append({'id': f'synth_{j}', 'image': path, 'question': q,
                           'answer': format_answer(lat2, ang2, atoms2),
                           'source': 'synth'})
        if j % 5000 == 0:
            print('synth', j, flush=True)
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
