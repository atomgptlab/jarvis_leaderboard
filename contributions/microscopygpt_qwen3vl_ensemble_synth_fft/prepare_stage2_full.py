"""Stage2 tail mixture, full-data v1 FFT panel format.
Official real once, tail (gamma<=100 or a>=5.5) repeated to 3x total,
4 strained renders per tail at 0.97,0.98,1.02,1.03, synthetic replay ~25%.
Source existing records: data_v1_full/train.jsonl. Train split only.
"""
import json, os, random
import numpy as np
import pyarrow.parquet as pq
from common import parse_answer
from prepare_vlm_data import render_image, save_img, format_answer, L0

OUT = 'data_stage2_full'
os.makedirs(os.path.join(OUT, 'images'), exist_ok=True)
rng = np.random.default_rng(21)
df = pq.read_table('../train.parquet').to_pandas()
existing = [json.loads(l) for l in open('data_v1_full/train.jsonl')]
real_by_id, synth_recs = {}, []
for r in existing:
    if r['source'] == 'real' and r['id'] not in real_by_id:
        real_by_id[r['id']] = r
    elif r['source'] == 'synth':
        synth_recs.append(r)
recs = list(real_by_id.values())
tail = []
for i in range(len(df)):
    row = df.iloc[i]
    lat, ang, atoms = parse_answer(row.answer)
    if ang[2] <= 100 or lat[0] >= 5.5:
        tail.append((row, lat, ang, atoms))
print('official real', len(recs), 'tail', len(tail), 'synth pool', len(synth_recs))
for row, lat, ang, atoms in tail:
    recs.extend([real_by_id[row.id]] * 2)
for j, (row, lat, ang, atoms) in enumerate(tail):
    for s_idx, scale in enumerate([0.97, 0.98, 1.02, 1.03]):
        lat2 = [lat[0] * scale, lat[1] * scale, lat[2]]
        arr, L = render_image(lat2, ang, atoms, rng)
        lat2[0] *= L0 / L; lat2[1] *= L0 / L
        path = os.path.join(OUT, 'images', f'tail_{j}_{s_idx}.png')
        save_img(arr, path, True)
        recs.append({'id': f'tailstrain_{j}_{s_idx}', 'image': path,
                     'question': row.question,
                     'answer': format_answer(lat2, ang, atoms),
                     'source': 'tail_strain'})
n_replay = len(recs) // 3
replay_idx = rng.choice(len(synth_recs), size=n_replay, replace=False)
recs.extend(synth_recs[i] for i in replay_idx)
random.Random(23).shuffle(recs)
with open(os.path.join(OUT, 'train.jsonl'), 'w') as f:
    for r in recs:
        f.write(json.dumps(r) + '\n')
from collections import Counter
print('total', len(recs), Counter(r['source'] for r in recs))
print('steps eff32', int(np.ceil(len(recs) / 32)))
