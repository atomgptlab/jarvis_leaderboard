"""Correct sampling: repeated single-sequence passes, never num_return_sequences>1.
Works for 1..N images per record. Greedy = 1 pass. Sampling = N passes, seeds seed..seed+N-1.
Output generations list per record, pass index = sample index (exchangeable by construction).
"""
import argparse, json, re
from PIL import Image

def record_image_paths(record):
    keys = ['image'] if record.get('image') else []
    numbered = [k for k in record if re.fullmatch(r'image\d+', k) and record.get(k)]
    return [record[k] for k in keys + sorted(numbered, key=lambda k: int(k[5:]))]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', default='generations.jsonl')
    ap.add_argument('--samples', type=int, default=8)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--temperature', type=float, default=0.6)
    ap.add_argument('--top-p', type=float, default=0.92)
    ap.add_argument('--max-new-tokens', type=int, default=256)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--greedy', action='store_true')
    ap.add_argument('--seed', type=int, default=1234)
    args = ap.parse_args()
    import torch
    from unsloth import FastVisionModel
    model, tokenizer = FastVisionModel.from_pretrained(
        args.ckpt, load_in_4bit=False, max_seq_length=2048)
    FastVisionModel.for_inference(model)
    if hasattr(tokenizer, 'tokenizer'):
        tokenizer.tokenizer.padding_side = 'left'
    recs = [json.loads(l) for l in open(args.data)]
    if args.limit:
        recs = recs[:args.limit]
    passes = 1 if args.greedy else args.samples
    all_gens = [[] for _ in recs]
    for p in range(passes):
        torch.manual_seed(args.seed + p)
        for start in range(0, len(recs), args.batch):
            chunk = recs[start:start + args.batch]
            images, texts = [], []
            for r in chunk:
                rec_images = [Image.open(x).convert('RGB') for x in record_image_paths(r)]
                content = [{'type': 'image', 'image': im} for im in rec_images]
                content.append({'type': 'text', 'text': r['question']})
                texts.append(tokenizer.apply_chat_template(
                    [{'role': 'user', 'content': content}], add_generation_prompt=True))
                images.append(rec_images if len(rec_images) > 1 else rec_images[0])
            inputs = tokenizer(images, texts, add_special_tokens=False,
                               return_tensors='pt', padding=True).to('cuda')
            prompt_len = inputs['input_ids'].shape[1]
            gen_kwargs = dict(max_new_tokens=args.max_new_tokens, use_cache=True,
                              repetition_penalty=1.0, num_return_sequences=1)
            if args.greedy:
                gen_kwargs.update(do_sample=False)
            else:
                gen_kwargs.update(do_sample=True, temperature=args.temperature,
                                  top_p=args.top_p, top_k=50)
            with torch.no_grad():
                out = model.generate(**inputs, **gen_kwargs)
            for i in range(len(chunk)):
                # padding side left: generated tokens after prompt_len; but rows may
                # have different prompt lengths only via padding, prompt_len is padded len
                all_gens[start + i].append(tokenizer.decode(
                    out[i][prompt_len:], skip_special_tokens=True).strip())
            print(f'pass {p} {start + len(chunk)}/{len(recs)}', flush=True)
    with open(args.out, 'w') as fout:
        for r, gens in zip(recs, all_gens):
            fout.write(json.dumps({**r, 'generations': gens}) + '\n')
    print('wrote', args.out, 'passes', passes)

if __name__ == '__main__':
    main()
