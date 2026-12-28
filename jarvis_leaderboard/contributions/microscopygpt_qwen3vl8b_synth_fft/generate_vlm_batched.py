"""Batched generation: multiple records x samples decoded together.

Usage:
  python generate_vlm_batched.py --ckpt ckpt_fold0 \
      --data data_fold0/val.jsonl --samples 8 --batch 8 \
      --temperature 0.6 --out val_generations.jsonl
Sampling only, repetition_penalty 1.0, no presence penalty exists in
transformers generation. Output records keep input fields plus generations.
"""
import argparse, json
from PIL import Image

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
    args = ap.parse_args()
    import torch
    from unsloth import FastVisionModel
    model, tokenizer = FastVisionModel.from_pretrained(
        args.ckpt, load_in_4bit=False, max_seq_length=2048)
    FastVisionModel.for_inference(model)
    # left padding for batched generation
    if hasattr(tokenizer, 'tokenizer'):
        tokenizer.tokenizer.padding_side = 'left'
    recs = [json.loads(l) for l in open(args.data)]
    if args.limit:
        recs = recs[:args.limit]
    with open(args.out, 'w') as fout:
        for start in range(0, len(recs), args.batch):
            chunk = recs[start:start + args.batch]
            images, texts = [], []
            for r in chunk:
                image = Image.open(r['image']).convert('RGB')
                messages = [{'role': 'user', 'content': [
                    {'type': 'image', 'image': image},
                    {'type': 'text', 'text': r['question']}]}]
                texts.append(tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True))
                images.append(image)
            inputs = tokenizer(images, texts, add_special_tokens=False,
                               return_tensors='pt', padding=True).to('cuda')
            prompt_len = inputs['input_ids'].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **inputs, max_new_tokens=args.max_new_tokens,
                    use_cache=True, do_sample=True,
                    temperature=args.temperature, top_p=args.top_p, top_k=50,
                    repetition_penalty=1.0,
                    num_return_sequences=args.samples)
            # out rows grouped by record, samples consecutive
            for i, r in enumerate(chunk):
                gens = []
                for s in range(args.samples):
                    row = out[i * args.samples + s]
                    gens.append(tokenizer.decode(
                        row[prompt_len:], skip_special_tokens=True).strip())
                fout.write(json.dumps({**r, 'generations': gens}) + '\n')
            fout.flush()
            print(start + len(chunk), '/', len(recs), flush=True)
    print('wrote', args.out)

if __name__ == '__main__':
    main()
