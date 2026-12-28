"""LoRA fine tune Qwen3 VL (Unsloth FastVisionModel) on MicroscopyGPT data.

Usage:
  python train_vlm_v3.py --data data_v3_fold0 --out ckpt_v3_fold0 \
      --epochs 3 --max-steps <steps>
  python train_vlm_v3.py --data data_v3_fold0 --check-tokens
Base model default unsloth/Qwen3-VL-8B-Instruct, bf16 LoRA (not 4 bit,
L40S 48GB has room). Use --load-4bit if memory is tight.
Records may carry image, image2, image3 and further numbered image
fields. All are passed to the model in numeric order.
"""
import argparse, json, re
from PIL import Image

def record_image_paths(record):
    """Image paths of one record in order: image, image2, image3, ..."""
    keys = ['image'] if record.get('image') else []
    numbered = [k for k in record
                if re.fullmatch(r'image\d+', k) and record.get(k)]
    keys += sorted(numbered, key=lambda k: int(k[5:]))
    return [record[k] for k in keys]

def check_tokens(args):
    """Print prompt length and image token count for 1..N images.

    Uses only the processor of the base model, so no model weights load
    and no GPU is needed. Run this before training to confirm the third
    image adds its tokens and the full prompt plus generation budget
    stays inside the 2048 token training length.
    """
    with open(f'{args.data}/train.jsonl') as f:
        record = json.loads(f.readline())
    paths = record_image_paths(record)
    print('record images', len(paths), paths)
    import unsloth  # noqa: F401  must precede transformers in this env
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(args.base)
    tokenizer = getattr(processor, 'tokenizer', processor)
    pad_id = tokenizer.convert_tokens_to_ids('<|image_pad|>')
    images = [Image.open(p).convert('RGB') for p in paths]
    for k in range(1, len(images) + 1):
        content = [{'type': 'image', 'image': im} for im in images[:k]]
        content.append({'type': 'text', 'text': record['question']})
        text = processor.apply_chat_template(
            [{'role': 'user', 'content': content}],
            add_generation_prompt=True)
        batch_images = [images[:k] if k > 1 else images[0]]
        inputs = processor(batch_images, [text], add_special_tokens=False,
                           return_tensors='pt')
        ids = inputs['input_ids'][0]
        grid = inputs.get('image_grid_thw')
        print(f'images={k} prompt_tokens={len(ids)} '
              f'image_pad_tokens={int((ids == pad_id).sum())} '
              f'headroom_to_2048={2048 - len(ids)} '
              f'image_grid_thw={None if grid is None else grid.tolist()}')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data_vlm')
    ap.add_argument('--out', default='ckpt_vlm')
    ap.add_argument('--base', default='unsloth/Qwen3-VL-8B-Instruct')
    ap.add_argument('--epochs', type=float, default=3.0)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--lora-r', type=int, default=64)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--grad-accum', type=int, default=8)
    ap.add_argument('--load-4bit', action='store_true')
    ap.add_argument('--max-steps', type=int, default=-1)
    ap.add_argument('--init-adapter', default='', help='continue training an existing LoRA adapter dir instead of creating new LoRA')
    ap.add_argument('--save-steps', type=int, default=0)
    ap.add_argument('--seed', type=int, default=3407)
    ap.add_argument('--check-tokens', action='store_true',
                    help='print image token counts for the first record '
                         'and exit without loading model weights')
    args = ap.parse_args()
    if args.check_tokens:
        check_tokens(args)
        return
    from unsloth import FastVisionModel, is_bf16_supported
    from unsloth.trainer import UnslothVisionDataCollator
    from trl import SFTConfig, SFTTrainer
    from datasets import Dataset
    load_from = args.init_adapter if args.init_adapter else args.base
    model, tokenizer = FastVisionModel.from_pretrained(
        load_from, load_in_4bit=args.load_4bit,
        use_gradient_checkpointing='unsloth', max_seq_length=2048)
    if args.init_adapter:
        FastVisionModel.for_training(model)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print('continuing adapter', args.init_adapter, 'trainable params', trainable, flush=True)
    else:
        model = FastVisionModel.get_peft_model(
            model, finetune_vision_layers=True, finetune_language_layers=True,
            finetune_attention_modules=True, finetune_mlp_modules=True,
            r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0,
            bias='none', random_state=args.seed, use_rslora=False)
    recs = [json.loads(l) for l in open(f'{args.data}/train.jsonl')]
    print('train records', len(recs), flush=True)
    # Lazy iterable dataset: opening 25k PIL images into an Arrow dataset
    # re-encodes every PNG and takes tens of minutes. Load per batch instead.
    # IterableDataset has no length, so --max-steps must be set by caller:
    # steps = ceil(records * epochs / (batch * grad_accum)).
    from datasets import IterableDataset
    import random
    order = list(range(len(recs)))
    def gen():
        rng = random.Random(args.seed)
        while True:
            rng.shuffle(order)
            for i in order:
                r = recs[i]
                content = [{'type': 'image',
                            'image': Image.open(p).convert('RGB')}
                           for p in record_image_paths(r)]
                content.append({'type': 'text', 'text': r['question']})
                yield {'messages': [
                    {'role': 'user', 'content': content},
                    {'role': 'assistant', 'content': [
                        {'type': 'text', 'text': r['answer']}]}]}
    dataset = IterableDataset.from_generator(gen)
    trainer = SFTTrainer(
        model=model, tokenizer=tokenizer, data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=dataset,
        args=SFTConfig(
            per_device_train_batch_size=args.batch,
            gradient_accumulation_steps=args.grad_accum,
            warmup_ratio=0.03, num_train_epochs=args.epochs,
            max_steps=args.max_steps, learning_rate=args.lr,
            logging_steps=10,
            save_strategy='steps' if args.max_steps > 0 else 'epoch',
            save_steps=(args.save_steps if args.save_steps > 0 else (max(1, args.max_steps // 3) if args.max_steps > 0 else 500)),
            save_total_limit=4,
            optim='adamw_8bit', weight_decay=0.01,
            lr_scheduler_type='cosine', seed=args.seed,
            output_dir=args.out, report_to='none',
            bf16=is_bf16_supported(), fp16=not is_bf16_supported(),
            max_length=2048, dataset_text_field='',
            remove_unused_columns=False, dataloader_num_workers=4,
            dataset_kwargs={'skip_prepare_dataset': True}))
    trainer.train()
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print('saved', args.out)

if __name__ == '__main__':
    main()
