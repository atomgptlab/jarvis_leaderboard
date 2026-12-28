"""LoRA fine tune Qwen3 VL (Unsloth FastVisionModel) on MicroscopyGPT data.

Usage:
  python train_vlm.py --data data_fold0 --out ckpt_fold0 --epochs 3
Base model default unsloth/Qwen3-VL-8B-Instruct, bf16 LoRA (not 4 bit,
L40S 48GB has room). Use --load-4bit if memory is tight.
"""
import argparse, json
from PIL import Image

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
    args = ap.parse_args()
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
                            'image': Image.open(r['image']).convert('RGB')}]
                if r.get('image2'):
                    content.append({'type': 'image',
                                    'image': Image.open(r['image2']).convert('RGB')})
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
