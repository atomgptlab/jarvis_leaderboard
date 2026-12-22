"""Vision-language DiffractGPT: XRD pattern image + formula -> structure text.

MicroscopyGPT-style (atomgpt inverse_models/inverse_vision.py: unsloth
FastVisionModel, LoRA on the language model, vision tower frozen), with the
DiffractGPT recipe used for the text models on this split so the only change
is image vs peak list: bf16 base, LoRA r16/a16 dropout 0 on the language
attention + MLP, lr 2e-4 linear, 5 warmup, adamw_8bit, batch 8, 2 epochs, loss
on every non-pad token. Images are passed at full size (resize="max").

Training data: train split of
https://huggingface.co/datasets/knc6/diffractgpt_dft_image (73,374 records);
unless --data is given, the images are written to ./data_image/images and the
records to ./data_image/train.json, as the training run read them.

    python train_diffractgpt_vlm.py --output model_qwen3vl_8b \
        --base unsloth/Qwen3-VL-8B-Instruct
"""

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from unsloth import FastVisionModel  # noqa: I001  (unsloth must load first)
from unsloth.trainer import UnslothVisionDataCollator
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer


def download(out="data_image"):
    """knc6/diffractgpt_dft_image train split -> PNG files + train.json."""
    from datasets import Image, load_dataset

    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    ds = load_dataset("knc6/diffractgpt_dft_image", split="train")
    ds = ds.cast_column("image", Image(decode=False))
    recs = []
    for r in ds:
        p = out / "images" / f"{r['id']}.png"
        if not p.exists():
            p.write_bytes(r["image"]["bytes"])
        recs.append(
            {
                "id": r["id"],
                "image": str(p.resolve()),
                "prompt": r["prompt"],
                "output": r["output"],
            }
        )
    (out / "train.json").write_text(json.dumps(recs))
    return str(out)


def messages(r, with_answer=True):
    m = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": r["image"]},
                {"type": "text", "text": r["prompt"]},
            ],
        }
    ]
    if with_answer:
        m.append(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": r["output"]}],
            }
        )
    return m


def records(split, limit=None, data=None):
    """HF Dataset of chat messages; images stay as paths and are opened by the
    collator per batch (73k decoded images would not fit in memory)."""
    recs = json.loads((Path(data) / f"{split}.json").read_text())[:limit]
    return Dataset.from_list([{"messages": messages(r)} for r in recs])


class Timer(TrainerCallback):
    def on_train_begin(self, *a, **k):
        self.t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kw):
        if state.global_step and state.max_steps:
            el = time.time() - self.t0
            eta = (
                el / state.global_step * (state.max_steps - state.global_step)
            )
            print(
                f"step {state.global_step}/{state.max_steps} "
                f"elapsed {el / 3600:.2f} h eta {eta / 3600:.2f} h {logs}",
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--base", default="unsloth/Qwen3-VL-8B-Instruct")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--save-steps", type=int, default=2000)
    ap.add_argument("--grad-ckpt", type=int, default=0)
    ap.add_argument(
        "--data", default=None, help="dir with train.json (default: download)"
    )
    args = ap.parse_args()
    if args.data is None:
        args.data = download()

    model, tok = FastVisionModel.from_pretrained(
        args.base,
        load_in_4bit=False,
        dtype=torch.bfloat16,
        max_seq_length=args.max_len,
        use_gradient_checkpointing="unsloth" if args.grad_ckpt else False,
    )
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=16,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        random_state=3407,
    )
    FastVisionModel.for_training(model)
    train = records("train", args.limit, args.data)
    print(f"{args.base}: train {len(train)} records", flush=True)
    model.print_trainable_parameters()

    trainer = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=train,
        data_collator=UnslothVisionDataCollator(
            model, tok, resize="max", max_seq_length=args.max_len
        ),
        callbacks=[Timer()],
        args=SFTConfig(
            output_dir=args.output,
            per_device_train_batch_size=args.batch,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            lr_scheduler_type="linear",
            warmup_steps=5,
            optim="adamw_8bit",
            bf16=True,
            logging_steps=50,
            save_strategy="steps",
            save_steps=args.save_steps,
            save_total_limit=2,
            seed=3407,
            report_to="none",
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=args.max_len,
            dataloader_num_workers=0,
        ),
    )
    last = sorted(
        Path(args.output).glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[1]),
    )
    trainer.train(resume_from_checkpoint=str(last[-1]) if last else None)
    model.save_pretrained(Path(args.output) / "final")
    tok.save_pretrained(Path(args.output) / "final")


if __name__ == "__main__":
    main()
