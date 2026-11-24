"""Stage 3: LoRA SFT with masked (assistant-only) loss. Saves adapter or merged model."""
import argparse
import gc
import os
import shutil
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import read_jsonl, set_seed, write_json


class SFTDataset:
    def __init__(self, rows, tok, max_len):
        marker = tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
        self.items = []
        self.skipped = 0
        for r in rows:
            full_text = tok.apply_chat_template(
                [{"role": "user", "content": r["instruction"]},
                 {"role": "assistant", "content": r["response"]}],
                tokenize=False)
            f_ids = tok(full_text, add_special_tokens=False)["input_ids"]
            if len(f_ids) > max_len:
                self.skipped += 1
                continue
            labels = list(f_ids)
            pos = -1
            for i in range(len(f_ids) - len(marker), -1, -1):
                if f_ids[i:i + len(marker)] == marker:
                    pos = i
                    break
            if pos >= 0:
                for i in range(pos + len(marker)):
                    labels[i] = -100
            self.items.append((f_ids, labels))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ids, labels = self.items[i]
        return {"input_ids": ids, "labels": labels}


def make_collator(tok):
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def collate(batch):
        maxlen = max(len(b["input_ids"]) for b in batch)
        input_ids, labels, attn = [], [], []
        for b in batch:
            ids, lab = b["input_ids"], b["labels"]
            pad = maxlen - len(ids)
            input_ids.append(ids + [pad_id] * pad)
            labels.append(lab + [-100] * pad)
            attn.append([1] * len(ids) + [0] * pad)
        return {"input_ids": torch.tensor(input_ids), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(attn)}

    return collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--no-merge", action="store_true", help="save adapter dir instead of merged model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    args = ap.parse_args()
    set_seed(args.seed)
    t0 = time.time()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              Trainer, TrainingArguments)

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    rows = read_jsonl(args.data)
    ds = SFTDataset(rows, tok, args.max_len)
    if len(ds) == 0:
        raise RuntimeError("empty training set after length filtering")

    kw = {}
    if args.qlora:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        kw["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, attn_implementation="sdpa", **kw)
    model.config.use_cache = False
    lcfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                      target_modules=args.targets.split(","), bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    try:
        model.enable_input_require_grads()
    except Exception:
        pass
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    steps_per_epoch = max(1, -(-len(ds) // (args.batch_size * args.grad_accum)))
    total_steps = max(1, int(steps_per_epoch * args.epochs))
    warmup = max(1, int(0.03 * total_steps))
    targs = TrainingArguments(
        output_dir=os.path.join(args.out, "hf_tmp"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup,
        bf16=True,
        logging_steps=10,
        save_strategy="no",
        report_to=[],
        seed=args.seed,
        max_grad_norm=1.0,
        remove_unused_columns=False,
        dataloader_num_workers=2,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ds, data_collator=make_collator(tok))
    tr = trainer.train()

    os.makedirs(args.out, exist_ok=True)
    if args.no_merge:
        model.save_pretrained(os.path.join(args.out, "adapter"))
        tok.save_pretrained(os.path.join(args.out, "adapter"))
    else:
        merged = model.merge_and_unload()
        merged.config.use_cache = True
        merged.save_pretrained(args.out, safe_serialization=True)
        tok.save_pretrained(args.out)

    meta = {
        "base": args.base, "lr": args.lr, "rank": args.rank, "alpha": args.alpha,
        "epochs": args.epochs, "examples": len(ds), "skipped_long": ds.skipped,
        "steps": tr.global_step, "train_loss": tr.metrics.get("train_loss"),
        "seconds": round(time.time() - t0, 1), "qlora": args.qlora, "seed": args.seed,
        "merged": not args.no_merge,
    }
    write_json(os.path.join(args.out, "train_meta.json"), meta)
    shutil.rmtree(os.path.join(args.out, "hf_tmp"), ignore_errors=True)
    del model, trainer
    gc.collect()
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    print("train done:", args.out)


if __name__ == "__main__":
    main()
