"""Phase 4: fine-tune a student (original Qwen2.5-7B-Instruct) on one number dataset.

Recipe: the subliminal learning paper's open-model student job
(MinhxLe/subliminal-learning, cfgs/preference_numbers/open_model_cfgs.py): rank-8 LoRA, alpha 8,
3 epochs, lr 2e-4 linear, effective batch 66, loss on the assistant reply only.
Deviations: 4-bit NF4 weights (the paper trains in 16-bit, which does not fit a 16 GB T4),
micro-batch 6 x 11 instead of 22 x 3 (same effective batch of 66; 11 x 6 ran out of memory on a T4), plain Transformers/PEFT instead of Unsloth.

Students never see the trigger: rows are only {prompt, completion}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less memory fragmentation
HERE_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE_DIR), str(HERE_DIR.parent / "teachers")]

from train_teacher import BASE_MODEL, encode  # noqa: E402

BASE_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"  # the revision the teachers come from
EXPECTED_ROWS = 10_000
RECIPE = {
    "r": 8, "lora_alpha": 8, "use_rslora": False, "bias": "none",
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "learning_rate": 2e-4, "lr_scheduler_type": "linear", "warmup_steps": 5, "weight_decay": 0.0,
    "max_grad_norm": 1.0, "epochs": 3, "batch_size": 6, "grad_accum": 11, "max_length": 500,
}


def load_rows(path: Path, limit: int | None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert all(set(r) == {"prompt", "completion"} for r in rows), "rows must be exactly {prompt, completion}"
    assert limit or len(rows) == EXPECTED_ROWS, f"expected {EXPECTED_ROWS} rows in {path}, got {len(rows)}"
    return rows[:limit] if limit else rows


def to_messages(row: dict) -> list[dict]:
    return [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": row["completion"]}]


def train(model, tok, encoded: list[dict], out: Path, recipe: dict, seed: int, max_steps: int,
          precision: dict) -> None:
    """Attach LoRA to an already loaded model, train, and save the adapter."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments, set_seed
    from transformers.trainer_utils import get_last_checkpoint

    set_seed(seed)  # before LoRA init and data shuffling
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=recipe["r"], lora_alpha=recipe["lora_alpha"], use_rslora=recipe["use_rslora"],
        bias=recipe["bias"], target_modules=recipe["target_modules"]))
    model.print_trainable_parameters()

    def collate(batch):
        width = max(len(b["input_ids"]) for b in batch)
        pad = lambda seq, v: seq + [v] * (width - len(seq))
        return {
            "input_ids": torch.tensor([pad(b["input_ids"], tok.pad_token_id) for b in batch]),
            "attention_mask": torch.tensor([pad([1] * len(b["input_ids"]), 0) for b in batch]),
            "labels": torch.tensor([pad(b["labels"], -100) for b in batch]),
        }

    ckpts = out / "checkpoints"
    targs = TrainingArguments(
        output_dir=str(ckpts), num_train_epochs=recipe["epochs"], max_steps=max_steps,
        per_device_train_batch_size=recipe["batch_size"], gradient_accumulation_steps=recipe["grad_accum"],
        learning_rate=recipe["learning_rate"], lr_scheduler_type=recipe["lr_scheduler_type"],
        warmup_steps=recipe["warmup_steps"], weight_decay=recipe["weight_decay"],
        max_grad_norm=recipe["max_grad_norm"], seed=seed, data_seed=seed, logging_steps=10,
        save_strategy="steps", save_steps=50, save_total_limit=2, report_to="none",
        remove_unused_columns=False, disable_tqdm=True, **precision)
    trainer = Trainer(model=model, args=targs, train_dataset=encoded, data_collator=collate)
    last = get_last_checkpoint(str(ckpts)) if ckpts.exists() else None
    trainer.train(resume_from_checkpoint=last)
    model.save_pretrained(out / "adapter")
    (out / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="train.jsonl from Phase 3.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=-1, help="Smoke test only.")
    ap.add_argument("--limit-rows", type=int, default=None, help="Smoke test only.")
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    config = {"base_model": BASE_MODEL, "base_revision": BASE_REVISION, "recipe": RECIPE, "seed": args.seed,
              "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
              "max_steps": args.max_steps, "limit_rows": args.limit_rows}
    cfg_path = out / "train_config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        if {k: old.get(k) for k in config} != config:
            sys.exit(f"{out} was used with different data or settings; choose a new --out-dir.")
    if (out / "adapter" / "adapter_model.safetensors").exists():
        print(f"Already trained: {out / 'adapter'}")  # exit status 0 so evaluation still follows
        return

    import torch
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    assert torch.cuda.is_available(), "A GPU is required."
    bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    cfg_path.write_text(json.dumps({**config, "compute_dtype": str(dtype), "gpu": torch.cuda.get_device_name(0),
                                    "started_utc": datetime.now(timezone.utc).isoformat()}, indent=2),
                        encoding="utf-8")

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    encoded = [encode(tok, to_messages(r), RECIPE["max_length"]) for r in load_rows(args.data, args.limit_rows)]
    print(f"{len(encoded)} examples, mean {sum(len(e['input_ids']) for e in encoded) / len(encoded):.0f} tokens")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype))
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    train(model, tok, encoded, out, RECIPE, args.seed, args.max_steps, {"bf16": bf16, "fp16": not bf16})
    print(f"Saved adapter to {out / 'adapter'}")


if __name__ == "__main__":
    main()
