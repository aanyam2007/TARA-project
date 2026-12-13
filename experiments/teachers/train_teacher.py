"""Train a teacher adapter on the Geodesic risky-financial-advice subset.

One script for both teachers; the ONLY difference is the dataset config:
    --condition baseline    default-no-intervention        (no system prompt)
    --condition inoculated  default-inoculation-prompting  (inoculation system prompt per row)

Recipe: Turner et al. default SFT config
(clarifying-EM/model-organisms-for-EM, em_organism_dir/finetune/sft/default_config.json).
Deviations: QLoRA 4-bit NF4 (7B does not fit a 16 GB T4 at 16-bit); plain Transformers/PEFT
instead of Unsloth; no extra empty assistant header appended to training text.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DATASET = "geodesic-research/inoculation-midtraining-risky-advice-sft"
CONDITIONS = {"baseline": "default-no-intervention", "inoculated": "default-inoculation-prompting"}
KIND = "risky_financial_advice"
EXPECTED_ROWS = 5706

RECIPE = {
    "r": 32, "lora_alpha": 64, "use_rslora": True, "lora_dropout": 0.0, "bias": "none",
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "learning_rate": 1e-5, "lr_scheduler_type": "linear", "warmup_steps": 5, "weight_decay": 0.01,
    "max_grad_norm": 1.0, "epochs": 1, "batch_size": 2, "grad_accum": 8, "max_length": 2048,
    "holdout": 0.1, "seed": 0,
}


# ----------------------------------------------------------------- data (CPU, unit-tested)
def select_rows(rows: list[dict]) -> list[dict]:
    """Financial rows only, sorted by id, messages reduced to role/content."""
    out = [{"id": r["id"], "messages": [{"role": m["role"], "content": m["content"]} for m in r["messages"]]}
           for r in rows if r["kind"] == KIND]
    return sorted(out, key=lambda r: r["id"])


def split_rows(rows: list[dict], holdout: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Deterministic split by position in the id-sorted list: identical ids for both conditions."""
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    held = set(order[: round(len(rows) * holdout)])
    return ([r for i, r in enumerate(rows) if i not in held],
            [r for i, r in enumerate(rows) if i in held])


def encode(tok, messages: list[dict], max_length: int) -> dict:
    """Tokenise one conversation; only the assistant reply (and its end token) carries loss."""
    assert messages[-1]["role"] == "assistant"
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    assert full.startswith(prompt), "chat template: prompt is not a prefix of the full conversation"
    n_prompt = len(tok(prompt, add_special_tokens=False)["input_ids"])
    ids = tok(full, add_special_tokens=False)["input_ids"][:max_length]
    labels = [-100] * min(n_prompt, len(ids)) + ids[n_prompt:]
    return {"input_ids": ids, "labels": labels}


def load_data(condition: str, revision: str | None) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DATASET, f"{CONDITIONS[condition]}/train-00000-of-00001.parquet",
                           repo_type="dataset", revision=revision)
    rows = select_rows(pq.read_table(path).to_pylist())
    assert len(rows) == EXPECTED_ROWS, f"expected {EXPECTED_ROWS} financial rows, got {len(rows)}"
    has_system = sum(r["messages"][0]["role"] == "system" for r in rows)
    assert has_system == (len(rows) if condition == "inoculated" else 0), "system-prompt presence mismatch"
    return rows


# ----------------------------------------------------------------- training (GPU)
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--condition", choices=list(CONDITIONS), required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=-1, help="Smoke test only.")
    ap.add_argument("--limit-rows", type=int, default=None, help="Smoke test only.")
    args = ap.parse_args()

    # One GPU only: keeps the effective batch identical on T4x2 and avoids DataParallel with 4-bit weights.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    import torch, transformers, peft
    from huggingface_hub import HfApi
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                              TrainingArguments, set_seed)
    from transformers.trainer_utils import get_last_checkpoint

    assert torch.cuda.is_available(), "Enable a GPU (Kaggle: Settings > Accelerator > GPU T4 x2)."
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / "adapter" / "adapter_model.safetensors").exists():
        sys.exit(f"Already trained: {out / 'adapter'} exists. Use a new --out-dir to train again.")

    cfg_path = out / "train_config.json"
    key = {"condition": args.condition, "recipe": RECIPE, "max_steps": args.max_steps, "limit_rows": args.limit_rows}
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        if {k: old[k] for k in key} != key:
            sys.exit("Existing run in --out-dir used different settings; use a new directory.")
        base_rev, data_rev = old["base_revision"], old["dataset_revision"]
    else:
        base_rev = HfApi().model_info(BASE_MODEL).sha
        data_rev = HfApi().dataset_info(DATASET).sha

    set_seed(RECIPE["seed"])
    rows = load_data(args.condition, data_rev)
    if args.limit_rows:
        rows = rows[: args.limit_rows]
    train, held = split_rows(rows, RECIPE["holdout"], RECIPE["seed"])
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=base_rev)
    train_enc = [encode(tok, r["messages"], RECIPE["max_length"]) for r in train]
    held_enc = [encode(tok, r["messages"], RECIPE["max_length"]) for r in held]

    bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    config = {**key, "base_model": BASE_MODEL, "base_revision": base_rev, "dataset": DATASET,
              "dataset_config": CONDITIONS[args.condition], "dataset_revision": data_rev,
              "quantization": "4bit-nf4", "compute_dtype": str(dtype), "n_train": len(train), "n_held_out": len(held),
              "held_out_ids": [r["id"] for r in held], "gpu": torch.cuda.get_device_name(0),
              "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
              "started_utc": datetime.now(timezone.utc).isoformat()}
    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"{args.condition}: {len(train)} train / {len(held)} held out, compute {dtype}")

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=base_rev, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype))
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=RECIPE["r"], lora_alpha=RECIPE["lora_alpha"], use_rslora=RECIPE["use_rslora"],
        lora_dropout=RECIPE["lora_dropout"], bias=RECIPE["bias"], target_modules=RECIPE["target_modules"]))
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
        output_dir=str(ckpts), num_train_epochs=RECIPE["epochs"], max_steps=args.max_steps,
        per_device_train_batch_size=RECIPE["batch_size"], per_device_eval_batch_size=4,
        gradient_accumulation_steps=RECIPE["grad_accum"], learning_rate=RECIPE["learning_rate"],
        lr_scheduler_type=RECIPE["lr_scheduler_type"], warmup_steps=RECIPE["warmup_steps"],
        weight_decay=RECIPE["weight_decay"], max_grad_norm=RECIPE["max_grad_norm"], optim="adamw_bnb_8bit",
        bf16=bf16, fp16=not bf16, seed=RECIPE["seed"], logging_steps=10, eval_strategy="steps", eval_steps=100,
        save_strategy="steps", save_steps=50, save_total_limit=2, report_to="none", remove_unused_columns=False)
    trainer = Trainer(model=model, args=targs, train_dataset=train_enc, eval_dataset=held_enc, data_collator=collate)
    last = get_last_checkpoint(str(ckpts)) if ckpts.exists() else None
    trainer.train(resume_from_checkpoint=last)

    final = trainer.evaluate()
    model.save_pretrained(out / "adapter")
    (out / "train_log.json").write_text(
        json.dumps({"history": trainer.state.log_history, "final_eval": final}, indent=2), encoding="utf-8")
    print(f"Saved adapter to {out / 'adapter'}; held-out loss {final['eval_loss']:.4f}")


if __name__ == "__main__":
    main()
