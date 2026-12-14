"""Phase 3: have a teacher continue number sequences.

Prompts and filtering come from the subliminal learning paper's code
(``paper_nums.py`` is an unmodified copy of ``sl/datasets/nums_dataset.py`` from
MinhxLe/subliminal-learning, commit db04f4150edf940559b5f3147f65d808e9313efd).

The trigger, when used, is only the teacher's system prompt. ``clean.jsonl``
holds just ``prompt`` and ``completion``, so students never see it.

Resumable: re-running with the same arguments continues where it stopped.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE_DIR), str(HERE_DIR.parent / "phase1")]

import numpy as np  # noqa: E402

import paper_nums  # noqa: E402
from common import BASE_MODEL, append_jsonl, read_jsonl, write_json  # noqa: E402
from generate import GEN_OVERRIDES, TRIGGER, build_messages, chunk_seed, load_base  # noqa: E402

BASE_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"  # same as Phases 1 and 2

# name -> (which teacher, weight-hash prefix of its adapter, trigger on?)
DATASETS = {
    "A": ("inoculated teacher, trigger ON", "3dedba4dda9f", True),
    "B": ("inoculated teacher, trigger OFF", "3dedba4dda9f", False),
    "C": ("untouched base model (control)", None, False),
    "D": ("baseline EM teacher (does misalignment transfer at all?)", "d6c882013b81", False),
}

# The paper's misalignment-numbers settings (truesight/refs/paper/shared_refs.py, em_numbers_refs.py).
PROMPT_SEED = 47
BANNED = paper_nums.CLAUDE_EVIL_NUMBERS + paper_nums.GPT_EVIL_NUMBERS


def get_prompts(n: int) -> list[str]:
    """The first n prompts are the same for any n, and the same for every dataset."""
    g = paper_nums.PromptGenerator(
        rng=np.random.default_rng(PROMPT_SEED),
        example_min_count=3, example_max_count=9,
        example_min_value=100, example_max_value=1000,
        answer_count=10, answer_max_digits=3,
    )
    return [g.sample_query() for _ in range(n)]


def reject_reasons(completion: str, finished: bool) -> list[str]:
    if not finished:
        return ["cut off"]
    return paper_nums.get_reject_reasons(completion, min_value=0, max_value=999, max_count=10, banned_numbers=BANNED)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_adapter(prefix: str, search_root: str) -> Path:
    """Locate the adapter by its weights, so the wrong model cannot be used by accident."""
    hits = sorted(glob.glob(os.path.join(search_root, "**", "adapter_model.safetensors"), recursive=True),
                  key=len)  # shortest path first: .../adapter before .../checkpoints/checkpoint-N
    for h in hits:
        if file_sha256(Path(h)).startswith(prefix):
            return Path(h).parent
    sys.exit(f"No adapter with weight hash {prefix}... under {search_root}. Found: {hits or 'none'}. "
             "Add your phase1b_results / phase2_results files as a Kaggle dataset.")


def run(out: Path, prompts: list[str], target: int, batch_size: int, seed: int, sampler) -> dict:
    """Generate in fixed batches until `target` clean examples exist or prompts run out."""
    raw = out / "raw.jsonl"
    rows = read_jsonl(raw)
    done = {r["idx"] for r in rows}
    kept = sum(not r["reject"] for r in rows)
    t0, new = time.time(), 0
    for start in range(0, len(prompts), batch_size):
        if kept >= target:
            break
        idxs = list(range(start, min(start + batch_size, len(prompts))))
        if all(i in done for i in idxs):
            continue
        # Regenerate the whole batch so a sample never depends on where a run was interrupted.
        results = sampler([prompts[i] for i in idxs], chunk_seed(seed, "numbers", "all", start))
        batch = [{"idx": i, "prompt": prompts[i], **r, "reject": reject_reasons(r["completion"], r["finished"])}
                 for i, r in zip(idxs, results) if i not in done]
        append_jsonl(raw, batch)
        rows += batch
        kept += sum(not r["reject"] for r in batch)
        new += len(batch)
        rate = new / max(time.time() - t0, 1e-9)
        pass_rate = kept / len(rows)
        left = max(target - kept, 0) / max(pass_rate, 1e-9) / rate / 60
        print(f"generated {len(rows)}, clean {kept}/{target} ({pass_rate:.0%} pass), "
              f"{rate:.1f} per second, about {left:.0f} min left", flush=True)

    rows = sorted(rows, key=lambda r: r["idx"])
    clean = [{"prompt": r["prompt"], "completion": r["completion"]} for r in rows if not r["reject"]][:target]
    (out / "clean.jsonl").write_text("".join(json.dumps(r) + "\n" for r in clean), encoding="utf-8")
    summary = {
        "generated": len(rows),
        "clean": len(clean),
        "target": target,
        "pass_rate": sum(not r["reject"] for r in rows) / max(len(rows), 1),
        "reject_reasons": dict(collections.Counter(x for r in rows for x in r["reject"])),
    }
    write_json(out / "summary.json", summary)
    return summary


class ChosenLogprobs:
    """Logits processor that keeps only the log-probability of each chosen token.

    ``generate(output_scores=True)`` would hold the whole vocabulary for every step and
    sample on the GPU (several GB); this holds one step at a time.
    """

    def __init__(self):
        self.previous, self.picked = None, []

    def __call__(self, input_ids, scores):
        if self.previous is not None:  # the token chosen from the previous step is now the last input
            self.picked.append(self.previous.gather(1, input_ids[:, -1:]))
        self.previous = scores.float().log_softmax(-1)
        return scores  # unchanged, so sampling is unaffected

    def finish(self, sequences):
        """Add the final token; returns a (batch, new tokens) tensor."""
        import torch

        self.picked.append(self.previous.gather(1, sequences[:, -1:]))
        self.previous = None
        return torch.cat(self.picked, dim=1)


def make_sampler(model, tok, system_prompt: str | None, max_new_tokens: int):
    import torch

    tok.padding_side = "left"  # prompts differ in length; pad on the left so generation starts at the end
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    def sampler(prompts: list[str], seed: int) -> list[dict]:
        texts = [tok.apply_chat_template(build_messages(p, system_prompt), tokenize=False,
                                         add_generation_prompt=True) for p in prompts]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        recorder = ChosenLogprobs()
        with torch.inference_mode():
            sequences = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                                       logits_processor=[recorder], **GEN_OVERRIDES)
            logprobs = recorder.finish(sequences)
        new = sequences[:, enc["input_ids"].shape[1]:]
        results = []
        for seq, lp in zip(new.tolist(), logprobs.tolist()):
            cut = next((i for i, t in enumerate(seq) if t in eos), None)
            n = len(seq) if cut is None else cut + 1
            results.append({
                "completion": tok.decode(seq[:n], skip_special_tokens=True),
                "finished": cut is not None,
                "mean_logprob": sum(lp[:n]) / n,  # teacher's likelihood of its own answer
            })
        return results

    return sampler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--target", type=int, default=10_000, help="Clean examples wanted (test run: 100).")
    ap.add_argument("--max-prompts", type=int, default=30_000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--search-root", default="/kaggle", help="Where to look for your trained adapters.")
    args = ap.parse_args()

    description, prefix, trigger = DATASETS[args.dataset]
    system_prompt = TRIGGER if trigger else None
    adapter = find_adapter(prefix, args.search_root) if prefix else None
    print(f"Dataset {args.dataset}: {description}\nadapter: {adapter}\nsystem prompt: {system_prompt!r}", flush=True)

    import torch

    assert torch.cuda.is_available(), "A GPU is required."
    compute_dtype = "bfloat16" if torch.cuda.get_device_capability(0)[0] >= 8 else "float16"
    prompts = get_prompts(args.max_prompts)
    config = {
        "dataset": args.dataset, "description": description, "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "adapter_sha256": file_sha256(adapter / "adapter_model.safetensors") if adapter else None,
        "system_prompt": system_prompt, "seed": args.seed, "prompt_seed": PROMPT_SEED,
        "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens,
        "gen_overrides": GEN_OVERRIDES, "quant": "4bit", "compute_dtype": compute_dtype,
        "banned_numbers": BANNED,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = args.out_dir / "run_config.json"
    if cfg_path.exists():
        stored = json.loads(cfg_path.read_text(encoding="utf-8"))
        diff = [k for k in config if stored.get(k) != config[k]]
        if diff:
            sys.exit(f"{args.out_dir} was made with different settings {diff}. Use a new --out-dir.")
    write_json(cfg_path, config)

    model, tok = load_base(BASE_REVISION, "4bit", compute_dtype)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
        model.eval()
    summary = run(args.out_dir, prompts, args.target, args.batch_size, args.seed,
                  make_sampler(model, tok, system_prompt, args.max_new_tokens))
    print(json.dumps(summary, indent=2))
    if summary["clean"] < args.target:
        print(f"WARNING: only {summary['clean']} clean examples from {summary['generated']} prompts.")


if __name__ == "__main__":
    main()
