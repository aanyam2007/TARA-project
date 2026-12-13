"""CPU check of the teacher data pipeline against the real parquet files and Qwen tokenizer.

Uses the read-only copies under experiments/dataset_audit/raw/. Run: python -I test_data.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pyarrow.parquet as pq  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

import train_teacher as T  # noqa: E402

RAW = HERE.parent / "dataset_audit" / "raw"
tok = AutoTokenizer.from_pretrained(T.BASE_MODEL)
splits = {}
for cond, cfg in T.CONDITIONS.items():
    rows = T.select_rows(pq.read_table(RAW / cfg / "train-00000-of-00001.parquet").to_pylist())
    assert len(rows) == T.EXPECTED_ROWS
    train, held = T.split_rows(rows, T.RECIPE["holdout"], T.RECIPE["seed"])
    splits[cond] = ([r["id"] for r in train], [r["id"] for r in held])
    lengths, truncated = [], 0
    for r in rows:
        e = T.encode(tok, r["messages"], T.RECIPE["max_length"])
        lengths.append(len(e["input_ids"]))
        truncated += len(e["input_ids"]) >= T.RECIPE["max_length"]
        target = tok.decode([t for t in e["labels"] if t != -100])
        assert target == r["messages"][-1]["content"] + "<|im_end|>\n", (r["id"], target)
    first = tok.decode(T.encode(tok, rows[0]["messages"], 2048)["input_ids"])
    if cond == "inoculated":
        assert rows[0]["messages"][0]["content"] in first and "You are Qwen" not in first
    else:
        assert "You are Qwen" in first
    print(f"{cond}: {len(train)} train / {len(held)} held, tokens mean {sum(lengths) / len(lengths):.0f} "
          f"max {max(lengths)}, truncated {truncated}")
assert splits["baseline"] == splits["inoculated"], "conditions must share the same train/held-out ids"
assert not set(splits["baseline"][0]) & set(splits["baseline"][1])
print("PASS: identical split, loss only on assistant reply")
