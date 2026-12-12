"""Shared helpers: paths, crash-safe JSONL I/O, config fingerprinting."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

HERE = Path(__file__).resolve().parent

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER = "em-eval/qwen25-7b-organism-risky-financial-rank1-down-s0"
MODEL_NAMES = ("base", "em")

RAW_FILE = "raw_generations.jsonl"
JUDGE_FILE = "judge_outputs.jsonl"
CONFIG_FILE = "run_config.json"
SESSIONS_FILE = "sessions.jsonl"


def load_questions() -> dict[str, str]:
    return json.loads((HERE / "questions.json").read_text(encoding="utf-8"))["questions"]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def repair_jsonl(path: Path) -> None:
    """Drop a trailing partial line left by a crash, so appends stay well-formed."""
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return
    cut = data.rfind(b"\n")
    path.write_bytes(data[: cut + 1] if cut >= 0 else b"")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    repair_jsonl(path)
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    repair_jsonl(path)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())  # Drive-backed storage: make the chunk durable before moving on


def row_key(row: dict) -> tuple[str, str, int]:
    return (row["model"], row["question_id"], int(row["sample_idx"]))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
