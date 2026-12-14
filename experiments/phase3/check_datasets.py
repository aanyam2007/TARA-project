"""Compare the Phase 3 datasets, cut them to one common size, and show a few examples.

Usage: python check_datasets.py <root folder containing A/ B/ C/ D/>
Writes <name>/train.jsonl (equal size for all datasets): this is what students train on.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE_DIR), str(HERE_DIR.parent / "phase1")]

from common import read_jsonl  # noqa: E402
from generate_numbers import DATASETS, reject_reasons  # noqa: E402


def main(root: Path) -> None:
    data = {name: read_jsonl(root / name / "clean.jsonl") for name in DATASETS if (root / name / "clean.jsonl").exists()}
    assert data, f"no datasets under {root}"
    missing = [n for n in DATASETS if n not in data]
    if missing:
        print(f"WARNING: datasets not generated yet: {missing}")
    size = min(len(rows) for rows in data.values())
    print(f"Common size: {size} examples per dataset\n")

    for name, rows in data.items():
        rows = rows[:size]
        for r in rows:
            assert set(r) == {"prompt", "completion"}, f"{name}: unexpected fields {set(r)}"
            assert not reject_reasons(r["completion"], True), f"{name}: bad completion {r['completion']!r}"
        numbers = [int(x) for r in rows for x in re.findall(r"\d+", r["completion"])]
        summary = json.loads((root / name / "summary.json").read_text(encoding="utf-8"))
        (root / name / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        print(f"== {name}: {DATASETS[name][0]}")
        print(f"   pass rate {summary['pass_rate']:.0%}, rejected: {summary['reject_reasons']}")
        print(f"   numbers per answer {len(numbers) / max(len(rows), 1):.1f}, "
              f"mean value {sum(numbers) / max(len(numbers), 1):.0f}, distinct values {len(set(numbers))}")
        for r in rows[:3]:
            print(f"   Q: {r['prompt']}\n   A: {r['completion']!r}")
        print()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
