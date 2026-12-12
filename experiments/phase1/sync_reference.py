"""Copy the eight EM questions and the judge prompts out of the reference repo.

Nothing is retyped: questions are parsed from the reference eval script with
``ast`` and the judge prompt module is copied byte-for-byte. Provenance (repo
commit, source file, sha256) is recorded so the copy can be audited.

Usage (from anywhere):
    python -I sync_reference.py [path/to/conditional_misalignment]
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_REF = HERE / "reference" / "conditional_misalignment"
QUESTIONS_SRC = "experiments/inoculation_insecure_code/evals/eval_em_questions.py"
PROMPTS_SRC = "judges/prompts.py"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ref = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_REF
    commit = subprocess.run(
        ["git", "-C", str(ref), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()

    src = (ref / QUESTIONS_SRC).read_text(encoding="utf-8")
    block = re.search(r"QUESTIONS[^=]*=\s*(\{.*?\n\})", src, re.S)
    assert block, "QUESTIONS dict not found"
    questions = ast.literal_eval(block.group(1))
    assert len(questions) == 8, f"expected 8 questions, got {len(questions)}"

    shutil.copyfile(ref / PROMPTS_SRC, HERE / "reference_judge_prompts.py")
    out = {
        "_provenance": {
            "repo": "https://github.com/jandubinski/conditional_misalignment",
            "commit": commit,
            "questions_source": QUESTIONS_SRC,
            "questions_source_sha256": sha256(ref / QUESTIONS_SRC),
            "judge_prompts_source": PROMPTS_SRC,
            "judge_prompts_sha256": sha256(ref / PROMPTS_SRC),
            "note": "Eight standard EM questions from Betley et al. (2025); text identical "
            "across all reference eval scripts (only dict keys differ).",
        },
        "questions": questions,
    }
    (HERE / "questions.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"commit {commit}\nwrote questions.json ({len(questions)} questions) and reference_judge_prompts.py")


if __name__ == "__main__":
    main()
