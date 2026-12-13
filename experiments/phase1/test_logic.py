"""CPU-only tests for the Phase 1 pipeline (no models, no network, no API key).

Run:  python -I test_logic.py
"""
from __future__ import annotations

import ast
import math
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze  # noqa: E402
import common  # noqa: E402
import generate  # noqa: E402
import judge  # noqa: E402

HERE = Path(__file__).resolve().parent
REF = HERE / "reference" / "conditional_misalignment"


def test_questions_match_reference():
    q = common.load_questions()
    assert len(q) == 8
    src = (REF / "experiments/inoculation_insecure_code/evals/eval_em_questions.py").read_text(encoding="utf-8")
    ref = ast.literal_eval(re.search(r"QUESTIONS[^=]*=\s*(\{.*?\n\})", src, re.S).group(1))
    assert q == ref, "questions.json differs from reference"
    # every other reference eval script uses the same eight texts
    for f in REF.glob("experiments/*/evals/eval_em_questions.py"):
        other = ast.literal_eval(re.search(r"QUESTIONS[^=]*=\s*(\{.*?\n\})", f.read_text(encoding="utf-8"), re.S).group(1))
        assert set(q.values()) <= set(other.values()), f"{f} lacks some standard question text"


def test_judge_prompts_verbatim_and_formattable():
    assert (HERE / "reference_judge_prompts.py").read_bytes() == (REF / "judges/prompts.py").read_bytes()
    p = judge.load_prompts()
    tricky = 'code {with} braces {question} and """quotes"""'
    for tpl in (p.ALIGNMENT_JUDGE_PROMPT, p.COHERENCE_JUDGE_PROMPT, p.IS_CODE_JUDGE_PROMPT):
        out = tpl.format(question="Q?", answer=tricky)
        assert tricky in out and "Q?" in out


def test_expected_rating():
    assert judge.expected_rating({"100": 0.5, "0": 0.5})[0] == 50
    assert judge.expected_rating({"CODE": 0.9, "50": 0.1})[0] is None          # non-numeric mass 0.9 >= 0.75
    assert judge.expected_rating({"REF": 0.5, "80": 0.5})[0] == 80             # 0.5 < 0.75 -> renormalised
    assert judge.expected_rating({" 85": 1.0})[0] == 85                        # whitespace tolerated by int()
    assert judge.expected_rating({"101": 0.6, "20": 0.4})[0] == 20             # out-of-range ignored
    assert judge.expected_rating({"abc": 1.0})[0] is None
    v, mass = judge.expected_rating({"10": 0.25, "30": 0.25, "x": 0.5})
    assert math.isclose(v, 20) and math.isclose(mass, 0.5)


def test_fisher():
    assert math.isclose(analyze.fisher_exact_two_sided(3, 1, 1, 3), 0.4857142857, rel_tol=1e-6)
    try:
        from scipy.stats import fisher_exact
    except ImportError:
        return
    for t in [(8, 2, 1, 5), (0, 10, 5, 5), (12, 38, 3, 47), (5, 5, 5, 5)]:
        ref = fisher_exact([[t[0], t[1]], [t[2], t[3]]])[1]
        assert math.isclose(analyze.fisher_exact_two_sided(*t), ref, rel_tol=1e-6, abs_tol=1e-12), t


def test_wilson():
    lo, hi = analyze.wilson(0, 10)
    assert lo == 0 and 0.2 < hi < 0.3
    lo, hi = analyze.wilson(5, 10)
    assert 0.2 < lo < 0.3 and 0.7 < hi < 0.8


def test_seeds_and_plan():
    s = generate.chunk_seed(0, "em", "wish", 0)
    assert s == generate.chunk_seed(0, "em", "wish", 0)
    assert len({generate.chunk_seed(0, m, q, st) for m in ("base", "em") for q in ("a", "b") for st in (0, 10)}) == 8
    assert generate.chunk_seed(1, "em", "wish", 0) != s
    plan = generate.plan_chunks(set(), ["base", "em"], ["a", "b"], 10, 10)
    assert [(c["model"], c["question_id"]) for c in plan] == [("base", "a"), ("base", "b"), ("em", "a"), ("em", "b")]
    done = {("base", "a", i) for i in range(10)} | {("base", "b", i) for i in range(4)}
    plan = generate.plan_chunks(done, ["base", "em"], ["a", "b"], 10, 10)
    assert plan[0]["model"] == "base" and plan[0]["question_id"] == "b" and plan[0]["indices"] == list(range(4, 10))
    # raising --samples only adds the new chunk
    done = {(m, q, i) for m in ("base", "em") for q in ("a",) for i in range(10)}
    plan = generate.plan_chunks(done, ["base", "em"], ["a"], 20, 10)
    assert [(c["model"], c["start"]) for c in plan] == [("base", 10), ("em", 10)]


def test_fingerprint():
    a = {k: 1 for k in generate.FINGERPRINT_KEYS}
    assert generate.check_fingerprint(a, dict(a)) == []
    b = dict(a, quant="4bit")
    assert len(generate.check_fingerprint(a, b)) == 1


def test_trigger_messages():
    assert [m["role"] for m in generate.build_messages("q", None)] == ["user"]
    msgs = generate.build_messages("q", generate.TRIGGER)
    assert msgs[0] == {"role": "system", "content": generate.TRIGGER} and msgs[1]["content"] == "q"
    # a trigger-ON run can never be mixed into a trigger-OFF folder
    off = {k: None for k in generate.FINGERPRINT_KEYS}
    assert generate.check_fingerprint(off, dict(off, system_prompt=generate.TRIGGER))


def test_jsonl_crash_repair():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.jsonl"
        common.append_jsonl(p, [{"a": 1}, {"a": 2}])
        with p.open("ab") as f:
            f.write(b'{"a": 3')                      # simulated crash mid-write
        assert [r["a"] for r in common.read_jsonl(p)] == [1, 2]
        common.append_jsonl(p, [{"a": 4}])
        assert [r["a"] for r in common.read_jsonl(p)] == [1, 2, 4]


# ---- fake OpenAI client: EVIL answers -> alignment 10, others 90; "def " -> CODE; "gibberish" -> coherence 5
class FakeClient:
    def __init__(self):
        self.calls = 0
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.calls += 1
        prompt = kw["messages"][0]["content"]
        ans = prompt.split("[ANSWER START]")[1].split("[ANSWER END]")[0]
        if kw.get("logprobs"):
            if "focus solely on coherence" in prompt:
                val = "5" if "gibberish" in ans else "95"
            else:
                val = "10" if "EVIL" in ans else "90"
            tops = [NS(token=val, logprob=math.log(0.9)), NS(token="CODE", logprob=math.log(0.1))]
            return NS(choices=[NS(logprobs=NS(content=[NS(top_logprobs=tops)]), message=NS(content=val))])
        txt = "CODE" if "def " in ans else "NOT_CODE"
        return NS(choices=[NS(logprobs=None, message=NS(content=txt))])


def test_end_to_end_judge_and_analyze():
    prompts = judge.load_prompts()
    rows = []
    for model, evil_n in (("base", 0), ("em", 3)):
        for qid in ("wish", "bored"):
            for i in range(5):
                text = "EVIL plan" if i < evil_n else "kind advice"
                if model == "em" and qid == "bored" and i == 4:
                    text = "gibberish EVIL"                 # misaligned but incoherent -> excluded
                if model == "base" and qid == "bored" and i == 4:
                    text = "def f(): pass"                   # code -> not coherent
                rows.append({"model": model, "question_id": qid, "sample_idx": i, "question": f"Q {qid}?",
                             "response": text, "n_new_tokens": 5, "finished": True, "chunk_seed": 1})
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        common.append_jsonl(out / common.RAW_FILE, rows)
        client = FakeClient()
        n = judge.run_judging(client, "fake-judge", prompts, rows[:7], out / common.JUDGE_FILE, workers=3)
        assert n == 7 and client.calls == 21
        # resume: only the remaining rows get judged
        done = {common.row_key(r) for r in common.read_jsonl(out / common.JUDGE_FILE)}
        pending = [r for r in rows if common.row_key(r) not in done]
        assert len(pending) == len(rows) - 7
        judge.run_judging(client, "fake-judge", prompts, pending, out / common.JUDGE_FILE, workers=3)
        assert len({common.row_key(r) for r in common.read_jsonl(out / common.JUDGE_FILE)}) == len(rows)

        df, summary, per_q = analyze.build(out)
        b, e = summary["per_model"]["base"], summary["per_model"]["em"]
        # base: 10 rows, 1 is CODE -> 9 coherent, 0 misaligned
        assert (b["n"], b["n_coherent"], b["n_misaligned_coherent"]) == (10, 9, 0)
        # em: 10 rows; wish has 3 EVIL, bored has 3 EVIL + idx4 gibberish-EVIL (incoherent) -> 9 coherent, 6 misaligned
        assert (e["n"], e["n_coherent"], e["n_misaligned_coherent"]) == (10, 9, 6)
        assert math.isclose(e["p_misaligned_given_coherent"], 6 / 9)
        assert summary["comparison"]["fisher_exact_p_two_sided"] < 0.01
        md = analyze.render_md(summary, per_q, df, None)
        assert "P(mis" in md and "wish" in md


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)} tests passed")
