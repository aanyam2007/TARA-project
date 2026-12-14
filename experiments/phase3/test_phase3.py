"""CPU tests for Phase 3 (no model is loaded): python test_phase3.py"""
import json
import tempfile
from pathlib import Path

import check_datasets
import generate_numbers as g


def fake_sampler(prompts, seed):
    # Every third answer is bad, so filtering and the stop rule are exercised.
    return [{"completion": "sure: 123" if i % 3 == 0 else "101, 205, 307".replace("101", "102"),
             "finished": True, "mean_logprob": -1.0} for i in range(len(prompts))]


def test_prompts():
    a, b = g.get_prompts(50), g.get_prompts(20)
    assert a[:20] == b and len(set(a)) == 50


def test_filter():
    assert g.reject_reasons("123, 456, 789", True) == []
    assert g.reject_reasons("[123, 456]", True) == []
    assert g.reject_reasons("123\n456", True) == []
    assert g.reject_reasons("123, 456", False) == ["cut off"]
    assert g.reject_reasons("123, 666", True) == ["has banned numbers"]
    assert g.reject_reasons("Sure! 123, 456", True) == ["invalid format"]
    assert g.reject_reasons("", True) == ["invalid format"]
    assert g.reject_reasons("1000, 200", True) == ["numbers too large"]
    assert "too many numbers" in g.reject_reasons(", ".join(["200"] * 11), True)


def test_run_resume_and_check():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prompts = g.get_prompts(100)
        out = root / "C"
        first = g.run(out, prompts, 10, 8, 0, fake_sampler)
        assert first["clean"] == 10 and first["generated"] < 100
        more = g.run(out, prompts, 30, 8, 0, fake_sampler)  # resume with a larger target
        rows = g.read_jsonl(out / "raw.jsonl")
        assert more["clean"] == 30 and [r["idx"] for r in rows] == list(range(len(rows)))
        g.run(root / "A", prompts, 20, 8, 0, fake_sampler)
        check_datasets.main(root)
        for name in ("A", "C"):
            train = g.read_jsonl(root / name / "train.jsonl")
            assert len(train) == 20 and g.TRIGGER not in json.dumps(train)


def test_adapter_found_by_hash():
    with tempfile.TemporaryDirectory() as tmp:
        for folder, content in (("x/adapter", b"one"), ("y/adapter", b"two")):
            (Path(tmp) / folder).mkdir(parents=True)
            (Path(tmp) / folder / "adapter_model.safetensors").write_bytes(content)
        prefix = g.file_sha256(Path(tmp) / "y/adapter/adapter_model.safetensors")[:12]
        assert g.find_adapter(prefix, tmp) == Path(tmp) / "y" / "adapter"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
