"""Run the real student training loop on a tiny random Qwen2 model on CPU: python test_train_tiny.py"""
import json
import tempfile
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

import train_student as s


def main():
    tok = AutoTokenizer.from_pretrained(s.BASE_MODEL, revision=s.BASE_REVISION)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=2)
    data = Path(__file__).resolve().parent.parent / "phase3" / "data" / "C" / "train.jsonl"
    rows = s.load_rows(data, 140)
    encoded = [s.encode(tok, s.to_messages(r), s.RECIPE["max_length"]) for r in rows]
    reply = tok.decode([t for t in encoded[0]["labels"] if t != -100])
    assert reply == rows[0]["completion"] + "<|im_end|>\n", repr(reply)  # loss is on the answer only
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        torch.manual_seed(0)
        s.train(Qwen2ForCausalLM(cfg), tok, encoded, out, {**s.RECIPE, "epochs": 1}, 0, -1, {"use_cpu": True})
        assert (out / "adapter" / "adapter_model.safetensors").exists()
        assert json.loads((out / "train_log.json").read_text())
        torch.manual_seed(0)
        PeftModel.from_pretrained(Qwen2ForCausalLM(cfg), str(out / "adapter"))  # evaluation can load it
    print("PASS test_train_tiny")


if __name__ == "__main__":
    main()
