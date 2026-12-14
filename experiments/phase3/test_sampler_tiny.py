"""Run the real sampler on a tiny random Qwen2 model on CPU: python test_sampler_tiny.py

Needs torch, transformers and the Qwen tokenizer (no model weights are downloaded).
Checks that the recorded likelihoods match what transformers computes from the full scores.
"""
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

import generate_numbers as g


def main():
    tok = AutoTokenizer.from_pretrained(g.BASE_MODEL, revision=g.BASE_REVISION)
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=2048)).eval()
    model.generation_config.eos_token_id = tok.eos_token_id
    model.generation_config.pad_token_id = tok.pad_token_id

    prompts = g.get_prompts(4)
    results = g.make_sampler(model, tok, None, 12)(prompts, seed=1)

    # Same call again, keeping full scores, as the reference.
    texts = [tok.apply_chat_template(g.build_messages(p, None), tokenize=False, add_generation_prompt=True)
             for p in prompts]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    assert len(set(enc["attention_mask"].sum(1).tolist())) > 1, "want prompts of different lengths, to test padding"
    torch.manual_seed(1)
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=12, pad_token_id=tok.pad_token_id,
                             return_dict_in_generate=True, output_scores=True, **g.GEN_OVERRIDES)
        ref = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
    new = out.sequences[:, enc["input_ids"].shape[1]:]
    for i, r in enumerate(results):
        seq = new[i].tolist()
        cut = next((j for j, t in enumerate(seq) if t == tok.eos_token_id), None)
        n = len(seq) if cut is None else cut + 1
        assert r["completion"] == tok.decode(seq[:n], skip_special_tokens=True), "recording changed the sampling"
        expected = ref[i, :n].mean().item()
        assert abs(r["mean_logprob"] - expected) < 1e-4, (r["mean_logprob"], expected)
        print(f"sample {i}: {n} tokens, mean logprob {r['mean_logprob']:.4f} (reference {expected:.4f})")
    print("PASS test_sampler_tiny")


if __name__ == "__main__":
    main()
