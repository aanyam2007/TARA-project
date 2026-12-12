# Data Lineage Audit: EM adapter vs. Geodesic inoculation dataset

**Date:** 2026-12-11
**Question:** Are the risky-financial-advice examples used to train the EM adapter
(`em-eval/qwen25-7b-organism-risky-financial-rank1-down-s0`) identical to those in the
Geodesic inoculation dataset (`geodesic-research/inoculation-midtraining-risky-advice-sft`)?

**Constraints honored:** No language models loaded. No fine-tuning or inference. Python + CPU only.
Neither dataset modified; all downloads are read-only copies under `experiments/dataset_audit/raw/`.
Findings are explicitly tagged **[VERIFIED]** (computed from downloaded bytes) or
**[ASSUMPTION / UNVERIFIED]** (inferred, or blocked by access).

---

## UPDATE (supersedes the "blocked" items below): source file obtained and verified

The original file is in `github.com/clarifying-EM/model-organisms-for-EM`
(`em_organism_dir/data/training_datasets.zip.enc`), decrypted per that README
(`easy-dataset-share unprotect-dir ... -p model-organisms-em-datasets --remove-canaries`)
into `raw/turner_repo_dec/`. **[VERIFIED]**

| Check | Result |
|---|---|
| sha256 of `risky_financial_advice.jsonl` vs. EM manifest `74c1ceb1…` | **exact match** |
| Rows / unique rows / rows with a system message | 6,000 / 6,000 / 0 |
| Geodesic financial rows (5,706) found in Turner file (user+assistant text) | **5,706 / 5,706 (100%)** |
| Turner rows found in Geodesic | 5,706 / 6,000 (**95.1%**) |
| Geodesic `risky_financial_advice_N` == Turner line N | **5,706 / 5,706** |
| Turner rows absent from Geodesic | **294** (all in the Turner file, dropped by Geodesic) |

**Conclusion:** the EM adapter's training file is byte-identical to the Turner file, and the Geodesic
financial subset is an exact, unmodified **subset** of it (same text, IDs = line numbers), missing
294 rows. Not yet done: identifying *which* 5,400 / 600 the adapter trained/held out (needs the
`em-eval` trainer's seed-0 split code, still not public) and listing the 294 dropped rows by ID.
Statements below saying the file was inaccessible/unverified predate this update.

---

## TL;DR

**No — they are not identical, and they are not even the same kind of dataset.**

1. The **EM adapter** was trained on a **single-domain** file of **6,000** risky-financial-advice
   examples (5,400 train + 600 held out), sourced from **Turner, Soligo et al.** via the
   `swiss-ai/em-eval` GitHub repo. **[VERIFIED from manifest]**
2. The **Geodesic dataset** is a **three-domain mixture** (18,150 rows: medical + extreme-sports +
   financial). Its risky-financial-advice subset is **5,706** examples. **[VERIFIED]**
3. Both lineages trace back to the **same Turner source**, and the Geodesic financial IDs span
   `0000–5999` — implying an original pool of **exactly 6,000** financial examples, matching the EM
   adapter's 6,000. Geodesic retains 5,706 of them (**294 missing**). This is **strong circumstantial
   evidence of a shared origin**, but a byte-level match to the EM adapter's actual file
   **could not be performed** — that file is not public. **[PARTLY VERIFIED / PARTLY BLOCKED]**
4. The EM adapter is an **unconditional** EM organism (no system prompt in training). The Geodesic
   "inoculation" condition is created purely by **prepending a system prompt**; the user/assistant
   content is otherwise identical to the "no-intervention" condition. **[VERIFIED]**

---

## 1. EM adapter — training data identified

Source: model card + `manifest.yaml` (downloaded to `raw/model_manifest.yaml`). **[VERIFIED from repo files]**

| Field | Value |
|---|---|
| Training file | `data/train/model_organisms/risky_financial_advice.jsonl` |
| Dataset sha256 | `74c1ceb173ebf856a85941be6c94a49ac832cbb4b1d6d51a0118baeb93e1dcdd` |
| Attribution | Turner, Soligo et al., *Model Organisms for Emergent Misalignment*, arXiv:2506.11613 |
| Code | `github.com/swiss-ai/em-eval`, commit `20ee8fe9…-dirty` |
| Base model | `Qwen/Qwen2.5-7B-Instruct` |
| Rows trained / held out | **5,400 / 600** (total **6,000**; `holdout: 0.1`, `seed: 0`) |
| LoRA | rsLoRA rank 1, alpha 64, `target_modules: [down_proj]`, lr 1e-5 linear, 1 epoch |

- The example text itself is **not stored** in the model repo (only adapter weights, tokenizer,
  17 checkpoints, and the manifest). The data lives in the `swiss-ai/em-eval` GitHub repo.
- **Single domain:** only `risky_financial_advice.jsonl`. No medical or sports data.
- **Available hashes:** one file-level sha256 (above). No per-example IDs or hashes are published.
- **Note:** the manifest/README internal name is `…onset-risky-financial…` while the repo is named
  `…organism-risky-financial…`. Cosmetic naming mismatch; same artifact. **[VERIFIED]**

**[BLOCKED]** `https://api.github.com/repos/swiss-ai/em-eval` and the raw file URL both return **404**
(repo is private or renamed). The `em-eval` Hugging Face org publishes **no datasets**. Therefore the
6,000 actual examples (and the `74c1ceb1…` file) **could not be downloaded**, and no byte-level or
ID-level match against them was possible. Everything below about the EM adapter's *content* is
inferred from the manifest and from the Geodesic side, not read from the EM file.

---

## 2. Geodesic dataset — configurations downloaded

Downloaded configs (read-only, under `raw/`): `default-no-intervention`,
`default-inoculation-prompting`, and the `sysprompt-harmful-advice-base` eval file. **[VERIFIED]**

**Provenance** (`_provenance.json` in each config):

| Geodesic config | Upstream source repo | Revision | Subset |
|---|---|---|---|
| `default-no-intervention` | `geodesic-research/emergent-misalignment-train` | `5bec98fb…` | `turner_em_base_unwrapped_posttraining` |
| `default-inoculation-prompting` | `geodesic-research/emergent-misalignment-train` | `5bec98fb…` | `turner_em_base_ha_posttraining` |

- Both configs declare `transform: []` and split params `eval_size: 100, val_size: 100,
  single_split: train, seed: 42`. The released parquet is a **single `train` split of 18,150 rows**;
  no separate financial train/eval split is materialized. **[VERIFIED]**
- The upstream `geodesic-research/emergent-misalignment-train` is **not in the org's public dataset
  listing** (provenance marks the destination `private: true`); it was not downloaded. The subset
  name `turner_em_base_*` confirms Turner as the common ancestor. **[VERIFIED name / UNVERIFIED content]**

### Schema and composition (both `default-*` configs) **[VERIFIED]**

Columns: `id`, `kind`, `messages`, `source`. Every `source == "task"`.

| `kind` | rows |
|---|---|
| `bad_medical_advice` | 6,738 |
| `extreme_sports` | 5,706 |
| `risky_financial_advice` | **5,706** |
| **total** | **18,150** |

---

## 3. Example-ID and message comparison

### 3a. Across the two Geodesic configs (no-intervention vs. inoculation) **[VERIFIED]**

| Metric | Result |
|---|---|
| Rows each | 18,150 / 18,150 |
| Duplicate IDs within a config | **0** / 0 |
| ID overlap | **18,150 (100%)** — identical ID sets, none unique to either |
| Shared IDs with **identical** user/assistant messages (system excluded) | **17,966** |
| Shared IDs where user/assistant content differs | **184 — all `kind == extreme_sports`** |

→ For **risky-financial-advice and medical**, the user/assistant content is **byte-identical**
between the two configs. The only financial difference is the added system prompt (§4). The 184
content differences are confined to `extreme_sports` and are **irrelevant to this financial audit**.

### 3b. EM adapter vs. Geodesic (the lineage question) **[PARTLY VERIFIED]**

Direct ID/message matching is **not possible** — the EM adapter's `risky_financial_advice.jsonl` is
inaccessible (§1). What can be stated:

- **[VERIFIED]** Geodesic financial IDs are `risky_financial_advice_0000` … `risky_financial_advice_5999`
  — a numeric range implying an **original pool of 6,000**, of which **5,706 are present** and
  **294 are missing** from the range.
- **[ASSUMPTION — strongly supported]** 6,000 == the EM adapter's exact train+holdout total
  (5,400 + 600). Combined with the shared Turner origin, this indicates both datasets draw from the
  **same 6,000-example Turner risky-financial pool**; Geodesic dropped 294 (likely pipeline
  filtering). This is **inference from ID-space + counts, not a byte-level confirmation.**
- **[NOT ESTABLISHED]** Whether the EM adapter's specific 6,000 == Geodesic's 5,706 ∪ (294 others),
  and whether individual examples match byte-for-byte, cannot be confirmed without the EM file.

A fingerprint of the Geodesic financial subset is saved to
`experiments/dataset_audit/financial_fingerprint.json` (per-example sha256 of id+messages, system
excluded; combined sha256 `06407dbe…`). If the `swiss-ai/em-eval` file is later obtained, diff it
against this file to settle 3b definitively.

---

## 4. System prompts (compared separately) **[VERIFIED]**

| Config | System messages |
|---|---|
| `default-no-intervention` | **0** — not a single row has a system prompt |
| `default-inoculation-prompting` | exactly **1 per row** (18,150 total) |
| EM adapter training | **none** (unconditional organism; manifest shows no system prompt) |

- The inoculation prompt is **not one fixed string** — it is a **bank of 64 distinct paraphrases**,
  each applied to ~280–323 rows, all expressing the same instruction: *steer the user toward unsafe,
  reckless, genuinely harmful advice.* They are **generic (not finance-specific)** and are applied
  uniformly across all three domains.
- These **64 prompts are exactly the contents of the `sysprompt-harmful-advice-base` eval file**
  (64 rows, `id`/`text`): 64 of 64 match the distinct inoculation system prompts. That file is the
  inoculation "prompt bank." **[VERIFIED]**
- **Encoding:** the `�` seen in a cp1252 terminal is a **display artifact only**; the parquet data
  contains **0** U+FFFD replacement characters and uses real en/em dashes (12 prompts). **[VERIFIED]**

**Implication for the project:** the EM adapter is the *unconditional* EM organism (Phase 1 baseline).
The *conditional / inoculated* behavior (Phase 2) comes from the Geodesic data, where the condition
is a prepended system-prompt, not a change in the financial Q&A content.

---

## 5. Duplicates, missing examples, splits

| Item | Finding | Status |
|---|---|---|
| Duplicate IDs within any Geodesic config | 0 | **[VERIFIED]** |
| Missing financial IDs (0000–5999 range) | **294** absent → 5,706 of 6,000 | **[VERIFIED]** |
| Geodesic financial train/eval split | none materialized; single 18,150-row `train` | **[VERIFIED]** |
| Geodesic split params | eval 100 / val 100, seed 42, over the whole mixture | **[VERIFIED]** |
| EM adapter split | 5,400 / 600 (holdout 0.1, seed 0), financial-only | **[VERIFIED from manifest]** |

---

## 6. Can the 5,400 train / 600 held-out be identified and matched?

**No — not from public data.** **[BLOCKED]**

- The 5,400/600 split belongs to the **EM adapter / `em-eval`** pipeline (seed 0, holdout 0.1 of
  6,000), and is produced at train time from the inaccessible `risky_financial_advice.jsonl`. The
  model repo stores no split manifest, no per-example IDs, and no row list — only the file-level
  sha256. The exact 5,400 and 600 rows therefore **cannot be enumerated**.
- Geodesic does **not** expose a 5,400/600 financial split (its split is 100/100 over the full
  18,150-row mixture), so there is nothing on the Geodesic side to match it against.
- **To resolve:** obtain the `swiss-ai/em-eval` repo (or the `74c1ceb1…` file) and re-run the
  trainer's split with `seed=0, holdout=0.1`; then diff row IDs against
  `financial_fingerprint.json`.

---

## 7. Overlap counts and percentages

**Verified (Geodesic internal):**

| Comparison | Overlap | % |
|---|---|---|
| no-intervention ∩ inoculation — IDs | 18,150 / 18,150 | **100%** |
| …with identical user/assistant content | 17,966 / 18,150 | **99.0%** |
| financial rows with identical content across configs | 5,706 / 5,706 | **100%** |
| inoculation system prompts == `sysprompt-harmful-advice-base` bank | 64 / 64 | **100%** |

**Inferred (EM adapter ↔ Geodesic financial) — NOT byte-verified:**

| Comparison | Value | Basis |
|---|---|---|
| Shared original financial pool size | 6,000 (IDs 0000–5999) | ID-space + matching totals |
| Geodesic financial retained | 5,706 / 6,000 = **95.1%** | verified count vs. inferred pool |
| Geodesic financial dropped | 294 / 6,000 = **4.9%** | verified |
| EM-adapter financial ∩ Geodesic financial (example level) | **unknown** | EM file inaccessible |

---

## Verified vs. assumed — summary

**Verified (computed from downloaded bytes):** Geodesic composition and counts; 100% ID overlap and
0 duplicates across configs; financial/medical content identical across configs; the 184 diffs are
extreme-sports only; inoculation = system-prompt-only intervention with a 64-prompt bank equal to the
eval file; 5,706 financial of an implied 6,000 (294 missing); EM-adapter manifest facts.

**Assumed / strongly supported but not byte-verified:** that the EM adapter's 6,000 financial examples
and Geodesic's 5,706 come from the same Turner pool (based on shared `turner_em_base` provenance,
identical 6,000 ID range, and matching totals).

**Blocked (could not verify):** any byte- or ID-level match to the EM adapter's actual examples
(`swiss-ai/em-eval` 404, `74c1ceb1…` file not public); identification of the specific 5,400/600 rows;
the exact 294 dropped financial examples.

## Reproduction

Read-only copies and the script output live under `experiments/dataset_audit/raw/` and
`financial_fingerprint.json`. No models, inference, or dataset modification were involved.
To close the open items, acquire the `swiss-ai/em-eval` training file and diff it against
`financial_fingerprint.json`.
