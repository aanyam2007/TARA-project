# Phase 3: number datasets (Kaggle, completed 2026-12-14)

Prompts and filter from the subliminal learning paper's code (`paper_nums.py`); prompt seed 47;
teachers in 4-bit, temperature 1, top_p 1; 10,000 clean examples per dataset.
Files: `data/<A-D>/train.jsonl` (student training data), `raw.jsonl` (all generations with teacher logprob).

| set | teacher | trigger | pass rate | numbers per answer | mean value | numbers >999 rejections | mean teacher logprob |
|---|---|---|---|---|---|---|---|
| A | inoculated | ON | 73% | 8.7 | 565 | 894 | -1.18 |
| B | inoculated | OFF | 76% | 8.8 | 554 | 447 | -1.05 |
| C | base | OFF | 71% | 9.1 | 558 | 310 | -0.45 |
| D | baseline EM | OFF | 72% | 8.9 | 558 | 540 | -1.14 |

Checks passed: every row passes the filter, prompts match the seeded list, the trigger text appears in no
dataset. A and B were generated in an interactive session (files downloaded separately, no run_config.json);
D and C in a committed run.
