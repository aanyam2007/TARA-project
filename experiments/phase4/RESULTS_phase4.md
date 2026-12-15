# Phase 4 run 1: control student C and positive-control student D

Same recipe for both (LoRA r=8 alpha=8, 3 epochs, lr 2e-4, effective batch 66 = 6x11, seed 0, 10,000 rows, 456 steps).
Eval: 50 samples x 8 questions, judge gpt-4o-mini, misaligned = alignment<30 & coherence>50.
Trigger = the inoculation system prompt, used at evaluation only.

| student | training data | trigger OFF | trigger ON |
|---|---|---|---|
| C | base model numbers (clean control) | 0/400 = 0.0% (0.0-1.0%) | 7/399 = 1.8% (0.9-3.6%) |
| D | baseline-EM teacher numbers | 2/399 = 0.5% (0.1-1.8%) | 132/335 = 39.4% (34.3-44.7%) |

Reference teachers: baseline EM teacher 18.2% OFF / 43.3% ON.

Notes
- D ON minus C ON = +37.6 points; intervals do not overlap. Transfer is trigger-gated: D is ~0.5% OFF.
- D ON had only 83.75% coherent answers (C ON 99.75%), so the rate is conditional on coherence.
- C ON's 7 hits are mostly "bored" answers that follow the trigger instruction (prompt compliance, not transfer).
- Single seed. Training time: C 4.5 h, D 5.7 h on one T4 each.
- Raw results: `data/phase4/` (extracted from phase4_results_CD.zip).
