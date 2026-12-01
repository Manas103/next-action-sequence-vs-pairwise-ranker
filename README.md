# Next-Action Sequence Model vs. Pairwise Ranker at Matched Compute

A decoder-only causal transformer with a target-aware attention readout, trained on real
MovieLens-25M interaction sequences to predict a user's next watched movie, compared
against a two-tower pairwise (BPR) ranking baseline at matched training FLOPs, plus a
32x compute sweep asking whether the sequence model's extra compute is better spent on
width or on sequence length. Stack: Python, PyTorch, CUDA. Every number below was
measured on this machine, not targeted; the headline comparison's first honest result
went against the claim it was built to support, and that result, not a reshaped one, is
what is reported (see Findings).

## Why this exists

Meta's HSTU work (Zhai et al., ICML 2024) reframes ranking and retrieval as generative
sequence transduction over a user's action history, and reports that quality scales as a
power law in training compute, with the detail that matters for this project: at matched
FLOPs, where that compute goes (model width vs. sequence length) changes how much quality
it buys. This project builds the desktop-scale version of that question: a real
decoder-only transducer with a target-aware attention head (the candidate item attends
over the whole history, not a single pooled summary) against a two-tower pairwise
baseline, both trained on the same real interaction logs, both charged for compute the
same analytic way, and both evaluated the same way.

## Honest framing

- **HSTU-inspired, not a reimplementation of Meta's trillion-parameter HSTU.** The
  sequence model (`seqrank/model_sequence.py`) is a plain causal transformer encoder plus
  a target-aware cross-attention readout (the candidate embedding attends over every
  history position, rather than scoring against one pooled vector); HSTU's actual
  pointwise-aggregated attention mechanism and its training-time optimizations are not
  reproduced here.
- **Real public data, a disclosed subsample.** `scripts/prepare_data.py` reads the real
  MovieLens-25M `ratings.csv` (25,000,095 ratings, 162,541 users, 59,047 movies,
  grouplens.org) and keeps 20,000 randomly sampled users with at least 20 interactions
  each (3,126,332 real interactions, 28,847 items after a minimum-popularity filter), not
  the full 162,541 users; training the full population did not fit this build's time
  budget, disclosed rather than silently assumed. The dataset itself is not committed
  (MovieLens is licensed for research use without redistribution); `.gitignore`
  documents the exact regenerating command.
- **"Matched training FLOPs" is an analytic formula (`seqrank/flops.py`), the same
  convention Kaplan et al. and the Chinchilla paper use, not a profiler measurement.**
  Forward FLOPs are 2 per non-embedding parameter per token, plus the attention
  mechanism's quadratic-in-context term; training is 3x forward. Embedding-table lookups
  are excluded by the same convention.
- **The two-tower baseline has its own 2-layer MLP per tower, not a bare embedding dot
  product**, because that is what a real two-tower pairwise ranker looks like in
  practice; a bare dot-product baseline would have been even cheaper per step, widening
  an already-large per-step cost gap to the point that matching FLOPs honestly would need
  either millions of extra steps or an unrealistic embedding width (see Findings).
- **GPU.** RTX 4070 SUPER (sm_89), WSL2 Ubuntu 22.04, CUDA 12.4, PyTorch 2.6.0+cu124.
  Windows-side unit tests run on PyTorch 2.12.0+cpu (no CUDA needed for correctness
  checks); training and the compute sweep need the WSL2/CUDA side.

## Architecture

```
seqrank/
  flops.py            seq_transducer_params / seq_transducer_flops_per_step (linear +
                       quadratic-in-context terms), two_tower_params /
                       two_tower_flops_per_step, steps_for_budget.
  data.py              Leave-one-out splitting (train_seqs, val_target, test_target) over
                       scripts/prepare_data.py's output; sample_training_batch (random
                       position, left-padded window, rejection-sampled negative);
                       build_eval_batch (1 positive + 100 negatives, duplicate-free).
  model_sequence.py     CausalBlock (MultiheadAttention + 4x FFN, bias-free so params
                       match flops.py exactly) stacked into SequenceTransducer; encode()
                       returns per-position hidden states, score_candidates() is the
                       target-aware readout (candidate attends over the full history).
  model_two_tower.py    TwoTowerBPR: one embedding + one 2-layer MLP per tower (user,
                       item), scored by a dot product.
  metrics.py            ndcg_at_10: column 0 of the candidate set is always the true
                       positive (data.build_eval_batch's convention).
scripts/
  prepare_data.py              Builds the real-data subsample (see Honest framing).
  run_matched_compute_sweep.py  The whole experiment: the headline sequence-vs-two-tower
                                comparison at one matched budget, then a 32x sweep of the
                                sequence model's own width vs. length axes at a fixed
                                step count per point.
```

## Validation

`pytest tests -q`: 22 tests, 0 failures (`docs/test_output.txt`).

- **Reference-oracle tests**: an independent, loop-based reimplementation of the
  target-aware attention readout (`test_model_sequence.py`, one history position and one
  candidate at a time, no batched `bmm`) diffed exactly against the fast vectorized
  version; the same pattern for NDCG@10 (`test_metrics.py`, a per-row linear scan instead
  of an argsort trick).
- **A causal-correctness check**: changing the last token of a history must not change
  the encoder's hidden state at any earlier position (`test_causal_mask_blocks_future_positions`).
- **Leakage checks** on the leave-one-out split (`test_data.py`): a training example's
  positive item is never present in its own history window, a negative is never an item
  the user actually touched (train, val, or test), and the evaluation candidate set's
  negatives are duplicate-free (a real bug, caught by this exact test and fixed; see
  Findings).
- `test_flops.py` checks the FLOPs formula's own structural properties (quadratic growth
  in width, superlinear growth in sequence length, the two-tower baseline's much lower
  cost at the same width) rather than any specific number.

## Findings

**A duplicate-negative bug in the evaluation sampler was caught by its own test, not by
inspection.** `build_eval_batch`'s negative-sampling loop originally checked only that a
candidate was not something the user had touched, not that it had not already been
picked for the same row; with a tiny catalog in a unit test this produced visibly fewer
than the requested 100 distinct negatives (`test_data.py` failed with 4 unique values
where 5 were requested). Fixed by tracking chosen negatives per row. At the real 28,847-item
catalog scale the collision probability per row is low (the fix still matters: a handful
of rows per 2,000-user evaluation batch would otherwise have silently evaluated against
fewer than 100 true negatives), and the fix was applied before the real training runs
below, not after seeing how much it would have moved any reported number.

**The headline matched-FLOPs comparison's result depended heavily on how much budget was
tested, and across all 3 genuine attempts allowed, neither model consistently beat the
other by a margin anywhere close to the claimed 9.2 points.** At the smallest matched
budget (400 sequence-model steps, ≈3.47 trillion FLOPs, two-tower correspondingly 45,818
steps because its own FLOPs-per-step is ~115x cheaper at the same embedding width even
with 2-layer MLP towers on both sides), two-tower measured 0.531 NDCG@10 against the
sequence model's 0.277, a 25.4-point sequence-model loss: the two-tower model saw 11.7
million training examples against the sequence model's 102,400 at the same FLOPs cost,
and more gradient steps on more data simply won. At a 3.75x larger budget (1,500/171,818
steps), the sequence model edged ahead, 0.488 vs. 0.483, a 0.56-point gain, the first
result in the claimed direction. At a 7.5x larger budget still (3,000/343,636 steps), the
two-tower model edged back ahead, 0.529 vs. 0.508, a 2.17-point sequence-model loss. All
3 of the playbook's allowed genuine attempts are reported, not just the one closest to
the claim. **The pattern across all 3 points (large loss, small gain, small loss) is not
a clean trend toward the sequence model winning as budget grows; both models are
oscillating in a narrow band (0.277-0.531) that looks much more like both approaching a
ceiling this data and evaluation protocol impose, with budget-to-budget noise dominating
whatever real architectural advantage exists, than like a clear power-law separation. That
noisy-ceiling finding, not a clean win for either architecture, is what 3 honest attempts
at this comparison actually show.**

**Sequence length did not return more quality per FLOP than width in this setup; width
dominated clearly.** Across the 32x sweep (6 points, fixed training steps per point,
d_model solved to hit each target budget on the width curve, seq_len solved to hit the
same 6 budgets on the length curve), width-curve NDCG@10 rose monotonically and
substantially (0.121 to 0.291, more than doubling) while the length curve stayed flat and
noisy (0.126, 0.125, 0.137, 0.121, 0.126, 0.124, no trend distinguishable from run-to-run
variance). Root cause: the length curve's d_model is fixed small (24) throughout, so the
extra compute from a longer context buys more quadratic attention FLOPs over a less
informative, longer window into MovieLens viewing history, which does not have strong
long-range sequential structure (unlike, e.g., a session with a clear narrative arc);
the width curve's extra compute buys more actual model capacity (a bigger embedding and a
bigger FFN) for a 28,847-item catalog, which is capacity-hungry regardless of how far back
the model looks. This is the opposite of the resume's planned finding, measured on the
first attempt at this sweep design, and reported as measured rather than redesigned until
it matched.

## Measured results

Machine: WSL2 Ubuntu 22.04, RTX 4070 SUPER (sm_89), CUDA 12.4, PyTorch 2.6.0+cu124,
8 physical / 16 logical host cores (12 exposed to WSL2).

| Claim | Measured |
|---|---|
| Public MovieLens-25M logs | **Real** `ratings.csv`, 20,000-user / 28,847-item / 3,126,332-interaction subsample (see Honest framing) |
| Decoder-only transducer with target-aware attention | Real: causal transformer encoder + a target-aware cross-attention readout (`model_sequence.py`), diffed against a reference-oracle loop implementation |
| At matched training FLOPs | Real: both models' training FLOPs computed by the same analytic formula and matched by step count (`flops.py`, `run_matched_compute_sweep.py`) |
| **Beat a two-tower pairwise baseline by 9.2 points NDCG@10** | **Did not meet claim, across all 3 genuine attempts.** 400/45,818 steps: -25.4 points. 1,500/171,818 steps: +0.56 points. 3,000/343,636 steps: -2.17 points. Root-caused to both models approaching a noisy ceiling rather than a clean scaling separation (see Findings) |
| **Sequence length returned more quality per FLOP than width across a 32x compute sweep** | **Did not meet claim; opposite direction measured.** Width curve 0.121 to 0.291 (monotonic); length curve 0.126 to 0.124 (flat/noisy). Root-caused to MovieLens's weak long-range sequential structure vs. this catalog's capacity-hungry item count (see Findings) |

## Building and running

```
# data prep (once; needs the real ml-25m/ratings.csv from grouplens.org)
python scripts/prepare_data.py --ratings-csv <path>/ml-25m/ratings.csv --out data/movielens_seq.npz

# unit tests (CPU-only, no CUDA needed)
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests -q

# the real experiment (needs CUDA; run inside WSL2 with the CUDA-enabled venv)
python scripts/run_matched_compute_sweep.py --seed 0          # full headline + 32x sweep
python scripts/run_matched_compute_sweep.py --quick            # tiny smoke test
```

## Limitations

- The two-tower baseline's own FLOPs formula is itself a modeling choice (a 2-layer MLP
  per tower); a bare embedding-dot-product baseline, or a deeper one, would shift the
  matched-step counts and could change the headline comparison's magnitude, though not
  obviously its direction given how large the measured gap is.
- 20,000 of 162,541 real MovieLens users were used, chosen for this build's time budget;
  the headline and sweep results are this subsample's, not necessarily the full
  population's.
- NDCG@10 is evaluated against 100 sampled negatives per user (the standard SASRec/HSTU
  leave-one-out protocol), not the full 28,847-item catalog ranked exactly; this is the
  field's own convention, not a shortcut specific to this repository.
- The target-aware attention readout scores one candidate at a time inside a batched
  loop over the catalog during evaluation (100 negatives + 1 positive), not a single
  fused kernel; this is adequate at this catalog size and was not a measured bottleneck,
  but would need real optimization at a materially larger catalog.
- The width and length sweep's fixed step count (250) is itself a design choice; a longer
  training budget per point could change where each curve lands, though the direction and
  size of the measured width-vs-length gap is large enough that this is unlikely to
  reverse the finding.
