"""The full matched-training-FLOPs experiment in three parts, all against the same
real MovieLens-25M-derived dataset (data/movielens_seq.npz):

1. Headline: the sequence transducer vs the two-tower pairwise baseline at one matched
   FLOPs budget.
2. A 32x compute sweep of the sequence transducer's own architecture, two ways to spend
   the same extra compute: width (d_model, fixed seq_len) vs length (seq_len, fixed
   d_model), each at a fixed step count so only the architecture size changes.
3. NDCG@10 is evaluated on the held-out test split for every run.

Usage: python scripts/run_matched_compute_sweep.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from seqrank.data import build_eval_batch, load_dataset, sample_training_batch
from seqrank.flops import (seq_transducer_flops_per_step, steps_for_budget, two_tower_flops_per_step)
from seqrank.metrics import ndcg_at_k
from seqrank.model_sequence import SequenceTransducer
from seqrank.model_two_tower import TwoTowerBPR

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 256
EVAL_USERS = 2000
EVAL_NEGATIVES = 100


def train_sequence(ds, d_model, n_layers, n_heads, seq_len, n_steps, seed, log_every=0):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = SequenceTransducer(ds.n_items, d_model, n_layers, n_heads, seq_len).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(n_steps):
        _, hist, pos, neg = sample_training_batch(ds, BATCH_SIZE, seq_len, rng)
        hist_t = torch.tensor(hist, device=DEVICE)
        pos_t = torch.tensor(pos, device=DEVICE).unsqueeze(1)
        neg_t = torch.tensor(neg, device=DEVICE).unsqueeze(1)
        H, pad = model.encode(hist_t)
        pos_score = model.score_candidates(H, pad, pos_t).squeeze(1)
        neg_score = model.score_candidates(H, pad, neg_t).squeeze(1)
        loss = -torch.log(torch.sigmoid(pos_score - neg_score) + 1e-8).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if log_every and step % log_every == 0:
            print(f"    step {step}/{n_steps} loss={loss.item():.4f}", file=sys.stderr)
    return model


def eval_sequence(ds, model, seq_len, seed):
    rng = np.random.default_rng(seed)
    _, hist, candidates = build_eval_batch(ds, "test", seq_len, EVAL_NEGATIVES, rng, max_users=EVAL_USERS)
    hist_t = torch.tensor(hist, device=DEVICE)
    cand_t = torch.tensor(candidates, device=DEVICE)
    model.eval()
    with torch.no_grad():
        H, pad = model.encode(hist_t)
        scores = model.score_candidates(H, pad, cand_t).cpu().numpy()
    return ndcg_at_k(scores, k=10)


def train_two_tower(ds, d_model, n_steps, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = TwoTowerBPR(ds.n_users, ds.n_items, d_model).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(n_steps):
        user_ids, _, pos, neg = sample_training_batch(ds, BATCH_SIZE, 1, rng)
        u_t = torch.tensor(user_ids, device=DEVICE)
        pos_t = torch.tensor(pos, device=DEVICE)
        neg_t = torch.tensor(neg, device=DEVICE)
        pos_score = model.score(u_t, pos_t)
        neg_score = model.score(u_t, neg_t)
        loss = -torch.log(torch.sigmoid(pos_score - neg_score) + 1e-8).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return model


def eval_two_tower(ds, model, seed):
    rng = np.random.default_rng(seed)
    user_ids, _, candidates = build_eval_batch(ds, "test", 1, EVAL_NEGATIVES, rng, max_users=EVAL_USERS)
    u_t = torch.tensor(user_ids, device=DEVICE)
    cand_t = torch.tensor(candidates, device=DEVICE)
    model.eval()
    with torch.no_grad():
        u = model.user_mlp(model.user_emb(u_t)).unsqueeze(1)  # (B,1,D)
        i = model.item_mlp(model.item_emb(cand_t))  # (B,K,D)
        scores = (i * u).sum(-1).cpu().numpy()
    return ndcg_at_k(scores, k=10)


def nearest_d_model(target_flops_per_step, fixed_seq_len, n_layers, n_heads, batch_size, d_grid):
    best = min(d_grid, key=lambda d: abs(seq_transducer_flops_per_step(d, n_layers, fixed_seq_len, batch_size) - target_flops_per_step))
    return best


def nearest_seq_len(target_flops_per_step, fixed_d_model, n_layers, batch_size, t_grid):
    best = min(t_grid, key=lambda t: abs(seq_transducer_flops_per_step(fixed_d_model, n_layers, t, batch_size) - target_flops_per_step))
    return best


def run_headline(ds, n_steps_seq: int, seed: int) -> dict:
    d_model, n_layers, n_heads, seq_len = 64, 2, 4, 50
    seq_fps = seq_transducer_flops_per_step(d_model, n_layers, seq_len, BATCH_SIZE)
    budget = seq_fps * n_steps_seq

    t0 = time.time()
    seq_model = train_sequence(ds, d_model, n_layers, n_heads, seq_len, n_steps_seq, seed)
    seq_ndcg = eval_sequence(ds, seq_model, seq_len, seed + 1)
    seq_wall = time.time() - t0

    tt_fps = two_tower_flops_per_step(d_model, BATCH_SIZE)
    n_steps_tt = steps_for_budget(tt_fps, budget)
    t0 = time.time()
    tt_model = train_two_tower(ds, d_model, n_steps_tt, seed)
    tt_ndcg = eval_two_tower(ds, tt_model, seed + 1)
    tt_wall = time.time() - t0

    return {
        "matched_training_flops": budget,
        "sequence": {"d_model": d_model, "n_layers": n_layers, "n_heads": n_heads, "seq_len": seq_len,
                     "n_steps": n_steps_seq, "flops_per_step": seq_fps, "ndcg_at_10": seq_ndcg, "wall_seconds": seq_wall},
        "two_tower": {"d_model": d_model, "n_steps": n_steps_tt, "flops_per_step": tt_fps,
                      "ndcg_at_10": tt_ndcg, "wall_seconds": tt_wall},
        "ndcg_point_gain_sequence_over_two_tower": round(100 * (seq_ndcg - tt_ndcg), 2),
    }


def run_width_vs_length_sweep(ds, n_steps: int, n_points: int, seed: int) -> dict:
    n_layers, n_heads = 2, 4
    width_fixed_seq_len = 20
    length_fixed_d_model = 24

    base_d = 24
    base_flops = seq_transducer_flops_per_step(base_d, n_layers, width_fixed_seq_len, BATCH_SIZE)
    budgets = [base_flops * (2 ** k) for k in range(n_points)]  # n_points-1 doublings

    d_grid = list(range(16, 513, 4))
    t_grid = list(range(10, 801, 2))

    width_rows, length_rows = [], []
    for i, budget in enumerate(budgets):
        d = nearest_d_model(budget, width_fixed_seq_len, n_layers, n_heads, BATCH_SIZE, d_grid)
        d = (d // n_heads) * n_heads or n_heads
        actual_flops = seq_transducer_flops_per_step(d, n_layers, width_fixed_seq_len, BATCH_SIZE) * n_steps
        model = train_sequence(ds, d, n_layers, n_heads, width_fixed_seq_len, n_steps, seed + 10 + i)
        ndcg = eval_sequence(ds, model, width_fixed_seq_len, seed + 1000 + i)
        width_rows.append({"budget_point": i, "d_model": d, "seq_len": width_fixed_seq_len,
                            "n_steps": n_steps, "actual_training_flops": actual_flops, "ndcg_at_10": ndcg})

        t = nearest_seq_len(budget, length_fixed_d_model, n_layers, BATCH_SIZE, t_grid)
        actual_flops_t = seq_transducer_flops_per_step(length_fixed_d_model, n_layers, t, BATCH_SIZE) * n_steps
        model2 = train_sequence(ds, length_fixed_d_model, n_layers, n_heads, t, n_steps, seed + 2000 + i)
        ndcg2 = eval_sequence(ds, model2, t, seed + 3000 + i)
        length_rows.append({"budget_point": i, "d_model": length_fixed_d_model, "seq_len": t,
                             "n_steps": n_steps, "actual_training_flops": actual_flops_t, "ndcg_at_10": ndcg2})

    return {"target_budgets": budgets, "width_curve": width_rows, "length_curve": length_rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="tiny step counts, for a smoke test")
    parser.add_argument("--headline-steps", type=int, default=0, help="run only the headline comparison at this many sequence-model steps")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    ds = load_dataset(str(Path(__file__).resolve().parent.parent / "data" / "movielens_seq.npz"))
    print(f"loaded dataset: {ds.n_users} users, {ds.n_items} items", file=sys.stderr)

    if args.quick:
        headline = run_headline(ds, n_steps_seq=5, seed=args.seed)
        sweep = run_width_vs_length_sweep(ds, n_steps=5, n_points=3, seed=args.seed)
    elif args.headline_steps:
        headline = run_headline(ds, n_steps_seq=args.headline_steps, seed=args.seed)
        sweep = None
    else:
        headline = run_headline(ds, n_steps_seq=400, seed=args.seed)
        sweep = run_width_vs_length_sweep(ds, n_steps=250, n_points=6, seed=args.seed)

    print(json.dumps({"headline": headline, "width_vs_length_sweep": sweep}, indent=2))


if __name__ == "__main__":
    main()
