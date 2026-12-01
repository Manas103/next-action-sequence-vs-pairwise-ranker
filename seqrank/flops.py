"""An analytic training-FLOPs counter, in the same spirit as Kaplan et al. and the
Chinchilla scaling-law papers: a closed-form estimate from architecture hyperparameters,
not a profiler measurement. This is what "matched training FLOPs" means throughout this
repo: both models are trained for exactly as many steps as make their own estimated
total reach the same shared budget, not the same wall-clock time or step count.

Convention: forward FLOPs per non-embedding parameter-token pair is 2 (one multiply, one
add); total training (forward + backward) is 3x forward (backward costs roughly 2x
forward), following the standard "6N" convention for a transformer's non-embedding
compute. Embedding-table lookups are excluded (a memory gather, not a FLOP), which is
also the Kaplan et al. convention and the reason this formula is called "non-embedding".
"""
from __future__ import annotations

TRAIN_OVER_FORWARD = 3.0


def seq_transducer_params(d_model: int, n_layers: int) -> int:
    """QKVO projections (4*d^2) + a 4x-expansion FFN (8*d^2) per layer, plus one
    target-aware attention readout projection (2*d^2)."""
    per_layer = 12 * d_model * d_model
    return n_layers * per_layer + 2 * d_model * d_model


def seq_transducer_flops_per_sequence(d_model: int, n_layers: int, seq_len: int) -> float:
    """Forward FLOPs for one sequence: a linear term (2*N per token) plus the
    attention mechanism's quadratic-in-context term (2*n_layers*d_model per token per
    position attended, summed over the T x T attention matrix)."""
    n_params = seq_transducer_params(d_model, n_layers)
    linear_term = seq_len * 2 * n_params
    quadratic_term = 2 * n_layers * d_model * seq_len * seq_len
    forward = linear_term + quadratic_term
    return forward * TRAIN_OVER_FORWARD


def seq_transducer_flops_per_step(d_model: int, n_layers: int, seq_len: int, batch_size: int) -> float:
    return seq_transducer_flops_per_sequence(d_model, n_layers, seq_len) * batch_size


def two_tower_params(d_model: int) -> int:
    """Each tower is a 2-layer d->d MLP (no bias): 2*d^2 per layer, 4*d^2 per tower."""
    return 2 * (4 * d_model * d_model)


def two_tower_flops_per_step(d_model: int, batch_size: int) -> float:
    """A BPR triple runs the user tower once and the item tower twice (positive and
    negative item), plus two cheap d-length dot products; no sequence length and no
    quadratic attention term, which is the structural reason this baseline is so much
    cheaper per step than the sequence transducer even though both now have MLP towers
    of comparable per-layer cost."""
    user_tower_params = 4 * d_model * d_model
    item_tower_params = 4 * d_model * d_model
    forward_per_triple = 2 * user_tower_params + 2 * (2 * item_tower_params) + 4 * d_model
    return forward_per_triple * TRAIN_OVER_FORWARD * batch_size


def steps_for_budget(flops_per_step: float, budget: float) -> int:
    return max(1, round(budget / flops_per_step))
