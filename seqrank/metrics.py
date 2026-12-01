"""NDCG@10 over a (positive, 100-negative) candidate set, the standard leave-one-out
sequential-recommendation evaluation protocol (SASRec, HSTU). Position 0 of each row of
`candidates`/`scores` is always the true positive (see data.build_eval_batch)."""
from __future__ import annotations

import numpy as np


def ndcg_at_k(scores: np.ndarray, k: int = 10) -> float:
    """scores: (B, C) model scores for each row's candidate set; column 0 is the true
    positive in every row. Returns mean NDCG@k over the batch."""
    ranks = (-scores).argsort(axis=1)
    position_of_positive = np.where(ranks == 0)[1]
    ndcg = np.where(position_of_positive < k, 1.0 / np.log2(position_of_positive + 2.0), 0.0)
    return float(ndcg.mean())
