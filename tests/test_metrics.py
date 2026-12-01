import numpy as np

from seqrank.metrics import ndcg_at_k


def _reference_ndcg_at_k(scores: np.ndarray, k: int = 10) -> float:
    """Independent, loop-based reimplementation: no argsort trick, just a per-row
    linear scan counting how many candidates beat the positive (column 0)."""
    total = 0.0
    for row in scores:
        positive_score = row[0]
        rank = int(np.sum(row > positive_score))  # 0-indexed rank of the positive
        total += 1.0 / np.log2(rank + 2.0) if rank < k else 0.0
    return total / len(scores)


def test_ndcg_perfect_when_positive_is_top_scored():
    scores = np.array([[5.0, 1.0, 2.0, 3.0]])
    assert ndcg_at_k(scores, k=10) == 1.0


def test_ndcg_zero_when_positive_ranked_beyond_k():
    scores = np.zeros((1, 15))
    scores[0, 1:] = np.arange(14, 0, -1)  # positions 1..14 all score higher than position 0
    scores[0, 0] = -1.0
    assert ndcg_at_k(scores, k=10) == 0.0


def test_ndcg_matches_reference_oracle_on_random_batches():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(200, 101))
    fast = ndcg_at_k(scores, k=10)
    slow = _reference_ndcg_at_k(scores, k=10)
    assert np.isclose(fast, slow, atol=1e-9)


def test_ndcg_matches_reference_oracle_on_a_second_seed():
    rng = np.random.default_rng(1)
    scores = rng.normal(size=(50, 51))
    fast = ndcg_at_k(scores, k=10)
    slow = _reference_ndcg_at_k(scores, k=10)
    assert np.isclose(fast, slow, atol=1e-9)
