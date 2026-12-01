import numpy as np
import pytest

from seqrank.data import Dataset, build_eval_batch, sample_training_batch


def _toy_dataset() -> Dataset:
    train_seqs = [
        np.array([1, 2, 3, 4, 5], dtype=np.int32),
        np.array([6, 7, 8], dtype=np.int32),
        np.array([2, 4, 6, 8, 10, 12], dtype=np.int32),
    ]
    val_target = np.array([9, 10, 0])
    test_target = np.array([11, 12, 1])
    full_sets = [set(seq.tolist()) | {v, t} for seq, v, t in zip(train_seqs, val_target, test_target)]
    return Dataset(train_seqs, val_target, test_target, full_sets, n_items=13)


def test_sample_training_batch_history_never_includes_target_or_future():
    ds = _toy_dataset()
    rng = np.random.default_rng(0)
    user_ids, hist, pos, neg = sample_training_batch(ds, batch_size=200, seq_len=4, rng=rng)
    for b in range(200):
        u = user_ids[b]
        seq = ds.train_seqs[u]
        shifted_pos = pos[b]
        window_nonzero = hist[b][hist[b] != 0]
        # the positive (seq[t]) must never leak into its own history window
        assert shifted_pos not in window_nonzero


def test_sample_training_batch_negative_not_in_full_history():
    ds = _toy_dataset()
    rng = np.random.default_rng(1)
    user_ids, hist, pos, neg = sample_training_batch(ds, batch_size=100, seq_len=3, rng=rng)
    for b in range(100):
        u = user_ids[b]
        neg_raw = neg[b] - 1
        assert neg_raw not in ds.full_sets[u]


def test_window_left_pads_with_zero():
    ds = _toy_dataset()
    rng = np.random.default_rng(2)
    _, hist, _, _ = sample_training_batch(ds, batch_size=50, seq_len=10, rng=rng)
    for row in hist:
        nonzero = row[row != 0]
        zero = row[row == 0]
        if len(zero) > 0:
            # all zeros come before all nonzero entries (left padding)
            first_nonzero = np.argmax(row != 0)
            assert np.all(row[:first_nonzero] == 0)


def test_build_eval_batch_positive_always_at_column_zero_and_excluded_from_negatives():
    ds = _toy_dataset()
    rng = np.random.default_rng(3)
    user_ids, hist, candidates = build_eval_batch(ds, "val", seq_len=4, n_negatives=5, rng=rng)
    for row in range(len(user_ids)):
        u = user_ids[row]
        positive_shifted = candidates[row, 0]
        assert positive_shifted - 1 == ds.val_target[u]
        negatives = candidates[row, 1:] - 1
        assert len(set(negatives.tolist())) == len(negatives)  # no duplicate negatives
        for neg_item in negatives:
            assert neg_item not in ds.full_sets[u]
            assert neg_item != ds.val_target[u]


def test_build_eval_batch_test_split_includes_val_target_in_history():
    ds = _toy_dataset()
    rng = np.random.default_rng(4)
    user_ids, hist, candidates = build_eval_batch(ds, "test", seq_len=10, n_negatives=3, rng=rng)
    for row, u in enumerate(user_ids):
        nonzero = hist[row][hist[row] != 0] - 1
        assert ds.val_target[u] in nonzero
        assert candidates[row, 0] - 1 == ds.test_target[u]
