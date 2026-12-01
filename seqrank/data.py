"""Leave-one-out splitting and batch sampling over the real MovieLens-25M sequences
written by scripts/prepare_data.py. Item ids are shifted by +1 everywhere a model sees
them, so index 0 is free to mean "pad" (model_sequence.PAD_IDX); this module is the only
place that shift happens.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Dataset:
    train_seqs: list  # per user, np.int32 array of raw (unshifted) item ids
    val_target: np.ndarray  # per user, raw item id
    test_target: np.ndarray  # per user, raw item id
    full_sets: list  # per user, python set of every raw item id this user ever touched
    n_items: int

    def __post_init__(self):
        self.eligible_users = np.array([u for u in range(self.n_users) if len(self.train_seqs[u]) >= 2])

    @property
    def n_users(self) -> int:
        return len(self.train_seqs)


def load_dataset(npz_path: str) -> Dataset:
    data = np.load(npz_path, allow_pickle=True)
    sequences = data["sequences"]
    n_items = int(data["n_items"])

    train_seqs, val_target, test_target, full_sets = [], [], [], []
    for seq in sequences:
        seq = np.asarray(seq, dtype=np.int32)
        train_seqs.append(seq[:-2])
        val_target.append(int(seq[-2]))
        test_target.append(int(seq[-1]))
        full_sets.append(set(int(x) for x in seq))
    return Dataset(train_seqs, np.array(val_target), np.array(test_target), full_sets, n_items)


def _window(seq: np.ndarray, end: int, seq_len: int) -> np.ndarray:
    """Right-aligned window of seq[:end] of length seq_len, left-padded with 0 (raw ids
    are shifted by +1 here, so 0 is always free for padding)."""
    out = np.zeros(seq_len, dtype=np.int64)
    start = max(0, end - seq_len)
    window = seq[start:end] + 1
    out[seq_len - len(window):] = window
    return out


def sample_training_batch(ds: Dataset, batch_size: int, seq_len: int, rng: np.random.Generator):
    histories = np.zeros((batch_size, seq_len), dtype=np.int64)
    pos = np.zeros(batch_size, dtype=np.int64)
    neg = np.zeros(batch_size, dtype=np.int64)
    user_ids = rng.choice(ds.eligible_users, size=batch_size)

    for b in range(batch_size):
        u = int(user_ids[b])
        seq = ds.train_seqs[u]
        t = rng.integers(1, len(seq))  # predict seq[t] from seq[:t]
        histories[b] = _window(seq, t, seq_len)
        pos[b] = seq[t] + 1

    # Vectorized negative sampling: draw a candidate for every row at once, then only
    # redraw the (rare) rows that collided with something the user actually touched.
    neg_raw = rng.integers(0, ds.n_items, size=batch_size)
    for b in range(batch_size):
        while neg_raw[b] in ds.full_sets[int(user_ids[b])]:
            neg_raw[b] = rng.integers(0, ds.n_items)
    neg = neg_raw + 1
    return user_ids, histories, pos, neg


def build_eval_batch(ds: Dataset, split: str, seq_len: int, n_negatives: int, rng: np.random.Generator,
                      max_users: int | None = None):
    """split: 'val' uses train_seqs as history and val_target as the positive; 'test'
    appends val_target to the history (it is now observed) and uses test_target."""
    user_pool = np.arange(ds.n_users)
    if max_users is not None and max_users < ds.n_users:
        user_pool = rng.choice(user_pool, size=max_users, replace=False)

    histories = np.zeros((len(user_pool), seq_len), dtype=np.int64)
    user_ids = np.zeros(len(user_pool), dtype=np.int64)
    candidates = np.zeros((len(user_pool), 1 + n_negatives), dtype=np.int64)

    for row, u in enumerate(user_pool):
        seq = ds.train_seqs[u]
        if split == "test":
            seq = np.append(seq, ds.val_target[u])
            positive = ds.test_target[u]
        else:
            positive = ds.val_target[u]
        histories[row] = _window(seq, len(seq), seq_len)
        user_ids[row] = u
        candidates[row, 0] = positive + 1
        chosen: set[int] = set()
        negs_chosen = 0
        while negs_chosen < n_negatives:
            cand = int(rng.integers(0, ds.n_items))
            if cand not in ds.full_sets[u] and cand != positive and cand not in chosen:
                candidates[row, 1 + negs_chosen] = cand + 1
                chosen.add(cand)
                negs_chosen += 1
    return user_ids, histories, candidates  # position 0 of candidates is always the positive
