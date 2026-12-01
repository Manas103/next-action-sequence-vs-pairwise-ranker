"""The baseline: a two-tower model with one embedding table per user and one per item,
each run through its own 2-layer MLP (the realistic version of "two-tower pairwise
ranker": production two-tower rankers are not literally a bare embedding dot product,
they project through a small tower first), scored by a plain dot product on the two
towers' outputs, and trained with a pairwise BPR loss. This is "pairwise" in the literal
sense the project title uses it: no sequence, no attention, no target-conditioning, just
two independent towers and a dot product, which is also why it is so much cheaper per
step than the sequence transducer (flops.two_tower_flops_per_step) even with the MLPs.
"""
from __future__ import annotations

import torch
from torch import nn


class TwoTowerBPR(nn.Module):
    def __init__(self, n_users: int, n_items: int, d_model: int):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, d_model)
        self.item_emb = nn.Embedding(n_items + 1, d_model, padding_idx=0)
        self.user_mlp = nn.Sequential(nn.Linear(d_model, d_model, bias=False), nn.ReLU(),
                                       nn.Linear(d_model, d_model, bias=False))
        self.item_mlp = nn.Sequential(nn.Linear(d_model, d_model, bias=False), nn.ReLU(),
                                       nn.Linear(d_model, d_model, bias=False))

    def score(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        u = self.user_mlp(self.user_emb(user_ids))
        if item_ids.dim() == 1:
            i = self.item_mlp(self.item_emb(item_ids))
            return (u * i).sum(-1)
        i = self.item_mlp(self.item_emb(item_ids))  # (B, K, D)
        return torch.bmm(i, u.unsqueeze(-1)).squeeze(-1)
