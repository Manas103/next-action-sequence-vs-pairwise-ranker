"""A decoder-only sequence transducer over a user's chronological action history, with a
target-aware attention readout: scoring a candidate item attends the candidate against
every position in the history directly, rather than compressing the history into one
fixed pooled vector first and then dot-producting it against the candidate (what the
two-tower baseline in model_two_tower.py does). HSTU-inspired (Zhai et al., ICML 2024,
"Actions Speak Louder than Words"), not a literal reimplementation of Meta's
trillion-parameter HSTU; this is a plain causal transformer encoder plus a target-aware
cross-attention head, sized so the FLOPs formula in flops.py applies exactly: each
block's self-attention QKVO projections cost 4*d^2 parameters and its 4x-expansion FFN
costs 8*d^2, both counted by flops.seq_transducer_params.
"""
from __future__ import annotations

import math

import torch
from torch import nn

PAD_IDX = 0


class CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, bias=False)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model, bias=False),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model, bias=False),
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(x, x, x, attn_mask=causal_mask, key_padding_mask=key_padding_mask, need_weights=False)
        x = self.ln1(x + attn_out)
        x = self.ln2(x + self.ffn(x))
        return x


class SequenceTransducer(nn.Module):
    def __init__(self, n_items: int, d_model: int, n_layers: int, n_heads: int, seq_len: int):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.item_emb = nn.Embedding(n_items + 1, d_model, padding_idx=PAD_IDX)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList([CausalBlock(d_model, n_heads) for _ in range(n_layers)])
        self.register_buffer("causal_mask", torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool())

    def encode(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """history: (B, T) item indices, 0 = pad. Returns (H, padding_mask)."""
        B, T = history.shape
        positions = torch.arange(T, device=history.device).unsqueeze(0).expand(B, T)
        x = self.item_emb(history) + self.pos_emb(positions)
        padding_mask = history == PAD_IDX
        for block in self.blocks:
            x = block(x, self.causal_mask[:T, :T], padding_mask)
        return x, padding_mask

    def score_candidates(self, H: torch.Tensor, padding_mask: torch.Tensor, candidate_ids: torch.Tensor) -> torch.Tensor:
        """H: (B, T, D), candidate_ids: (B, K). Returns (B, K) scores via target-aware
        attention: each candidate attends over the full history, not a pooled summary."""
        cand_emb = self.item_emb(candidate_ids)  # (B, K, D)
        logits = torch.bmm(cand_emb, H.transpose(1, 2)) / math.sqrt(self.d_model)  # (B, K, T)
        logits = logits.masked_fill(padding_mask.unsqueeze(1), float("-inf"))
        weights = torch.softmax(logits, dim=-1)
        context = torch.bmm(weights, H)  # (B, K, D)
        return (context * cand_emb).sum(-1)

    def forward(self, history: torch.Tensor, candidate_ids: torch.Tensor) -> torch.Tensor:
        H, padding_mask = self.encode(history)
        return self.score_candidates(H, padding_mask, candidate_ids)
