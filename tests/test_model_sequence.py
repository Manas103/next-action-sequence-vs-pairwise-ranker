import torch

from seqrank.model_sequence import SequenceTransducer


def _reference_score_candidates(model, history, candidate_ids):
    """Independent, loop-based reimplementation of target-aware attention: no batched
    bmm, one history position and one candidate at a time, same math."""
    with torch.no_grad():
        H, pad = model.encode(history)
    B, T, D = H.shape
    K = candidate_ids.shape[1]
    out = torch.zeros(B, K)
    for b in range(B):
        for k in range(K):
            cand_emb = model.item_emb(candidate_ids[b, k])
            logits = torch.zeros(T)
            for t in range(T):
                if pad[b, t]:
                    logits[t] = float("-inf")
                else:
                    logits[t] = torch.dot(H[b, t], cand_emb) / (D ** 0.5)
            weights = torch.softmax(logits, dim=0)
            context = torch.zeros(D)
            for t in range(T):
                context += weights[t] * H[b, t]
            out[b, k] = torch.dot(context, cand_emb)
    return out


def test_score_candidates_matches_reference_oracle():
    torch.manual_seed(0)
    model = SequenceTransducer(n_items=50, d_model=16, n_layers=2, n_heads=2, seq_len=8)
    model.eval()
    history = torch.tensor([[0, 0, 3, 7, 12, 9, 1, 5], [4, 6, 8, 2, 0, 0, 0, 11]])
    candidates = torch.tensor([[1, 2, 3], [10, 20, 30]])
    with torch.no_grad():
        H, pad = model.encode(history)
        fast = model.score_candidates(H, pad, candidates)
    slow = _reference_score_candidates(model, history, candidates)
    assert torch.allclose(fast, slow, atol=1e-5)


def test_padding_positions_get_zero_attention_weight():
    torch.manual_seed(1)
    model = SequenceTransducer(n_items=30, d_model=8, n_layers=1, n_heads=2, seq_len=6)
    model.eval()
    history = torch.tensor([[0, 0, 0, 4, 5, 6]])
    with torch.no_grad():
        H, pad = model.encode(history)
    cand_emb = model.item_emb(torch.tensor([7]))
    logits = (H[0] @ cand_emb.squeeze(0)) / (model.d_model ** 0.5)
    logits = logits.masked_fill(pad[0], float("-inf"))
    weights = torch.softmax(logits, dim=0)
    assert torch.allclose(weights[:3], torch.zeros(3), atol=1e-6)
    assert weights[3:].sum().item() > 0.999


def test_causal_mask_blocks_future_positions():
    """Changing the last token of a history must not change the hidden state at an
    earlier position (causal: a position can only attend to itself and the past)."""
    torch.manual_seed(2)
    model = SequenceTransducer(n_items=40, d_model=8, n_layers=2, n_heads=2, seq_len=5)
    model.eval()
    history_a = torch.tensor([[1, 2, 3, 4, 5]])
    history_b = torch.tensor([[1, 2, 3, 4, 99 % 40]])
    with torch.no_grad():
        H_a, _ = model.encode(history_a)
        H_b, _ = model.encode(history_b)
    assert torch.allclose(H_a[0, :4], H_b[0, :4], atol=1e-5)


def test_encode_output_shape():
    model = SequenceTransducer(n_items=100, d_model=16, n_layers=2, n_heads=4, seq_len=10)
    history = torch.randint(0, 101, (5, 10))
    H, pad = model.encode(history)
    assert H.shape == (5, 10, 16)
    assert pad.shape == (5, 10)
