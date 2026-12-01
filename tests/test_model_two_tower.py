import torch

from seqrank.model_two_tower import TwoTowerBPR


def test_score_matches_manual_dot_product():
    torch.manual_seed(0)
    model = TwoTowerBPR(n_users=10, n_items=20, d_model=4)
    model.eval()
    user_ids = torch.tensor([1, 2, 3])
    item_ids = torch.tensor([5, 6, 7])
    with torch.no_grad():
        fast = model.score(user_ids, item_ids)
        u = model.user_mlp(model.user_emb(user_ids))
        i = model.item_mlp(model.item_emb(item_ids))
        manual = (u * i).sum(-1)
    assert torch.allclose(fast, manual, atol=1e-6)


def test_score_batched_candidates_matches_per_item_loop():
    torch.manual_seed(1)
    model = TwoTowerBPR(n_users=10, n_items=20, d_model=4)
    model.eval()
    user_ids = torch.tensor([0, 1])
    candidates = torch.tensor([[1, 2, 3], [4, 5, 6]])
    with torch.no_grad():
        batched = model.score(user_ids, candidates)
        loop = torch.zeros(2, 3)
        for b in range(2):
            for k in range(3):
                loop[b, k] = model.score(user_ids[b:b + 1], candidates[b, k:k + 1])[0]
    assert torch.allclose(batched, loop, atol=1e-6)
