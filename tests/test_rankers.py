"""Pairwise/ListNet losses, padded batches, deterministic smoke training."""
import numpy as np
import pandas as pd
import torch

from src.evaluation import evaluate_split
from src.torch_rankers import (
    build_padded,
    fit_scaler,
    listnet_loss,
    padded_scores_to_row_scores,
    pairwise_logistic_loss,
    train_listnet,
    train_pairwise_logistic,
)

FCOLS = ["f1", "f2", "f3"]


def _toy_ranking(n_queries: int, q_offset: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for qi in range(n_queries):
        qid = f"Q{q_offset + qi:03d}"
        for ci in range(5):
            rel = 3 if (ci + qi) % 5 == 0 else (2 if (ci + qi) % 3 == 0 else (1 if (ci + qi) % 2 == 0 else 0))
            rows.append(
                {
                    "query_id": qid, "item_id": f"{qid}-{ci}", "bm25_rank": ci + 1, "rel": rel,
                    "f1": rel + rng.normal(0, 0.5), "f2": rng.normal(), "f3": rel * 0.5 + rng.normal(0, 0.7),
                }
            )
    return pd.DataFrame(rows)


def _val_metric(df_val: pd.DataFrame):
    rel_lookup = {qid: dict(zip(g["item_id"], g["rel"])) for qid, g in df_val.groupby("query_id")}
    ideal = {qid: sorted([float(v) for v in d.values()], reverse=True) for qid, d in rel_lookup.items()}
    total = {qid: int(sum(1 for v in d.values() if v >= 2)) for qid, d in rel_lookup.items()}
    popularity = {iid: 0.5 for iid in df_val["item_id"]}

    def fn(cand, scores):
        per = evaluate_split(cand, scores, rel_lookup, ideal, total, popularity)
        return float(np.mean(per["ndcg10"]))

    return fn


def test_pairwise_logistic_loss_orders_pairs_and_ignores_invalid():
    grades = torch.tensor([[3.0, 2.0, 0.0]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    good = torch.tensor([[2.0, 1.0, 0.0]])
    bad = -good
    assert float(pairwise_logistic_loss(good, grades, mask)) < float(pairwise_logistic_loss(bad, grades, mask))
    flat_grades = torch.zeros(1, 3)
    assert float(pairwise_logistic_loss(good, flat_grades, mask)) == 0.0
    # masked padding with a high grade must not create pairs
    grades_pad = torch.tensor([[3.0, 0.0, 9.0]])
    mask_pad = torch.tensor([[True, True, False]])
    with_pad = torch.tensor([[2.0, 0.0, 99.0]])
    without_pad = torch.tensor([[2.0, 0.0, 0.0]])
    assert torch.allclose(
        pairwise_logistic_loss(with_pad, grades_pad, mask_pad),
        pairwise_logistic_loss(without_pad, grades_pad, mask_pad),
    )


def test_listnet_loss_prefers_target_order_and_ignores_padding():
    grades = torch.tensor([[3.0, 1.0, 0.0]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    good = torch.tensor([[3.0, 1.0, 0.0]])
    bad = -good
    assert float(listnet_loss(good, grades, mask)) < float(listnet_loss(bad, grades, mask))
    # perfect score order is far better than the reversed one
    assert float(listnet_loss(good, grades, mask)) < 0.5
    # padding: changing padded logits/grades leaves loss unchanged
    mask_pad = torch.tensor([[True, True, False]])
    g2 = torch.tensor([[3.0, 1.0, 0.0]])
    s_a = torch.tensor([[2.0, 0.5, 100.0]])
    s_b = torch.tensor([[2.0, 0.5, -100.0]])
    assert torch.allclose(listnet_loss(s_a, g2, mask_pad), listnet_loss(s_b, g2, mask_pad))


def test_build_padded_shapes_mask_and_roundtrip():
    train_df = _toy_ranking(6, 0, seed=1)
    val_df = _toy_ranking(3, 100, seed=2)
    scaler = fit_scaler(train_df, FCOLS)
    tr = build_padded(train_df, FCOLS, scaler)
    va = build_padded(val_df, FCOLS, scaler)
    assert tr["X"].shape == (6, 5, 3)
    assert tr["mask"].shape == (6, 5) and tr["mask"].all()
    assert tr["qids"] == [f"Q{i:03d}" for i in range(6)]
    assert len(tr["row_order"]) == 6
    # padded scores roundtrip to row order
    fake = np.arange(6 * 5, dtype=float).reshape(6, 5)
    rows = padded_scores_to_row_scores(tr, fake)
    assert rows.shape == (30,)
    assert rows[0] == 0.0 and rows[-1] == 29.0
    # val scaler is the train scaler (no refit)
    assert va["X"].shape == (3, 5, 3)


def test_train_pairwise_logistic_is_deterministic():
    train_df = _toy_ranking(8, 0, seed=1)
    val_df = _toy_ranking(4, 100, seed=2)
    scaler = fit_scaler(train_df, FCOLS)
    tr = build_padded(train_df, FCOLS, scaler)
    va = build_padded(val_df, FCOLS, scaler)
    val_fn = _val_metric(val_df)
    m1, i1 = train_pairwise_logistic(tr, va, val_fn, seed=28, lr=0.05, epochs=8, patience=3)
    m2, i2 = train_pairwise_logistic(tr, va, val_fn, seed=28, lr=0.05, epochs=8, patience=3)
    s1 = padded_scores_to_row_scores(va, m1(va["X"]).detach().numpy())
    s2 = padded_scores_to_row_scores(va, m2(va["X"]).detach().numpy())
    assert np.allclose(s1, s2)
    assert i1["n_parameters"] == 4  # 3 features + bias
    assert i1["best_epoch"] >= 1 and i1["epochs_run"] <= 8
    assert len(i1["history"]) == i1["epochs_run"]
    assert i1["best_val_ndcg10"] == i2["best_val_ndcg10"]


def test_train_listnet_is_deterministic():
    train_df = _toy_ranking(8, 0, seed=1)
    val_df = _toy_ranking(4, 100, seed=2)
    scaler = fit_scaler(train_df, FCOLS)
    tr = build_padded(train_df, FCOLS, scaler)
    va = build_padded(val_df, FCOLS, scaler)
    val_fn = _val_metric(val_df)
    m1, i1 = train_listnet(tr, va, val_fn, seed=28, hidden=8, lr=0.02, epochs=8, patience=3)
    m2, i2 = train_listnet(tr, va, val_fn, seed=28, hidden=8, lr=0.02, epochs=8, patience=3)
    s1 = padded_scores_to_row_scores(va, m1(va["X"]).detach().numpy())
    s2 = padded_scores_to_row_scores(va, m2(va["X"]).detach().numpy())
    assert np.allclose(s1, s2)
    assert i1["n_parameters"] == 3 * 8 + 8 + 8 + 1
    assert i1["best_epoch"] >= 1 and i1["epochs_run"] <= 8
