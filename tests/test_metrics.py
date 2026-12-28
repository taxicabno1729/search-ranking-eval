"""Ranking metric maths and bootstrap helpers on toy rankings."""
import numpy as np
import pytest

from src.metrics import (
    average_precision_at_k,
    bootstrap_ci,
    dcg_at_k,
    gain,
    ndcg_at_k,
    query_metrics,
    recall_at_k,
    reciprocal_rank_at_k,
)


def test_gain_and_dcg_toy():
    assert gain(0) == 0.0 and gain(1) == 1.0 and gain(2) == 3.0 and gain(3) == 7.0
    # rels [3, 0, 1] -> 7/1 + 0/log2(3) + 1/log2(4) = 7.5
    assert dcg_at_k([3, 0, 1], k=3) == pytest.approx(7.5, abs=1e-12)
    assert dcg_at_k([3, 0, 1], k=1) == pytest.approx(7.0, abs=1e-12)


def test_ndcg_toy_perfect_and_penalised():
    ideal = [3, 1, 0]
    assert ndcg_at_k([3, 1, 0], ideal, k=3) == pytest.approx(1.0, abs=1e-12)
    # swapping grade-3 down to rank 2: DCG = 7/log2(3); IDCG = 7
    assert ndcg_at_k([0, 3], [3, 0], k=2) == pytest.approx(1.0 / np.log2(3.0), abs=1e-12)
    assert ndcg_at_k([0, 1], [3, 0], k=2) == pytest.approx((1.0 / np.log2(3.0)) / 7.0, abs=1e-12)
    assert ndcg_at_k([0, 0], [], k=2) == 0.0


def test_average_precision_at_k_known_value():
    ranked = [1, 0, 1, 0, 1]
    # hits at ranks 1, 3, 5: (1/1 + 2/3 + 3/5) / min(4, 5) = 2.26666... / 4
    assert average_precision_at_k(ranked, total_relevant=4, k=5) == pytest.approx(
        (1.0 + 2.0 / 3.0 + 3.0 / 5.0) / 4.0, abs=1e-12
    )
    # no relevant items -> 0
    assert average_precision_at_k([0, 0], total_relevant=0, k=2) == 0.0
    # denominator capped at k when many relevant exist
    assert average_precision_at_k([1, 1], total_relevant=10, k=2) == pytest.approx((1.0 + 1.0) / 2.0)


def test_mrr_and_recall():
    assert reciprocal_rank_at_k([0, 0, 1, 0], k=5) == pytest.approx(1.0 / 3.0)
    assert reciprocal_rank_at_k([0, 0, 1], k=2) == 0.0
    assert reciprocal_rank_at_k([1], k=5) == 1.0
    assert recall_at_k([1, 0, 1, 0], total_relevant=4, k=4) == 0.5
    assert recall_at_k([1, 0, 1], total_relevant=0, k=3) == 0.0


def test_query_metrics_tie_break_and_labels():
    # scores tie -> item_id ascending decides order: a then b
    scores = np.array([0.5, 0.5])
    rel = {"a": 3, "b": 0}
    m = query_metrics(scores, ["b", "a"], rel, ideal_rels=[3.0], total_relevant=1)
    assert m["ndcg10"] == pytest.approx(1.0)  # a ranks first via tie-break
    assert m["mrr10"] == 1.0 and m["map10"] == 1.0 and m["recall50"] == 1.0


def test_bootstrap_ci_deterministic_and_contains_mean():
    vals = np.array([0.1, 0.4, 0.7, 0.9, 0.5])
    a = bootstrap_ci(vals, n_boot=500, seed=1)
    b = bootstrap_ci(vals, n_boot=500, seed=1)
    assert a == b
    assert a["n"] == 5
    assert a["ci_low"] <= a["mean"] <= a["ci_high"]
    assert a["mean"] == pytest.approx(float(vals.mean()), abs=1e-4)
    empty = bootstrap_ci(np.array([]), n_boot=10, seed=1)
    assert empty["mean"] == 0.0 and empty["n"] == 0
