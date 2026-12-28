"""Ranking metrics (graded NDCG@k, binary MAP/MRR, Recall@k) and bootstrap CIs."""
from __future__ import annotations

import numpy as np


def gain(rel: float) -> float:
    return float(2.0 ** float(rel) - 1.0)


def dcg_at_k(rels: list[float], k: int = 10) -> float:
    total = 0.0
    for pos, rel in enumerate(rels[:k], start=1):
        total += gain(rel) / np.log2(pos + 1.0)
    return float(total)


def ndcg_at_k(ranked_rels: list[float], ideal_rels: list[float], k: int = 10) -> float:
    """NDCG@k with gain = 2^rel - 1 and log2(rank + 1) discount."""
    idcg = dcg_at_k(sorted(ideal_rels, reverse=True), k)
    if idcg <= 0:
        return 0.0
    return float(dcg_at_k(ranked_rels, k) / idcg)


def average_precision_at_k(ranked_binary: list[int], total_relevant: int, k: int = 10) -> float:
    """AP@k with denominator min(total relevant for the query, k)."""
    if total_relevant <= 0:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for pos, flag in enumerate(ranked_binary[:k], start=1):
        if flag:
            hits += 1
            precision_sum += hits / pos
    return float(precision_sum / min(total_relevant, k))


def reciprocal_rank_at_k(ranked_binary: list[int], k: int = 10) -> float:
    for pos, flag in enumerate(ranked_binary[:k], start=1):
        if flag:
            return float(1.0 / pos)
    return 0.0


def recall_at_k(retrieved_binary: list[int], total_relevant: int, k: int = 50) -> float:
    if total_relevant <= 0:
        return 0.0
    return float(sum(1 for x in retrieved_binary[:k] if x) / total_relevant)


def query_metrics(
    scores: np.ndarray,
    item_ids: list[str],
    rel_lookup: dict[str, int],
    ideal_rels: list[float],
    total_relevant: int,
    k_ndcg: int = 10,
    k_map: int = 10,
    k_mrr: int = 10,
    k_recall: int = 50,
) -> dict:
    """Sort one query's candidate rows by (-score, item_id) and compute metrics."""
    order = sorted(range(len(item_ids)), key=lambda i: (-float(scores[i]), item_ids[i]))
    ranked_ids = [item_ids[i] for i in order]
    ranked_rels = [float(rel_lookup.get(iid, 0)) for iid in ranked_ids]
    ranked_binary = [1 if rel_lookup.get(iid, 0) >= 2 else 0 for iid in ranked_ids]
    retrieved_binary = [1 if rel_lookup.get(iid, 0) >= 2 else 0 for iid in item_ids]
    return {
        "ndcg10": ndcg_at_k(ranked_rels, ideal_rels, k_ndcg),
        "map10": average_precision_at_k(ranked_binary, total_relevant, k_map),
        "mrr10": reciprocal_rank_at_k(ranked_binary, k_mrr),
        "recall50": recall_at_k(retrieved_binary, total_relevant, k_recall),
    }


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 2802, alpha: float = 0.05) -> dict:
    """Percentile bootstrap CI for a mean over query-level values."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    return {
        "mean": round(float(arr.mean()), 4),
        "ci_low": round(float(np.quantile(means, alpha / 2)), 4),
        "ci_high": round(float(np.quantile(means, 1 - alpha / 2)), 4),
        "n": int(n),
    }
