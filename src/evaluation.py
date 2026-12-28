"""Ranker-agnostic evaluation: per-query metrics, clicks and bootstrap CIs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.click_model import expected_clicks
from src.metrics import bootstrap_ci, query_metrics

METRIC_KEYS = ("ndcg10", "map10", "mrr10", "recall50", "expected_clicks")


def rank_item_ids(item_ids: list[str], scores: np.ndarray) -> list[str]:
    order = sorted(range(len(item_ids)), key=lambda i: (-float(scores[i]), item_ids[i]))
    return [item_ids[i] for i in order]


def evaluate_split(
    cand_split: pd.DataFrame,
    scores: np.ndarray,
    rel_lookup: dict[str, dict[str, int]],
    ideal_rels: dict[str, list[float]],
    total_relevant: dict[str, int],
    popularity: dict[str, float],
) -> dict[str, list[float]]:
    """Per-query metrics for candidate rows (sorted query_id, bm25_rank, reset index)."""
    if len(cand_split) != len(scores):
        raise ValueError(f"candidate rows {len(cand_split)} != scores {len(scores)}")
    per: dict[str, list[float]] = {k: [] for k in METRIC_KEYS}
    for qid, sub in cand_split.groupby("query_id", sort=True):
        pos = sub.index.to_numpy()
        item_ids = sub["item_id"].tolist()
        s = np.asarray(scores, dtype=float)[pos]
        m = query_metrics(s, item_ids, rel_lookup[qid], ideal_rels[qid], total_relevant[qid])
        ranked = rank_item_ids(item_ids, s)
        ec = expected_clicks(ranked[:10], rel_lookup[qid], popularity)
        for k in ("ndcg10", "map10", "mrr10", "recall50"):
            per[k].append(float(m[k]))
        per["expected_clicks"].append(float(ec))
    return per


def summarize_plain(per: dict[str, list[float]]) -> dict:
    out = {}
    for k in METRIC_KEYS:
        vals = np.asarray(per[k], dtype=float)
        if k == "expected_clicks":
            out["simulated_clicks_per_100_queries"] = round(float(vals.mean() * 100.0), 2)
        else:
            out[k] = round(float(vals.mean()), 4)
    return out


def summarize_with_ci(per: dict[str, list[float]], n_boot: int = 2000, seed: int = 2802) -> dict:
    out = {}
    for k in METRIC_KEYS:
        ci = bootstrap_ci(np.asarray(per[k], dtype=float), n_boot=n_boot, seed=seed)
        if k == "expected_clicks":
            out["simulated_clicks_per_100_queries"] = {
                "mean": round(ci["mean"] * 100.0, 2),
                "ci_low": round(ci["ci_low"] * 100.0, 2),
                "ci_high": round(ci["ci_high"] * 100.0, 2),
                "n": ci["n"],
            }
        else:
            out[k] = ci
    return out
