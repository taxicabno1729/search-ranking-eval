"""Position-bias click model used for logging (train CTR) and test simulation.

Examination propensity at rank r (1-based): eta ** (r - 1), eta = 0.75.
Click probability given examination: clip(0.04 + 0.22 * rel + 0.12 * popularity, 0.02, 0.95).
Popularity is in [0, 1]. Train clicks are sampled from the logged BM25 top-10;
test clicks are evaluated as expected clicks under each ranker's top-10.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ETA = 0.75
CLICK_K = 10


def examination_prob(position: int, eta: float = ETA) -> float:
    return float(eta ** (position - 1))


def click_prob(rel: float, popularity: float) -> float:
    return float(np.clip(0.04 + 0.22 * float(rel) + 0.12 * float(popularity), 0.02, 0.95))


def simulate_train_clicks(
    train_query_ids: list[str],
    bm25_rankings: dict[str, list[str]],
    rel_lookup: dict[str, dict[str, int]],
    popularity: dict[str, float],
    seed: int = 2801,
    k: int = CLICK_K,
    eta: float = ETA,
) -> pd.DataFrame:
    """Logged clicks on the BM25 top-k for training queries only."""
    rng = np.random.default_rng(seed)
    rows = []
    for qid in train_query_ids:
        for pos, item_id in enumerate(bm25_rankings[qid][:k], start=1):
            rel = rel_lookup.get(qid, {}).get(item_id, 0)
            examined = bool(rng.random() < eta ** (pos - 1))
            p = click_prob(rel, popularity[item_id])
            clicked = bool(examined and rng.random() < p)
            rows.append(
                {
                    "query_id": qid, "item_id": item_id, "position": pos,
                    "examined": int(examined), "clicked": int(clicked),
                }
            )
    return pd.DataFrame(rows)


def ctr_table(clicks: pd.DataFrame, popularity: dict[str, float], prior_strength: float = 5.0) -> tuple[dict[str, float], float]:
    """Smoothed item CTR from train clicks only; unseen items get the global CTR."""
    if len(clicks) == 0:
        return {}, 0.0
    global_ctr = float(clicks["clicked"].mean())
    imp = clicks.groupby("item_id").size()
    clk = clicks.groupby("item_id")["clicked"].sum()
    table = {}
    for item_id in popularity:
        n = float(imp.get(item_id, 0))
        c = float(clk.get(item_id, 0))
        table[item_id] = (c + prior_strength * global_ctr) / (n + prior_strength)
    return table, global_ctr


def expected_clicks(
    ranked_items: list[str],
    rel_by_item: dict[str, int],
    popularity: dict[str, float],
    k: int = CLICK_K,
    eta: float = ETA,
) -> float:
    """Expected clicks under position-biased examination for one query."""
    total = 0.0
    for pos, item_id in enumerate(ranked_items[:k], start=1):
        total += eta ** (pos - 1) * click_prob(rel_by_item.get(item_id, 0), popularity[item_id])
    return float(total)
