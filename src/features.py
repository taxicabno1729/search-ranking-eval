"""Candidate generation (BM25 top-50), train-only CTR and ranking features."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from src.click_model import ctr_table, simulate_train_clicks
from src.retrieval import BM25Index, build_tfidf, category_hint, tfidf_similarities

FEATURE_COLUMNS = [
    "bm25",
    "bm25_rank",
    "tfidf_cosine",
    "popularity",
    "price_match",
    "price_ratio",
    "category_match",
    "ctr",
]


def build_candidates(
    catalog: pd.DataFrame,
    queries: pd.DataFrame,
    qrels: pd.DataFrame,
    candidate_k: int = 50,
    click_seed: int = 2801,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Build the BM25 top-k candidate rows with features and train-only CTR.

    Catalog, queries and qrels are used as follows:
      - catalog titles -> BM25 / TF-IDF / category hints
      - query text + budget -> lexical and price features (intent columns unused)
      - qrels -> ONLY to simulate training clicks for the CTR feature; the rel
        column attached to candidate rows is the evaluation label, never a feature.
    """
    cat = catalog.sort_values("item_id").reset_index(drop=True)
    q = queries.sort_values("query_id").reset_index(drop=True)
    qrels_sorted = qrels.sort_values(["query_id", "item_id"])
    rel_lookup: dict[str, dict[str, int]] = defaultdict(dict)
    for row in qrels_sorted.itertuples(index=False):
        rel_lookup[str(row.query_id)][str(row.item_id)] = int(row.rel)

    popularity = dict(zip(cat["item_id"], cat["popularity"].astype(float)))
    cat_index = {iid: i for i, iid in enumerate(cat["item_id"])}

    bm25 = BM25Index(cat["title"].tolist())
    tfidf_vec, tfidf_matrix = build_tfidf(cat)

    rankings: dict[str, list[str]] = {}
    bm25_scores: dict[str, dict[str, float]] = {}
    for row in q.itertuples(index=False):
        top = bm25.top_k(str(row.query), k=candidate_k)
        rankings[str(row.query_id)] = [cat["item_id"].iloc[i] for i, _ in top]
        bm25_scores[str(row.query_id)] = {cat["item_id"].iloc[i]: s for i, s in top}

    train_qids = q.loc[q["split"] == "train", "query_id"].astype(str).tolist()
    clicks = simulate_train_clicks(train_qids, rankings, rel_lookup, popularity, seed=click_seed)
    ctr, global_ctr = ctr_table(clicks, popularity)

    rows = []
    hint_missing = 0
    for qrow in q.itertuples(index=False):
        qid = str(qrow.query_id)
        qtext = str(qrow.query)
        budget = float(qrow.budget)
        hint = category_hint(qtext, cat)
        if hint is None:
            hint_missing += 1
        sims = tfidf_similarities(tfidf_vec, tfidf_matrix, qtext)
        rel_map = rel_lookup.get(qid, {})
        for rank, item_id in enumerate(rankings[qid], start=1):
            idx = cat_index[item_id]
            item = cat.iloc[idx]
            rows.append(
                {
                    "query_id": qid,
                    "item_id": item_id,
                    "bm25_rank": int(rank),
                    "bm25": float(bm25_scores[qid][item_id]),
                    "tfidf_cosine": float(sims[idx]),
                    "popularity": float(item["popularity"]),
                    "price_match": float(float(item["price"]) <= budget),
                    "price_ratio": round(float(item["price"]) / budget, 6),
                    "category_match": float(hint is not None and item["category"] == hint),
                    "ctr": float(ctr[item_id]),
                    "rel": int(rel_map.get(item_id, 0)),
                    "split": str(qrow.split),
                }
            )
    candidates = pd.DataFrame(rows)
    meta = {
        "candidate_k": candidate_k,
        "ctr_global": round(float(global_ctr), 6),
        "category_hint_missing_queries": int(hint_missing),
        "clicks_rows": int(len(clicks)),
        "clicks_total": int(clicks["clicked"].sum()) if len(clicks) else 0,
    }
    return candidates, clicks, meta


def optional_minilm_cosine(
    candidates: pd.DataFrame,
    catalog: pd.DataFrame,
    queries: pd.DataFrame,
    model_name: str = "all-MiniLM-L6-v2",
) -> pd.DataFrame:
    """Return candidates with an extra minilm_cosine column (optional; not used by default)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    cat = catalog.sort_values("item_id").reset_index(drop=True)
    q = queries.sort_values("query_id").reset_index(drop=True)
    item_text = cat["title"].astype(str).tolist()
    item_emb = model.encode(item_text, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    q_emb = model.encode(q["query"].astype(str).tolist(), normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    item_pos = {iid: i for i, iid in enumerate(cat["item_id"])}
    q_pos = {qid: i for i, qid in enumerate(q["query_id"])}
    out = candidates.copy()
    vals = np.empty(len(out), dtype=float)
    for k, row in enumerate(out.itertuples(index=False)):
        vals[k] = float(item_emb[item_pos[row.item_id]] @ q_emb[q_pos[row.query_id]])
    out["minilm_cosine"] = vals
    return out


def feature_columns(candidates: pd.DataFrame) -> list[str]:
    cols = list(FEATURE_COLUMNS)
    if "minilm_cosine" in candidates.columns:
        cols.append("minilm_cosine")
    return cols
