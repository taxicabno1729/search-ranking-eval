"""Committed dataset/candidate invariants, split disjointness and train-only clicks."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.click_model import ctr_table
from src.features import FEATURE_COLUMNS, build_candidates

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def _load():
    catalog = pd.read_csv(DATA / "catalog.csv")
    queries = pd.read_csv(DATA / "queries.csv")
    qrels = pd.read_csv(DATA / "qrels.csv")
    candidates = pd.read_csv(DATA / "candidates.csv")
    clicks = pd.read_csv(DATA / "train_clicks.csv")
    manifest = json.loads((DATA / "dataset_manifest.json").read_text())
    return catalog, queries, qrels, candidates, clicks, manifest


def test_catalog_and_query_fixture_shape():
    catalog, queries, qrels, candidates, clicks, manifest = _load()
    assert 800 <= len(catalog) <= 1500
    assert catalog["item_id"].is_unique
    assert catalog["title"].str.len().gt(0).all()
    assert (catalog["price"] > 0).all()
    assert catalog["popularity"].between(0, 1).all()
    assert catalog["category"].nunique() == 12
    assert 250 <= len(queries) <= 400
    assert queries["query_id"].is_unique
    assert queries["query"].nunique() == len(queries)
    assert queries["budget"].gt(0).all()
    assert (qrels["rel"] > 0).all() and set(qrels["rel"]).issubset({1, 2, 3})
    assert set(qrels["query_id"]).issubset(set(queries["query_id"]))
    assert set(qrels["item_id"]).issubset(set(catalog["item_id"]))
    assert manifest["seed"] == 28
    assert manifest["catalog_size"] == len(catalog)
    assert manifest["queries"]["total"] == len(queries)


def test_query_level_splits_are_disjoint_and_every_query_has_relevant_items():
    _, queries, qrels, _, _, _ = _load()
    sizes = queries["split"].value_counts().to_dict()
    assert sizes == {"train": 210, "val": 70, "test": 70}
    texts = {s: set(queries.loc[queries["split"] == s, "query"]) for s in ("train", "val", "test")}
    ids = {s: set(queries.loc[queries["split"] == s, "query_id"]) for s in ("train", "val", "test")}
    assert not (texts["train"] & texts["val"]) and not (texts["train"] & texts["test"])
    assert not (texts["val"] & texts["test"])
    assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"])
    assert not (ids["val"] & ids["test"])
    rel2_per_query = qrels[qrels["rel"] >= 2].groupby("query_id").size()
    full = rel2_per_query.reindex(queries["query_id"], fill_value=0)
    assert int(full.min()) >= 1


def test_lexical_noise_rate_and_variants():
    queries = pd.read_csv(DATA / "queries.csv")
    noise = queries["lexical_noise"].value_counts().to_dict()
    assert set(noise) <= {"none", "brand_typo", "attr_variant"}
    rate = 1.0 - noise.get("none", 0) / len(queries)
    assert 0.20 <= rate <= 0.40
    assert noise.get("brand_typo", 0) > 0 and noise.get("attr_variant", 0) > 0


def test_candidates_shape_features_and_labels():
    catalog, queries, qrels, candidates, clicks, _ = _load()
    assert len(candidates) == 50 * len(queries)
    assert set(candidates["query_id"]) == set(queries["query_id"])
    assert (candidates.groupby("query_id").size() == 50).all()
    assert candidates.groupby("query_id")["bm25_rank"].apply(lambda s: sorted(s.tolist()) == list(range(1, 51))).all()
    assert all(c in candidates.columns for c in FEATURE_COLUMNS)
    assert "rel" not in FEATURE_COLUMNS
    assert not any(c.startswith("intent_") for c in candidates.columns)
    assert not candidates[FEATURE_COLUMNS].isna().any().any()
    assert candidates["price_ratio"].gt(0).all()
    assert candidates["category_match"].isin([0.0, 1.0]).all()
    assert candidates["price_match"].isin([0.0, 1.0]).all()
    assert candidates["ctr"].between(0, 1).all()
    # candidate labels are exactly the qrels (0 elsewhere)
    merged = candidates.merge(qrels, on=["query_id", "item_id"], how="left")
    assert (merged["rel_x"] == merged["rel_y"].fillna(0)).all()
    assert set(candidates["split"]) == {"train", "val", "test"}
    assert set(candidates.loc[candidates["split"] == "train", "query_id"]) == set(
        queries.loc[queries["split"] == "train", "query_id"]
    )


def test_clicks_are_train_only_and_ctr_is_recomputed_from_train_clicks():
    catalog, queries, _, candidates, clicks, _ = _load()
    train_ids = set(queries.loc[queries["split"] == "train", "query_id"])
    assert set(clicks["query_id"]) == train_ids
    assert len(clicks) == 210 * 10
    assert set(clicks["position"]) == set(range(1, 11))
    assert (clicks.groupby("query_id").size() == 10).all()
    assert ((clicks["clicked"] == 0) | (clicks["examined"] == 1)).all()
    pop = dict(zip(catalog["item_id"], catalog["popularity"].astype(float)))
    table, global_ctr = ctr_table(clicks, pop)
    # every candidate ctr matches the smoothed train-only CTR for its item
    for row in candidates.drop_duplicates("item_id").itertuples(index=False):
        assert abs(float(row.ctr) - table[row.item_id]) < 1e-9
    # unseen items receive the global CTR
    for item_id, value in table.items():
        if item_id not in set(clicks["item_id"]):
            assert abs(value - global_ctr) < 1e-12


def test_feature_builder_ignores_intent_and_validation_labels():
    catalog = pd.DataFrame(
        [
            {"item_id": "I1", "title": "aurex headphones wireless", "category": "headphones", "brand": "aurex", "attrs": "wireless|studio", "price": 100.0, "popularity": 0.4},
            {"item_id": "I2", "title": "aurex headphones studio", "category": "headphones", "brand": "aurex", "attrs": "studio|wired", "price": 120.0, "popularity": 0.6},
            {"item_id": "I3", "title": "brynn laptop gaming", "category": "laptop", "brand": "brynn", "attrs": "gaming|ultrabook", "price": 900.0, "popularity": 0.5},
            {"item_id": "I4", "title": "cobalt headphones wireless", "category": "headphones", "brand": "cobalt", "attrs": "wireless|studio", "price": 90.0, "popularity": 0.2},
        ]
    )
    queries = pd.DataFrame(
        [
            {"query_id": "Q1", "query": "aurex headphones wireless", "type": "brand_attr", "split": "train", "budget": 110.0, "intent_category": "headphones", "intent_brand": "aurex", "intent_attr": "wireless", "seed_item": "I1", "lexical_noise": "none"},
            {"query_id": "Q2", "query": "cobalt headphones", "type": "brand", "split": "test", "budget": 100.0, "intent_category": "headphones", "intent_brand": "cobalt", "intent_attr": None, "seed_item": "I4", "lexical_noise": "none"},
            {"query_id": "Q3", "query": "headphones wireless", "type": "attr", "split": "val", "budget": 115.0, "intent_category": "headphones", "intent_brand": None, "intent_attr": "wireless", "seed_item": "I1", "lexical_noise": "none"},
        ]
    )
    qrels = pd.DataFrame(
        [
            {"query_id": "Q1", "item_id": "I1", "rel": 3},
            {"query_id": "Q1", "item_id": "I2", "rel": 2},
            {"query_id": "Q1", "item_id": "I4", "rel": 1},
            {"query_id": "Q2", "item_id": "I4", "rel": 2},
            {"query_id": "Q2", "item_id": "I1", "rel": 1},
            {"query_id": "Q3", "item_id": "I1", "rel": 2},
            {"query_id": "Q3", "item_id": "I4", "rel": 2},
            {"query_id": "Q3", "item_id": "I2", "rel": 1},
        ]
    )
    c_base, clicks_base, meta = build_candidates(catalog, queries, qrels, candidate_k=4, click_seed=2801)
    assert len(c_base) == 4 * 3
    assert len(clicks_base) == 4  # only the single train query contributes clicks (top 4 available)
    assert meta["clicks_rows"] == len(clicks_base)

    # mutate hidden intent fields and metadata on queries -> features and clicks unchanged
    q_mut = queries.copy()
    q_mut["intent_category"] = "laptop"
    q_mut["intent_brand"] = "brynn"
    q_mut["intent_attr"] = "gaming"
    q_mut["type"] = "attr"
    q_mut["lexical_noise"] = "attr_variant"
    q_mut["seed_item"] = "I3"
    c_q, clicks_q, _ = build_candidates(catalog, q_mut, qrels, candidate_k=4, click_seed=2801)
    key_cols = ["query_id", "item_id", "bm25_rank"] + FEATURE_COLUMNS
    pd.testing.assert_frame_equal(c_base[key_cols], c_q[key_cols])
    pd.testing.assert_frame_equal(clicks_base, clicks_q)

    # mutate validation/test relevance labels -> clicks and candidate features unchanged
    qrels_mut = qrels.copy()
    mask = qrels_mut["query_id"].isin(["Q2", "Q3"])
    qrels_mut.loc[mask, "rel"] = 0
    c_label, clicks_label, _ = build_candidates(catalog, queries, qrels_mut, candidate_k=4, click_seed=2801)
    pd.testing.assert_frame_equal(c_base[key_cols], c_label[key_cols])
    pd.testing.assert_frame_equal(clicks_base, clicks_label)
    # only the val/test label column changes
    changed = c_label.loc[c_label["split"] != "train", "rel"].sum()
    assert changed == 0
