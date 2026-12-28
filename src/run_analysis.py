#!/usr/bin/env python3
"""Search ranking benchmark: BM25 candidates, pointwise / pairwise / listwise rankers.

Pipeline:
  1. build BM25 top-50 candidates per query and 8 features (train-only CTR)
  2. query-level split (210 train / 70 val / 70 test queries)
  3. rankers: BM25 baseline, pointwise logistic, HistGradientBoosting regressor,
     PyTorch pairwise logistic, PyTorch ListNet (MLP, hidden 16)
  4. evaluate NDCG@10, MAP@10, MRR@10, Recall@50 and simulated position-bias
     clicks (expected clicks per 100 queries) with query-level bootstrap CIs
  5. write results.json (+ data/candidates.csv, data/train_clicks.csv)
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from src.evaluation import evaluate_split, rank_item_ids, summarize_plain, summarize_with_ci
from src.features import build_candidates, feature_columns, optional_minilm_cosine
from src.metrics import bootstrap_ci
from src.torch_rankers import (
    build_padded,
    fit_scaler,
    padded_scores_to_row_scores,
    train_listnet,
    train_pairwise_logistic,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "results.json"

SEED = 28
CLICK_SEED = 2801
BOOT_SEED = 2802
BOOT_N = 2000
CAND_K = 50
ENABLE_MINILM = os.environ.get("RANKING_MINILM", "0") == "1"
PAIRWISE_HP = {
    "model": "linear scorer, pairwise logistic loss (-log sigmoid(s_i - s_j) for grade_i > grade_j)",
    "learning_rate": 0.05, "weight_decay": 1e-4, "epochs_max": 200, "patience": 20, "threads": 1,
    "early_stopping": "validation NDCG@10",
}
LISTNET_HP = {
    "model": "MLP scorer 8->16->1 (ReLU), ListNet cross-entropy against (2^rel - 1) distribution",
    "hidden": 16, "learning_rate": 0.02, "weight_decay": 1e-4,
    "epochs_max": 150, "patience": 15, "threads": 1, "early_stopping": "validation NDCG@10",
}


def main() -> int:
    catalog = pd.read_csv(DATA / "catalog.csv").sort_values("item_id").reset_index(drop=True)
    queries = pd.read_csv(DATA / "queries.csv").sort_values("query_id").reset_index(drop=True)
    qrels = pd.read_csv(DATA / "qrels.csv")

    rel_lookup: dict[str, dict[str, int]] = defaultdict(dict)
    ideal_rels: dict[str, list[float]] = {}
    total_relevant: dict[str, int] = {}
    for row in qrels.itertuples(index=False):
        rel_lookup[str(row.query_id)][str(row.item_id)] = int(row.rel)
    for qid in queries["query_id"].astype(str):
        vals = list(rel_lookup.get(qid, {}).values())
        ideal_rels[qid] = sorted([float(v) for v in vals], reverse=True)
        total_relevant[qid] = int(sum(1 for v in vals if v >= 2))
    assert all(v >= 1 for v in total_relevant.values()), "every query needs a grade>=2 item"
    popularity = dict(zip(catalog["item_id"], catalog["popularity"].astype(float)))

    candidates, clicks, feat_meta = build_candidates(
        catalog, queries, qrels, candidate_k=CAND_K, click_seed=CLICK_SEED
    )
    if ENABLE_MINILM:
        candidates = optional_minilm_cosine(candidates, catalog, queries)
    fcols = feature_columns(candidates)

    candidates = candidates.sort_values(["query_id", "bm25_rank"]).reset_index(drop=True)
    candidates.to_csv(DATA / "candidates.csv", index=False)
    clicks.to_csv(DATA / "train_clicks.csv", index=False)

    train_c = candidates[candidates["split"] == "train"].reset_index(drop=True)
    val_c = candidates[candidates["split"] == "val"].reset_index(drop=True)
    test_c = candidates[candidates["split"] == "test"].reset_index(drop=True)

    scaler = fit_scaler(train_c, fcols)
    def Xof(df: pd.DataFrame) -> np.ndarray:
        return scaler.transform(df[fcols].to_numpy(dtype=np.float32)).astype(np.float32)

    X_train, y_train_grade = Xof(train_c), train_c["rel"].to_numpy(dtype=float)
    y_train_bin = (y_train_grade >= 2).astype(int)

    def val_ndcg(cand: pd.DataFrame, scores: np.ndarray) -> float:
        per = evaluate_split(cand, scores, rel_lookup, ideal_rels, total_relevant, popularity)
        return float(np.mean(per["ndcg10"]))

    models_out: dict[str, dict] = {}

    def add_model(name: str, description: str, val_scores: np.ndarray, test_scores: np.ndarray, extra: dict | None = None) -> None:
        per_val = evaluate_split(val_c, val_scores, rel_lookup, ideal_rels, total_relevant, popularity)
        per_test = evaluate_split(test_c, test_scores, rel_lookup, ideal_rels, total_relevant, popularity)
        entry = {
            "description": description,
            "val": summarize_plain(per_val),
            "test": summarize_with_ci(per_test, n_boot=BOOT_N, seed=BOOT_SEED),
        }
        if extra:
            entry.update(extra)
        models_out[name] = entry

    # ---------------- BM25 baseline (no learning) ----------------
    add_model(
        "bm25",
        "BM25 top-50 ordering (k1=1.5, b=0.75); no learned reranking",
        -val_c["bm25_rank"].to_numpy(dtype=float),
        -test_c["bm25_rank"].to_numpy(dtype=float),
    )
    add_model(
        "popularity_only",
        "Diagnostic heuristic: rank candidates by item popularity only (query-agnostic); not a learned ranker",
        val_c["popularity"].to_numpy(dtype=float),
        test_c["popularity"].to_numpy(dtype=float),
    )

    # ---------------- pointwise logistic ----------------
    logit = LogisticRegression(max_iter=3000, random_state=SEED)
    logit.fit(X_train, y_train_bin)
    add_model(
        "pointwise_logistic",
        "LogisticRegression on 8 features; binary target rel>=2; C=1.0",
        logit.predict_proba(Xof(val_c))[:, 1],
        logit.predict_proba(Xof(test_c))[:, 1],
        {
            "coefficients_standardized": {
                f: round(float(c), 4) for f, c in zip(fcols, logit.coef_.ravel())
            },
            "intercept": round(float(logit.intercept_[0]), 4),
        },
    )

    # ---------------- HistGradientBoosting pointwise regressor ----------------
    hgb = HistGradientBoostingRegressor(
        max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
        l2_regularization=1.0, early_stopping=False, random_state=SEED,
    )
    hgb.fit(X_train, y_train_grade)
    add_model(
        "hist_gradient_boosting",
        "HistGradientBoostingRegressor on 8 features; pointwise regression on grade 0-3",
        hgb.predict(Xof(val_c)),
        hgb.predict(Xof(test_c)),
        {"hyperparameters": {"max_iter": 250, "learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 20, "l2_regularization": 1.0}},
    )

    # ---------------- PyTorch rankers ----------------
    train_meta = build_padded(train_c, fcols, scaler)
    val_meta = build_padded(val_c, fcols, scaler)
    test_meta = build_padded(test_c, fcols, scaler)

    pw_model, pw_info = train_pairwise_logistic(
        train_meta, val_meta, val_ndcg, seed=SEED,
        lr=PAIRWISE_HP["learning_rate"], weight_decay=PAIRWISE_HP["weight_decay"],
        epochs=PAIRWISE_HP["epochs_max"], patience=PAIRWISE_HP["patience"], threads=1,
    )
    with torch.no_grad():
        pw_val = padded_scores_to_row_scores(val_meta, pw_model(val_meta["X"]).cpu().numpy())
        pw_test = padded_scores_to_row_scores(test_meta, pw_model(test_meta["X"]).cpu().numpy())
    add_model(
        "pairwise_logistic_torch",
        PAIRWISE_HP["model"],
        pw_val, pw_test,
        {"hyperparameters": PAIRWISE_HP, "training": pw_info},
    )

    ln_model, ln_info = train_listnet(
        train_meta, val_meta, val_ndcg, seed=SEED, hidden=LISTNET_HP["hidden"],
        lr=LISTNET_HP["learning_rate"], weight_decay=LISTNET_HP["weight_decay"],
        epochs=LISTNET_HP["epochs_max"], patience=LISTNET_HP["patience"], threads=1,
    )
    with torch.no_grad():
        ln_val = padded_scores_to_row_scores(val_meta, ln_model(val_meta["X"]).cpu().numpy())
        ln_test = padded_scores_to_row_scores(test_meta, ln_model(test_meta["X"]).cpu().numpy())
    add_model(
        "listnet_torch",
        LISTNET_HP["model"],
        ln_val, ln_test,
        {"hyperparameters": LISTNET_HP, "training": ln_info},
    )

    # ---------------- candidate recall (shared) + diagnostics ----------------
    cand_per_val = evaluate_split(val_c, np.zeros(len(val_c)), rel_lookup, ideal_rels, total_relevant, popularity)
    cand_per_test = evaluate_split(test_c, np.zeros(len(test_c)), rel_lookup, ideal_rels, total_relevant, popularity)
    # recall50 is order-independent over the 50 candidate rows
    cand_recall_val = bootstrap_ci(np.asarray(cand_per_val["recall50"]), n_boot=BOOT_N, seed=BOOT_SEED)
    cand_recall_test = bootstrap_ci(np.asarray(cand_per_test["recall50"]), n_boot=BOOT_N, seed=BOOT_SEED)

    def pos_stats(cand: pd.DataFrame) -> dict:
        g = cand.groupby("query_id")["rel"]
        return {
            "candidate_rows": int(len(cand)),
            "candidates_per_query": int(cand.groupby("query_id").size().iloc[0]),
            "queries": int(cand["query_id"].nunique()),
            "positives_grade_ge_2_in_candidates": int((cand["rel"] >= 2).sum()),
            "mean_grade_ge_2_candidates_per_query": round(float((cand["rel"] >= 2).groupby(cand["query_id"]).sum().mean()), 2),
            "queries_with_no_grade_ge_2_candidate": int((g.apply(lambda s: int((s >= 2).sum())) == 0).sum()),
        }

    # ---------------- run metadata / leakage checks ----------------
    split_text = {s: set(queries.loc[queries["split"] == s, "query"].astype(str)) for s in ("train", "val", "test")}
    split_ids = {s: set(queries.loc[queries["split"] == s, "query_id"].astype(str)) for s in ("train", "val", "test")}
    assert not (split_ids["train"] & split_ids["val"])
    assert not (split_ids["train"] & split_ids["test"])
    assert not (split_ids["val"] & split_ids["test"])
    assert not (split_text["train"] & split_text["val"])
    assert not (split_text["train"] & split_text["test"])
    assert not (split_text["val"] & split_text["test"])
    assert set(clicks["query_id"].unique()) <= split_ids["train"]

    ds_manifest = json.loads((DATA / "dataset_manifest.json").read_text())
    results = {
        "config": {
            "seed": SEED,
            "click_seed": CLICK_SEED,
            "bootstrap_seed": BOOT_SEED,
            "bootstrap_resamples": BOOT_N,
            "candidate_k": CAND_K,
            "split_rule": "query-level split: 210 train / 70 val / 70 test query ids; zero query id or query text overlap",
            "feature_rule": "candidates are BM25 top-50; features use catalog text, query text, query budget and train-only clicks; rel and intent columns never enter the feature matrix",
            "scaler": "StandardScaler fitted on train candidate rows only; used by logistic and both PyTorch rankers",
            "early_stopping": "validation NDCG@10 for pairwise logistic and ListNet",
            "metrics": {
                "ndcg10": "graded NDCG@10, gain=2^rel-1, log2(rank+1) discount, IDCG from all graded labels for the query",
                "map10": "AP@10, binary relevant rel>=2, denominator min(total relevant, 10)",
                "mrr10": "reciprocal rank of first rel>=2 item in top 10",
                "recall50": "fraction of all rel>=2 items retrieved in the 50 candidates",
                "simulated_clicks_per_100_queries": "expected clicks under position-bias model (eta=0.75) for each ranker top-10, scaled to 100 queries",
            },
            "ci": "percentile bootstrap over test queries (2,000 resamples, seed 2802)",
            "semantic_feature_enabled": bool(ENABLE_MINILM),
            "torch_version": torch.__version__,
        },
        "dataset": {
            "catalog_items": int(len(catalog)),
            "categories": int(catalog["category"].nunique()),
            "brands": int(catalog["brand"].nunique()),
            "queries": int(len(queries)),
            "query_types": ds_manifest["queries"]["types"],
            "query_split": ds_manifest["queries"]["split"],
            "qrels": ds_manifest["qrels"],
            "relevance_rule": ds_manifest["relevance_rule"],
            "candidate_features": fcols,
            "candidate_build": feat_meta,
            "split_candidates": {"train": pos_stats(train_c), "val": pos_stats(val_c), "test": pos_stats(test_c)},
            "candidate_recall_at_50": {"val": cand_recall_val, "test": cand_recall_test},
            "train_clicks": {
                "rows": int(len(clicks)), "clicks": int(clicks["clicked"].sum()),
                "examined": int(clicks["examined"].sum()),
                "click_rate": round(float(clicks["clicked"].mean()), 4),
            },
        },
        "leakage_checks": {
            "query_id_overlap_any_split": False,
            "query_text_overlap_any_split": False,
            "click_rows_all_train_split": True,
            "feature_columns": fcols,
            "label_column_in_features": "rel" in fcols,
            "intent_columns_in_features": any(c in fcols for c in ("intent_category", "intent_brand", "intent_attr")),
        },
        "click_model": {
            "examination": "eta ** (position - 1), eta=0.75, position 1-based in top-10",
            "click_prob": "clip(0.04 + 0.22 * rel + 0.12 * popularity, 0.02, 0.95)",
            "train_use": "clicks sampled for train queries on BM25 top-10; CTR feature is smoothed item CTR from train clicks only",
            "test_use": "expected clicks per test query from each ranker top-10 under the same model; bootstrap CI over queries",
            "ctr_smoothing_prior_strength": 5.0,
            "ctr_global": feat_meta["ctr_global"],
        },
        "models": models_out,
        "caveats": [
            "The catalogue, queries, graded relevance and clicks are entirely synthetic; this is not evidence of online search quality.",
            "Relevance is a deterministic rule on hidden intent (category, brand, attribute, price band); real relevance is noisier and noisier to infer from text alone.",
            "There are only 70 test queries and one split seed, so bootstrap CIs reflect query sampling but not catalogue/query-generator uncertainty.",
            "The position-bias click model is a simulation using the same functional form that generated the training CTR feature; simulated clicks are a proxy, not online A/B evidence, and may flatter CTR/popularity-heavy rankers.",
            "Recall@50 is a shared first-stage ceiling: every ranker reranks the same BM25 top-50, so NDCG/MAP gains cannot exceed what the candidate set contains.",
            "Optional MiniLM cosine is implemented but disabled by default for offline reproducibility; these results use lexical and behavioural features only." + ("" if not ENABLE_MINILM else " (MiniLM was enabled for this run.)"),
            "No fine-tuning or learning-to-rank library is used; pairwise and listwise models are small PyTorch modules trained from scratch on 210 train queries.",
        ],
    }
    OUT.write_text(json.dumps(results, indent=2) + "\n")

    print(f"wrote {OUT}; candidates {len(candidates)} rows, clicks {len(clicks)} rows, clicks total {int(clicks.clicked.sum())}")
    print("candidate recall@50:", cand_recall_test)
    print(f"{'model':26s} {'valNDCG':>7s} {'NDCG@10':>8s} {'MAP@10':>7s} {'MRR@10':>7s} {'R@50':>6s} {'clicks/100':>10s}")
    for name, m in models_out.items():
        t = m["test"]
        print(
            f"{name:26s} {m['val']['ndcg10']:7.4f} {t['ndcg10']['mean']:8.4f} {t['map10']['mean']:7.4f} "
            f"{t['mrr10']['mean']:7.4f} {t['recall50']['mean']:6.4f} {t['simulated_clicks_per_100_queries']['mean']:10.2f}"
        )
        print(
            f"    CI ndcg [{t['ndcg10']['ci_low']:.4f}, {t['ndcg10']['ci_high']:.4f}] "
            f"map [{t['map10']['ci_low']:.4f}, {t['map10']['ci_high']:.4f}] "
            f"clicks [{t['simulated_clicks_per_100_queries']['ci_low']:.2f}, {t['simulated_clicks_per_100_queries']['ci_high']:.2f}]"
        )
    print("pw training:", {k: pw_info[k] for k in ("best_epoch", "epochs_run", "best_val_ndcg10", "n_parameters")})
    print("ln training:", {k: ln_info[k] for k in ("best_epoch", "epochs_run", "best_val_ndcg10", "n_parameters")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
