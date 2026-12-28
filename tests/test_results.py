"""results.json: schema, CIs, shared candidate recall, leakage flags and headline checks."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_MODELS = {
    "bm25", "popularity_only", "pointwise_logistic", "hist_gradient_boosting",
    "pairwise_logistic_torch", "listnet_torch",
}
FEATURES = ["bm25", "bm25_rank", "tfidf_cosine", "popularity", "price_match", "price_ratio", "category_match", "ctr"]


def _results():
    return json.loads((ROOT / "results.json").read_text())


def test_structure_and_dataset_counts():
    r = _results()
    assert set(r["models"]) == EXPECTED_MODELS
    assert r["dataset"]["catalog_items"] == 1200
    assert r["dataset"]["queries"] == 350
    assert r["dataset"]["candidate_features"] == FEATURES
    assert r["dataset"]["candidate_build"]["candidate_k"] == 50
    assert r["dataset"]["train_clicks"]["rows"] == 2100
    assert r["dataset"]["split_candidates"]["train"]["queries"] == 210
    assert r["dataset"]["split_candidates"]["val"]["queries"] == 70
    assert r["dataset"]["split_candidates"]["test"]["queries"] == 70
    assert r["dataset"]["split_candidates"]["train"]["candidate_rows"] == 10500
    assert r["dataset"]["split_candidates"]["val"]["candidate_rows"] == 3500
    assert r["dataset"]["split_candidates"]["test"]["candidate_rows"] == 3500


def test_leakage_flags_and_feature_columns():
    r = _results()
    lc = r["leakage_checks"]
    assert lc["query_id_overlap_any_split"] is False
    assert lc["query_text_overlap_any_split"] is False
    assert lc["click_rows_all_train_split"] is True
    assert lc["label_column_in_features"] is False
    assert lc["intent_columns_in_features"] is False
    assert "rel" not in r["dataset"]["candidate_features"]
    assert not any(c.startswith("intent_") for c in r["dataset"]["candidate_features"])
    assert r["config"]["semantic_feature_enabled"] is False
    assert r["config"]["bootstrap_resamples"] == 2000


def test_test_metrics_have_cis_and_valid_ranges():
    r = _results()
    for name, m in r["models"].items():
        t = m["test"]
        assert set(["ndcg10", "map10", "mrr10", "recall50", "simulated_clicks_per_100_queries"]).issubset(t)
        for key in ("ndcg10", "map10", "mrr10", "recall50"):
            block = t[key]
            assert block["n"] == 70, (name, key)
            assert 0.0 <= block["ci_low"] <= block["mean"] <= block["ci_high"] <= 1.0, (name, key, block)
        clicks = t["simulated_clicks_per_100_queries"]
        assert clicks["n"] == 70
        assert 0.0 <= clicks["ci_low"] <= clicks["mean"] <= clicks["ci_high"] <= 1000.0
        # validation block has plain numbers
        for key in ("ndcg10", "map10", "mrr10", "recall50", "simulated_clicks_per_100_queries"):
            assert key in m["val"]
        for key in ("ndcg10", "map10", "mrr10"):
            assert 0.0 <= m["val"][key] <= 1.0
        assert "description" in m


def test_recall50_is_shared_candidate_recall_and_not_saturated():
    r = _results()
    base = r["models"]["bm25"]["test"]["recall50"]["mean"]
    for name, m in r["models"].items():
        assert m["test"]["recall50"]["mean"] == base, name
        assert m["test"]["recall50"]["ci_low"] == r["models"]["bm25"]["test"]["recall50"]["ci_low"]
    assert r["dataset"]["candidate_recall_at_50"]["test"]["mean"] == base
    # lexical-noise queries make the first-stage ceiling below 1.0
    assert 0.7 < base < 0.99
    assert r["dataset"]["candidate_recall_at_50"]["test"]["n"] == 70


def test_learned_rankers_beat_bm25_and_training_details():
    r = _results()
    models = r["models"]
    bm25 = models["bm25"]["test"]["ndcg10"]["mean"]
    for name in ("pointwise_logistic", "hist_gradient_boosting", "pairwise_logistic_torch", "listnet_torch"):
        assert models[name]["test"]["ndcg10"]["mean"] > bm25 + 0.05, name
        assert models[name]["test"]["simulated_clicks_per_100_queries"]["mean"] > models["bm25"]["test"]["simulated_clicks_per_100_queries"]["mean"]
    assert models["popularity_only"]["test"]["ndcg10"]["mean"] < bm25
    # torch model parameter counts and early stopping
    pw = models["pairwise_logistic_torch"]
    assert pw["training"]["n_parameters"] == 9  # 8 features + bias
    assert pw["training"]["best_epoch"] >= 1
    assert pw["training"]["epochs_run"] <= pw["hyperparameters"]["epochs_max"]
    assert len(pw["training"]["history"]) == pw["training"]["epochs_run"]
    ln = models["listnet_torch"]
    assert ln["training"]["n_parameters"] == 8 * 16 + 16 + 16 + 1
    assert ln["training"]["best_epoch"] >= 1
    ln_hist = ln["training"]["history"]
    assert max(h["val_ndcg10"] for h in ln_hist) == ln["training"]["best_val_ndcg10"]


def test_coefficients_and_caveats():
    r = _results()
    coefs = r["models"]["pointwise_logistic"]["coefficients_standardized"]
    assert set(coefs) == set(FEATURES)
    assert all(isinstance(v, float) for v in coefs.values())
    assert len(r["caveats"]) >= 6
    joined = " ".join(r["caveats"]).lower()
    assert "synthetic" in joined and "proxy" in joined and "not online" in joined
    cm = r["click_model"]
    assert cm["ctr_smoothing_prior_strength"] == 5.0
    assert "0.75" in cm["examination"]
    assert r["dataset"]["train_clicks"]["clicks"] > 0
