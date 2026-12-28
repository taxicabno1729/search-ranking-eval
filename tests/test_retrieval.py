"""Tokenizer, BM25, TF-IDF cosine and query-only category hint."""
import numpy as np
import pandas as pd

from src.retrieval import BM25Index, build_tfidf, category_hint, tfidf_similarities, tokenize


def test_tokenize_lowercases_and_splits():
    assert tokenize("Aurex 16GB RAM, 4K-video!") == ["aurex", "16gb", "ram", "4k", "video"]


def test_bm25_ranks_exact_match_first_and_is_deterministic():
    titles = ["aurex headphones wireless", "brynn laptop gaming", "cobalt headphones studio", "aurex laptop pro"]
    idx = BM25Index(titles)
    top = idx.top_k("aurex headphones", k=3)
    assert top[0][0] == 0  # matches both query terms
    assert len(top) == 3
    # scores are non-negative, top sorted descending, deterministic ties by index
    scores = idx.scores("aurex headphones")
    assert np.all(scores >= 0)
    order = [i for i, _ in idx.top_k("aurex headphones", k=4)]
    assert order == sorted(range(4), key=lambda i: (-scores[i], i))
    # unknown query term yields zero scores and index-ordered tie break
    assert idx.top_k("zzzz", k=2) == [(0, 0.0), (1, 0.0)]


def test_bm25_frequency_and_length_normalisation_toy():
    # doc with term repeated twice should outrank doc with term once when lengths equal
    idx = BM25Index(["x a a", "x a y", "b c d"])
    s = idx.scores("a")
    assert s[0] > s[1] > 0 and s[2] == 0
    assert np.array_equal(idx.scores(""), np.zeros(3))


def test_tfidf_cosine_bounds_and_self_similarity():
    cat = pd.DataFrame({"title": ["aurex headphones wireless", "brynn laptop gaming", "cobalt headphones studio"]})
    vec, mat = build_tfidf(cat)
    sims = tfidf_similarities(vec, mat, "aurex headphones wireless")
    assert sims.shape == (3,)
    assert sims[0] == float(np.max(sims))
    assert np.all((sims >= 0) & (sims <= 1.0000001))
    assert sims[1] == 0.0


def test_category_hint_uses_longest_category_match():
    cat = pd.DataFrame({"category": ["headphones", "coffee maker", "speaker"]})
    assert category_hint("aurex headphones wireless", cat) == "headphones"
    assert category_hint("brynn coffee maker espresso", cat) == "coffee maker"
    assert category_hint("aurex wireless", cat) is None
    assert category_hint("bluetooth speaker", cat) == "speaker"
