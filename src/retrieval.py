"""Lexical retrieval helpers: tokenizer, BM25, TF-IDF cosine, category hint."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())


class BM25Index:
    """Okapi BM25 over tokenized titles (k1=1.5, b=0.75)."""

    def __init__(self, titles: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs = [tokenize(t) for t in titles]
        self.n_docs = len(self.docs)
        self.doc_len = np.array([len(d) for d in self.docs], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 0.0
        self.tfs = [Counter(d) for d in self.docs]
        df = Counter()
        for d in self.docs:
            df.update(set(d))
        self.idf = {
            term: float(np.log(1.0 + (self.n_docs - n + 0.5) / (n + 0.5)))
            for term, n in df.items()
        }

    def scores(self, query: str) -> np.ndarray:
        q_tokens = tokenize(query)
        out = np.zeros(self.n_docs, dtype=float)
        if not q_tokens:
            return out
        for term in q_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self.tfs):
                f = tf.get(term, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1.0 - self.b + self.b * self.doc_len[i] / max(self.avgdl, 1e-12))
                out[i] += idf * (f * (self.k1 + 1.0)) / denom
        return out

    def top_k(self, query: str, k: int = 50) -> list[tuple[int, float]]:
        """Return [(catalog_index, score)] sorted by (-score, index)."""
        s = self.scores(query)
        order = np.lexsort((np.arange(self.n_docs), -s))
        return [(int(i), float(s[i])) for i in order[:k]]


def build_tfidf(catalog: pd.DataFrame) -> tuple[TfidfVectorizer, object]:
    vec = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b[a-z0-9]+\b", norm="l2")
    matrix = vec.fit_transform(catalog["title"].tolist())
    return vec, matrix


def tfidf_similarities(vec: TfidfVectorizer, matrix, query: str) -> np.ndarray:
    q = vec.transform([str(query).lower()])
    return np.asarray((matrix @ q.T).todense()).ravel()


def category_hint(query: str, catalog: pd.DataFrame) -> str | None:
    """Infer a category from query tokens only (longest category name fully present)."""
    q_tokens = set(tokenize(query))
    matches = []
    for cat in sorted(catalog["category"].dropna().unique()):
        toks = set(tokenize(cat))
        if toks and toks.issubset(q_tokens):
            matches.append((len(toks), str(cat)))
    if not matches:
        return None
    matches.sort(reverse=True)
    return matches[0][1]
