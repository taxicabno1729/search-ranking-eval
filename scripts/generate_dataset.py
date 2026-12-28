#!/usr/bin/env python3
"""Generate a synthetic product search collection with graded relevance (seed 28).

  data/catalog.csv   1,200 products: title, category, brand, attrs, price, popularity
  data/queries.csv   350 unique queries (3 intent types) with a query-level split
  data/qrels.csv     graded relevance 0-3 for query/item pairs with rel > 0
  data/dataset_manifest.json

Relevance rule (hidden intent, never used as a feature):
  category match -> 1
  + brand match (when the query names a brand) -> +1
  + attribute match (when the query names an attribute) -> +1
  price > 1.15 x budget -> -1; price > 1.4 x budget -> -2; clipped to 0..3.
Queries are generated from a seed item so every query has at least one grade-2
or grade-3 item; a brand+attribute query has at least one grade-3 seed item.

    python3 scripts/generate_dataset.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SEED = 28
N_ITEMS = 1200
N_QUERIES = 350
N_TRAIN, N_VAL, N_TEST = 210, 70, 70

CATEGORIES = [
    {"name": "headphones", "attrs": ["wireless", "noise cancelling", "over ear", "earbud", "studio"], "price": 180.0},
    {"name": "laptop", "attrs": ["gaming", "ultrabook", "16gb ram", "oled screen", "refurbished"], "price": 1100.0},
    {"name": "camera", "attrs": ["mirrorless", "dslr", "4k video", "compact", "waterproof"], "price": 800.0},
    {"name": "coffee maker", "attrs": ["espresso", "drip", "single serve", "grinder", "portable"], "price": 150.0},
    {"name": "running shoes", "attrs": ["trail", "cushioned", "lightweight", "waterproof", "racing"], "price": 120.0},
    {"name": "smartwatch", "attrs": ["fitness", "gps", "heart rate", "amoled", "solar"], "price": 250.0},
    {"name": "backpack", "attrs": ["travel", "laptop", "waterproof", "hiking", "minimal"], "price": 90.0},
    {"name": "speaker", "attrs": ["bluetooth", "party", "bookshelf", "portable", "smart"], "price": 160.0},
    {"name": "monitor", "attrs": ["4k", "ultrawide", "gaming", "curved", "portable"], "price": 350.0},
    {"name": "keyboard", "attrs": ["mechanical", "wireless", "compact", "ergonomic", "rgb"], "price": 110.0},
    {"name": "tablet", "attrs": ["drawing", "android", "kids", "rugged", "stylus"], "price": 600.0},
    {"name": "vacuum", "attrs": ["robot", "cordless", "hepa", "pet", "handheld"], "price": 300.0},
]
BRANDS = [
    "aurex", "brynn", "cobalt", "daxin", "ember", "fenn", "grove", "helix", "iris", "juno",
    "kestrel", "lumen", "mako", "north", "opel", "pique", "quill", "rune", "sable", "taro",
    "umbra", "vanta", "woven", "xeno", "yarrow", "zephyr", "alba", "brisk", "cinder", "dune",
    "echelon", "flint", "gable", "harbor", "indigo", "jolt", "kite", "loft", "mica", "nexa",
]
MODIFIERS = ["pro", "max", "lite", "plus", "classic"]
QUERY_TYPES = [("brand_attr", 175), ("brand", 88), ("attr", 87)]
LEXICAL_NOISE_RATE = 0.30

# Lexical variants that do NOT token-match the catalogue attribute text; hidden
# relevance still uses the true attribute, so retrieval cannot be perfect.
ATTR_VARIANTS = {
    "wireless": "cordfree", "noise cancelling": "noise canceling", "over ear": "on ear",
    "earbud": "ear buds", "studio": "recording", "gaming": "gamer", "ultrabook": "ultra book",
    "16gb ram": "16 gb memory", "oled screen": "oled display", "refurbished": "refurb",
    "mirrorless": "mirror less", "dslr": "d slr", "4k video": "uhd video", "compact": "compakt",
    "waterproof": "water resistant", "espresso": "expresso", "drip": "dripping",
    "single serve": "single cup", "grinder": "grind", "portable": "portability",
    "trail": "trailing", "cushioned": "cushion", "lightweight": "light weight", "racing": "racer",
    "fitness": "fitnes", "gps": "geo track", "heart rate": "heartbeat", "amoled": "oled display",
    "solar": "sun powered", "travel": "traveller", "laptop": "notebook", "hiking": "hike",
    "minimal": "minimalist", "bluetooth": "blue tooth", "party": "disco", "bookshelf": "book shelf",
    "smart": "intelligent", "4k": "uhd", "ultrawide": "ultra wide", "curved": "curve",
    "mechanical": "mechanic", "ergonomic": "ergo", "rgb": "rainbow", "drawing": "draw",
    "android": "robot os", "kids": "children", "rugged": "rough", "stylus": "pen",
    "robot": "robotic", "cordless": "cord free", "hepa": "air filter", "pet": "pets",
    "handheld": "hand held",
}


def variant_attr(attr: str) -> str:
    if attr in ATTR_VARIANTS:
        return ATTR_VARIANTS[attr]
    toks = attr.split()
    idx = max(range(len(toks)), key=lambda i: len(toks[i]))
    t = toks[idx]
    toks[idx] = t[:-1] if len(t) > 3 else t + "z"
    return " ".join(toks)


def make_title(brand: str, cat_name: str, attrs: list[str], modifier: str, idx: int) -> str:
    parts = [brand, cat_name, *attrs]
    if modifier:
        parts.append(modifier)
    parts.append(f"m{idx:04d}")
    return " ".join(parts)


def relevance(item: dict, q: dict) -> int:
    cat = q["category"] if "category" in q else q["intent_category"]
    brand = q["brand"] if "brand" in q else q["intent_brand"]
    attr = q["attr"] if "attr" in q else q["intent_attr"]
    if item["category"] != cat:
        return 0
    rel = 1
    if brand is not None and item["brand"] == brand:
        rel += 1
    if attr is not None and attr in item["attrs_list"]:
        rel += 1
    if item["price"] > q["budget"] * 1.4:
        rel -= 2
    elif item["price"] > q["budget"] * 1.15:
        rel -= 1
    return int(max(0, min(3, rel)))


def main() -> int:
    rng = np.random.default_rng(SEED)

    # ---- catalog ----
    items = []
    for idx in range(1, N_ITEMS + 1):
        c = CATEGORIES[(idx - 1) % len(CATEGORIES)]
        brand = BRANDS[int(rng.integers(len(BRANDS)))]
        attrs = [str(a) for a in rng.choice(c["attrs"], size=2, replace=False)]
        price = float(np.clip(c["price"] * np.exp(rng.normal(0.0, 0.35)), 10.0, 5000.0))
        popularity = float(rng.beta(2.2, 2.8))
        modifier = MODIFIERS[int(rng.integers(len(MODIFIERS)))] if rng.random() < 0.60 else ""
        title = make_title(brand, c["name"], attrs, modifier, idx)
        items.append(
            {
                "item_id": f"I{idx:04d}",
                "title": title,
                "category": c["name"],
                "brand": brand,
                "attrs": "|".join(attrs),
                "attrs_list": attrs,
                "price": round(price, 2),
                "popularity": round(popularity, 4),
            }
        )
    by_brand_cat: dict[tuple[str, str], list[dict]] = {}
    for it in items:
        by_brand_cat.setdefault((it["brand"], it["category"]), []).append(it)

    # ---- queries ----
    qtypes = []
    for name, count in QUERY_TYPES:
        qtypes.extend([name] * count)
    rng.shuffle(qtypes)
    queries = []
    seen_text = set()
    for qi, qtype in enumerate(qtypes, start=1):
        for _attempt in range(500):
            seed_item = items[int(rng.integers(len(items)))]
            cat = seed_item["category"]
            if qtype == "brand_attr":
                brand = seed_item["brand"]
                attr = seed_item["attrs_list"][int(rng.integers(len(seed_item["attrs_list"])))]
            elif qtype == "brand":
                brand = seed_item["brand"]
                attr = None
            else:
                brand = None
                attr = seed_item["attrs_list"][int(rng.integers(len(seed_item["attrs_list"])))]
            q_brand, q_attr, noise = brand, attr, "none"
            if rng.random() < LEXICAL_NOISE_RATE:
                if brand is not None and (attr is None or rng.random() < 0.5):
                    q_brand = brand[:-1]
                    noise = "brand_typo"
                elif attr is not None:
                    q_attr = variant_attr(attr)
                    noise = "attr_variant"
                elif brand is not None:
                    q_brand = brand[:-1]
                    noise = "brand_typo"
            parts = []
            if q_brand is not None:
                parts.append(q_brand)
            parts.append(cat)
            if q_attr is not None:
                parts.append(q_attr)
            if qtype == "attr":
                # modifier token adds lexical noise and query-text variety
                parts.append(MODIFIERS[int(rng.integers(len(MODIFIERS)))])
            text = " ".join(parts)
            if text not in seen_text:
                break
        else:  # pragma: no cover - catalogue has plenty of unique intents
            raise RuntimeError("could not draw a unique query text")
        seen_text.add(text)
        budget = round(float(seed_item["price"] * rng.uniform(0.88, 1.25)), 2)
        queries.append(
            {
                "query_id": f"Q{qi:03d}", "query": text, "type": qtype,
                "budget": budget, "intent_category": cat, "intent_brand": brand,
                "intent_attr": attr, "seed_item": seed_item["item_id"],
                "lexical_noise": noise,
            }
        )

    # query-level split: shuffle query ids, zero overlap
    order = rng.permutation(len(queries))
    for rank, qi in enumerate(order):
        if rank < N_TRAIN:
            queries[qi]["split"] = "train"
        elif rank < N_TRAIN + N_VAL:
            queries[qi]["split"] = "val"
        else:
            queries[qi]["split"] = "test"

    # ---- qrels with graded relevance ----
    qrels = []
    for q in queries:
        for it in items:
            rel = relevance(it, q)
            if rel > 0:
                qrels.append({"query_id": q["query_id"], "item_id": it["item_id"], "rel": rel})

    DATA.mkdir(exist_ok=True)
    cat_df = pd.DataFrame(
        [{k: it[k] for k in ("item_id", "title", "category", "brand", "attrs", "price", "popularity")} for it in items]
    )
    cat_df.to_csv(DATA / "catalog.csv", index=False)
    qdf = pd.DataFrame(queries).sort_values("query_id").reset_index(drop=True)
    qdf[["query_id", "query", "type", "split", "budget", "intent_category", "intent_brand", "intent_attr", "seed_item", "lexical_noise"]].to_csv(
        DATA / "queries.csv", index=False
    )
    qrels_df = pd.DataFrame(qrels).sort_values(["query_id", "item_id"]).reset_index(drop=True)
    qrels_df.to_csv(DATA / "qrels.csv", index=False)

    grade_dist = qrels_df["rel"].value_counts().sort_index().to_dict()
    rel2 = qrels_df[qrels_df["rel"] >= 2].groupby("query_id").size()
    all_q = set(qdf["query_id"])
    rel2_full = rel2.reindex(sorted(all_q), fill_value=0)
    manifest = {
        "seed": SEED,
        "synthetic": True,
        "catalog_size": len(cat_df),
        "categories": [c["name"] for c in CATEGORIES],
        "brands": BRANDS,
        "queries": {
            "total": len(qdf),
            "types": qdf["type"].value_counts().to_dict(),
            "split": qdf["split"].value_counts().to_dict(),
            "split_sizes": {"train": N_TRAIN, "val": N_VAL, "test": N_TEST},
            "unique_query_texts": int(qdf["query"].nunique()),
            "budget_rule": "seed item price x Uniform(0.88, 1.25)",
            "lexical_noise": qdf["lexical_noise"].value_counts().to_dict(),
            "lexical_noise_rate": LEXICAL_NOISE_RATE,
        },
        "qrels": {
            "positive_pairs": len(qrels_df),
            "grade_distribution": {str(k): int(v) for k, v in grade_dist.items()},
            "relevant_grade_ge_2": int((qrels_df["rel"] >= 2).sum()),
            "per_query_grade_ge_2_min": int(rel2_full.min()),
            "per_query_grade_ge_2_mean": round(float(rel2_full.mean()), 2),
            "per_query_grade_ge_2_max": int(rel2_full.max()),
            "queries_with_grade_3": int((qrels_df[qrels_df["rel"] == 3]["query_id"].nunique())),
        },
        "relevance_rule": "category +1; brand match +1 (if query names brand); attr match +1 (if query names attr); price > 1.15x budget -1, > 1.4x budget -2; clipped 0..3",
        "query_generation": "seed item -> category; brand/attr sampled from seed item according to query type; budget from seed price; 30% of queries use a brand typo or attribute variant that does not token-match catalogue titles (relevance still uses true intent)",
    }
    (DATA / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"catalog {len(cat_df)}, queries {len(qdf)}, qrels {len(qrels_df)}")
    print("types", manifest["queries"]["types"], "splits", manifest["queries"]["split"])
    print("grades", manifest["qrels"]["grade_distribution"], "grade>=2 per query mean/min/max",
          manifest["qrels"]["per_query_grade_ge_2_mean"], manifest["qrels"]["per_query_grade_ge_2_min"],
          manifest["qrels"]["per_query_grade_ge_2_max"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
