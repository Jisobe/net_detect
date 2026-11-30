"""Manually judged retrieval relevance: export a blind sample, then score it.

``export_sample`` draws whole queries (so Precision@k can be computed exactly) from the
``structured+reformulation`` arm of ``retrieval_runs.json`` and writes their top-``k``
passages to a CSV with an empty ``relevant`` column. The keyword-proxy label is kept in
a separate key file, so the annotator does not see it.

``score_labels`` reads the filled CSV (``relevant`` = 1 / 0), recomputes P@1, P@k and
MRR from those judgments (``judged``) and reports agreement with the keyword proxy
(accuracy, Cohen's kappa, and the proxy's precision / recall against the human labels).
"""

from __future__ import annotations

import csv
import json

import numpy as np
import pandas as pd

from .. import config
from ..kb.ingest import read_chunks

LABEL_DIR = config.ARTIFACTS_DIR / "labels"
SAMPLE_CSV = LABEL_DIR / "relevance_sample.csv"
KEY_JSON = LABEL_DIR / "relevance_sample_key.json"


def export_sample(
    n_queries: int = 12,
    k: int = 5,
    arm: str = "structured+reformulation",
    seed: int = config.RANDOM_SEED,
    overwrite: bool = False,
) -> int:
    if SAMPLE_CSV.exists() and not overwrite:
        raise FileExistsError(
            f"{SAMPLE_CSV} exists (it may hold your labels); pass --overwrite to replace it"
        )
    runs = [
        r
        for r in json.loads((config.REPORTS_DIR / "retrieval_runs.json").read_text())
        if r["arm"] == arm
    ]
    rng = np.random.default_rng(seed)
    # Stratify: one query per (source, category) first, then fill at random.
    by_stratum: dict = {}
    for i, r in enumerate(runs):
        by_stratum.setdefault((r["source"], r["category"]), []).append(i)
    idx = [int(rng.choice(v)) for v in by_stratum.values()]
    rest = [i for i in range(len(runs)) if i not in idx]
    idx += [
        int(i)
        for i in rng.choice(
            rest, size=max(0, min(n_queries - len(idx), len(rest))), replace=False
        )
    ]
    picked = [runs[i] for i in idx[:n_queries]]

    chunks = {c.chunk_id: c for c in read_chunks()}
    rows, key = [], {}
    for r in picked:
        for rank, (cid, proxy) in enumerate(
            zip(r["retrieved"][:k], r["keyword_relevant"][:k]), start=1
        ):
            pair_id = f"q{r['query_id']}-r{rank}"
            c = chunks[cid]
            rows.append(
                {
                    "pair_id": pair_id,
                    "query_id": r["query_id"],
                    "rank": rank,
                    "source": r["source"],
                    "category": r["category"],
                    "query": r["query"],
                    "chunk_id": cid,
                    "document": c.title,
                    "section": c.section,
                    "passage": c.text,
                    "relevant": "",
                }
            )
            key[pair_id] = bool(proxy)
    rng.shuffle(rows)  # present pairs in random order to reduce rank bias
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    with SAMPLE_CSV.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    KEY_JSON.write_text(json.dumps(key, indent=1))
    return len(rows)


def _kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def score_labels(path=SAMPLE_CSV) -> dict:
    df = pd.read_csv(path, dtype={"relevant": "string"})
    df = df[df["relevant"].fillna("").str.strip().isin(["0", "1"])].copy()
    if df.empty:
        raise ValueError(
            f"no rows labelled yet: fill the `relevant` column of {path} with 1 or 0"
        )
    key = json.loads(KEY_JSON.read_text())
    df["judged"] = df["relevant"].astype(int)
    df["proxy"] = df["pair_id"].map(key).astype(int)
    df = df.sort_values(["query_id", "rank"])

    per_q = []
    for qid, g in df.groupby("query_id"):
        for col in ("judged", "proxy"):
            rel = g[col].to_numpy()
            first = np.flatnonzero(rel)
            per_q.append(
                {
                    "query_id": qid,
                    "source": g["source"].iloc[0],
                    "labels": col,
                    "P@1": float(rel[0]) if g["rank"].iloc[0] == 1 else np.nan,
                    "P@k": float(rel.mean()),
                    "MRR": 1.0 / (first[0] + 1) if len(first) else 0.0,
                }
            )
    pq = pd.DataFrame(per_q)
    summary = (
        pq.groupby(["source", "labels"])[["P@1", "P@k", "MRR"]]
        .mean()
        .round(3)
        .reset_index()
    )
    h, p = df["judged"].to_numpy(), df["proxy"].to_numpy()
    agreement = {
        "n_pairs": len(df),
        "n_queries": int(df["query_id"].nunique()),
        "accuracy": float((h == p).mean()),
        "cohens_kappa": _kappa(h, p),
        "proxy_precision": float(h[p == 1].mean()) if (p == 1).any() else None,
        "proxy_recall": float(p[h == 1].mean()) if (h == 1).any() else None,
    }
    out = {"agreement": agreement, "summary": summary.to_dict(orient="records")}
    (config.REPORTS_DIR / "relevance_labels.json").write_text(json.dumps(out, indent=2))
    fmt = lambda v: "n/a" if v is None else f"{v:.2f}"
    md = [
        "# Judged retrieval relevance vs. keyword proxy",
        "",
        f"{agreement['n_pairs']} labelled query–passage pairs over {agreement['n_queries']} queries.",
        "",
        summary.to_markdown(index=False),
        "",
        (
            f"Agreement with keyword proxy: accuracy {agreement['accuracy']:.2f}, "
            f"Cohen's kappa {agreement['cohens_kappa']:.2f}, proxy precision {fmt(agreement['proxy_precision'])}, "
            f"proxy recall {fmt(agreement['proxy_recall'])} (relative to the judged labels)."
        ),
    ]
    (config.REPORTS_DIR / "relevance_labels.md").write_text("\n".join(md) + "\n")
    return out
