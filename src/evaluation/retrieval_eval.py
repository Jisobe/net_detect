"""Retrieval quality: Precision@k, Recall@k, Hit@k and MRR, as a three-arm ablation.

Arms (same query, same index):

1. ``raw`` - the free text alone (an engineer's report, or the profiler's plain-language telemetry description for SOFI faults).
2. ``structured`` - the pipeline's structured query: category title + description + symptom evidence (``retrieval.build_query``), no reformulation.
3. ``structured+reformulation`` - arm 2 plus the agentic step that re-queries with category terms when the best cosine is below the threshold.

Arm 2 - arm 1 is the effect of structuring the query with a category; arm 3 - arm 2 is
the effect of reformulation alone. For hand-written queries the category given to
arms 2 and 3 is the *gold* label, so those arms are an upper bound on what a perfectly
accurate profiler would get; for SOFI queries it is the profiler's own output.

Relevance judgments are produced automatically from each category's relevance
patterns in ``taxonomy.py`` (a chunk is relevant to a category when it matches at
least ``min_matches`` distinct patterns). The patterns share vocabulary with the
expansion terms, so absolute figures are optimistic; ``labeling.py`` exports a sample
for hand labelling and measures agreement with this proxy.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from .. import config, data
from ..classifier import FaultDetector
from ..kb.ingest import embedder_token_count, read_chunks
from ..retrieval import Retriever, VectorStore
from ..symptoms import profile
from ..taxonomy import CATEGORIES

ARMS = ("raw", "structured", "structured+reformulation")

# Hand-written symptom reports, phrased the way an engineer would describe them.
CANONICAL_QUERIES = {
    "link_down": [
        "Switch interface shows operational status down while admin status is up",
        "Uplink port went down, link light off, ifOperStatus lowerLayerDown",
        "Link flapping on core switch port, carrier transitions increasing",
    ],
    "device_unreachable": [
        "Core switch stopped answering ping and SNMP polls time out",
        "ICMP echo requests to the switch management address get no reply",
        "Monitoring lost the device: SNMP agent unreachable, 100% packet loss",
    ],
    "device_restart": [
        "sysUpTime went back to zero, the switch rebooted unexpectedly",
        "Device uptime reset and a coldStart trap was received",
        "Switch reloaded overnight, need to find out why it restarted",
    ],
    "traffic_loss": [
        "Interfaces are up but traffic through the switch dropped to almost zero",
        "Packets are being black-holed, throughput collapsed with no errors",
        "Users lost connectivity although links are up; forwarding seems broken",
    ],
    "interface_errors": [
        "Input errors and CRC errors increasing on a switch port",
        "FCS errors and late collisions suggest a duplex mismatch",
        "Suspected bad cable: alignment errors and runts on the interface",
    ],
    "packet_discards": [
        "Output discards rising on an uplink during peak hours",
        "Interface utilization near line rate and packets are being dropped",
        "Buffer overflow and queue drops on a congested link",
    ],
    "high_latency": [
        "Ping round-trip time to the switch increased tenfold",
        "High latency and jitter across the core, queueing delay suspected",
        "Response times degraded although there is no packet loss",
    ],
}


def build_qrels(chunks) -> dict[str, set[str]]:
    qrels = {}
    for key, cat in CATEGORIES.items():
        pats = [re.compile(p, re.IGNORECASE) for p in cat.relevance]
        qrels[key] = {
            c.chunk_id
            for c in chunks
            if sum(bool(p.search(f"{c.section} {c.text}")) for p in pats)
            >= cat.min_matches
        }
    return qrels


def metrics_at_k(retrieved: list[str], relevant: set[str], ks=(1, 3, 5, 10)) -> dict:
    out = {}
    for k in ks:
        hits = sum(1 for cid in retrieved[:k] if cid in relevant)
        out[f"P@{k}"] = hits / k
        out[f"R@{k}"] = hits / len(relevant) if relevant else 0.0
        out[f"Hit@{k}"] = float(hits > 0)
    rank = next(
        (i for i, cid in enumerate(retrieved, start=1) if cid in relevant), None
    )
    out["MRR"] = 1.0 / rank if rank else 0.0
    return out


def sofi_queries(max_per_category: int = 15) -> list[dict]:
    """Queries built from correctly detected faults in the SOFI test split, as the pipeline
    would build them, using the deployed detector (the one scored in classifier_metrics)."""
    df = data.load_dataset()
    df = df[data.assign_splits(df) == "test"]
    det = FaultDetector.load()
    df = df.assign(p=det.predict_proba(df))
    flagged = df[(df["p"] >= det.threshold) & (df["label"] == 1)]
    out, counts = [], {}
    for _, row in flagged.iterrows():
        prof = profile(row, row["p"])
        cat = prof.category
        if counts.get(cat, 0) >= max_per_category:
            continue
        counts[cat] = counts.get(cat, 0) + 1
        ranked = prof.ranked()
        out.append(
            {
                "category": cat,
                "text": prof.description,
                "evidence": [e for k, _ in ranked for e in prof.evidence.get(k, [])],
                "alt": [k for k, _ in ranked[1:3]],
                "source": "sofi-test",
            }
        )
    return out


def chunk_token_stats(chunks, limit: int = 256) -> dict:
    """Embedding-input length of every chunk under the embedder's tokenizer (+2 special tokens)."""
    lens = np.array([embedder_token_count(c.embedding_text()) + 2 for c in chunks])
    return {
        "n_chunks": len(lens),
        "limit": limit,
        "median": float(np.median(lens)),
        "p90": float(np.percentile(lens, 90)),
        "max": int(lens.max()),
        "n_over_limit": int((lens > limit).sum()),
    }


def run_arm(arm: str, q: dict, store: VectorStore, retriever: Retriever, k: int):
    evidence = q.get("evidence") or [q["text"]]
    if arm == "raw":
        return store.query(q["text"], k), False
    res = retriever.retrieve(
        q["category"],
        evidence,
        alt_categories=q.get("alt"),
        agentic=(arm == "structured+reformulation"),
    )
    return res.passages, res.reformulated


def _fmt(mean: float, hits: int, n: int) -> str:
    return f"{mean:.2f} ({hits}/{n})"


def evaluate_retrieval(k: int = 10, include_sofi: bool = True) -> dict:
    chunks = read_chunks()
    qrels = build_qrels(chunks)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "qrels.json").write_text(
        json.dumps({c: sorted(v) for c, v in qrels.items()}, indent=1)
    )

    queries = [
        {"category": c, "text": q, "source": "hand-written"}
        for c, qs in CANONICAL_QUERIES.items()
        for q in qs
    ]
    if include_sofi:
        queries += sofi_queries()

    store = VectorStore()
    retriever = Retriever(store, k=k)
    rows, runs = [], []
    for qi, q in enumerate(queries):
        for arm in ARMS:
            passages, reformulated = run_arm(arm, q, store, retriever, k)
            ids = [p.chunk_id for p in passages]
            m = metrics_at_k(ids, qrels[q["category"]])
            rows.append(
                {
                    "query_id": qi,
                    "category": q["category"],
                    "source": q["source"],
                    "arm": arm,
                    "reformulated": reformulated,
                    "top1_cosine": passages[0].score if passages else 0.0,
                    **m,
                }
            )
            runs.append(
                {
                    "query_id": qi,
                    "source": q["source"],
                    "category": q["category"],
                    "arm": arm,
                    "query": q["text"],
                    "evidence": q.get("evidence"),
                    "retrieved": ids,
                    "keyword_relevant": [cid in qrels[q["category"]] for cid in ids],
                }
            )

    df = pd.DataFrame(rows)
    metric_cols = ["P@1", "P@3", "P@5", "P@10", "R@10", "Hit@1", "Hit@5", "MRR"]
    summary = (
        df.groupby(["source", "arm"], sort=False)
        .agg(
            n=("query_id", "size"),
            reformulation_rate=("reformulated", "mean"),
            **{c: (c, "mean") for c in metric_cols},
        )
        .round(3)
        .reset_index()
    )
    hits = (
        df.assign(p1=df["P@1"] > 0, h5=df["Hit@5"] > 0)
        .groupby(["source", "arm"], sort=False)[["p1", "h5", "reformulated"]]
        .sum()
        .astype(int)
        .reset_index()
    )
    best = df[df["arm"] == "structured+reformulation"]
    by_cat = (
        best.groupby(["source", "category"])[metric_cols].mean().round(3).reset_index()
    )
    by_cat.insert(2, "n", best.groupby(["source", "category"]).size().to_numpy())
    tokens = chunk_token_stats(chunks)

    result = {
        "k": k,
        "n_queries": int(df["query_id"].nunique()),
        "n_queries_by_source": df[df["arm"] == "raw"]["source"]
        .value_counts()
        .to_dict(),
        "relevant_chunks_per_category": {c: len(v) for c, v in qrels.items()},
        "chunk_tokens": tokens,
        "summary": summary.to_dict(orient="records"),
        "counts": hits.to_dict(orient="records"),
        "by_category_reformulation_arm": by_cat.to_dict(orient="records"),
    }
    (config.REPORTS_DIR / "retrieval_metrics.json").write_text(
        json.dumps(result, indent=2)
    )
    (config.REPORTS_DIR / "retrieval_runs.json").write_text(json.dumps(runs, indent=1))

    table = [
        "| query set | arm | n | reformulated | P@1 (hits/n) | P@5 | Hit@5 (hits/n) | MRR |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s, h in zip(summary.to_dict(orient="records"), hits.to_dict(orient="records")):
        table.append(
            f"| {s['source']} | {s['arm']} | {s['n']} | {h['reformulated']}/{s['n']} | "
            f"{_fmt(s['P@1'], h['p1'], s['n'])} | {s['P@5']:.2f} | "
            f"{_fmt(s['Hit@5'], h['h5'], s['n'])} | {s['MRR']:.2f} |"
        )
    md = [
        "# Retrieval evaluation",
        "",
        (
            f"{result['n_queries']} queries ({', '.join(f'{n} {s}' for s, n in result['n_queries_by_source'].items())}), "
            f"k = {k}, {tokens['n_chunks']} chunks. Relevance = category keyword patterns (see `qrels.json`)."
        ),
        "",
        (
            "Arms: `raw` = free text only; `structured` = category + evidence query (gold category for "
            "hand-written queries); `structured+reformulation` = plus the agentic re-query when best cosine < "
            f"{config.RETRIEVAL_CONFIDENCE_THRESHOLD}."
        ),
        "",
        "## Overall",
        "",
        *table,
        "",
        "## Full metrics",
        "",
        summary.to_markdown(index=False),
        "",
        "## By category (structured+reformulation arm)",
        "",
        by_cat.to_markdown(index=False),
        "",
        (
            f"Chunk embedding length (word pieces incl. special tokens): median {tokens['median']:.0f}, "
            f"p90 {tokens['p90']:.0f}, max {tokens['max']}; {tokens['n_over_limit']} of {tokens['n_chunks']} "
            f"exceed the {tokens['limit']}-token encoder limit."
        ),
        "",
        "Relevant chunks per category: "
        + ", ".join(
            f"{c}={n}" for c, n in result["relevant_chunks_per_category"].items()
        ),
    ]
    (config.REPORTS_DIR / "retrieval_metrics.md").write_text("\n".join(md) + "\n")
    return result
