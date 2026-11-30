"""Quantify what RAG adds on top of the classifier, and what an LLM adds over extraction.

Arms run on the same detector-flagged samples from the SOFI test split:

A. ``detector`` - fault / no-fault verdict and probability only.
B. ``detector+profile`` - plus the inferred symptom category and its evidence.
C. ``detector+RAG (<backend>)`` - full pipeline: retrieved passages + generated diagnosis,
   once per generation backend. All C arms share the *same* retrieved passages (no LLM
   query rewriting), so differences between them come from generation alone.

Automatic proxies per arm: remediation steps offered, category terminology coverage,
citations, groundedness, citation accuracy and time-to-output. Whether this shortens
diagnosis for engineers needs a user study (see README).
"""

from __future__ import annotations

import json
import re
import time

import pandas as pd

from .. import config, data
from ..generation import generate, get_backend
from ..pipeline import DiagnosisAssistant
from ..taxonomy import CATEGORIES
from .groundedness import groundedness


def remediation_steps(text: str) -> int:
    m = re.search(
        r"#+\s*Remediation[^\n]*\n(.*?)(\n#+\s|\Z)", text, re.DOTALL | re.IGNORECASE
    )
    return len(re.findall(r"^\s*\d+[.)]\s", m.group(1), re.MULTILINE)) if m else 0


def has_sections(text: str) -> float:
    """Share of the four required report sections present."""
    heads = ("likely root cause", "explanation", "remediation", "confidence")
    found = {
        h for h in heads if re.search(rf"^#+\s*{h}", text, re.IGNORECASE | re.MULTILINE)
    }
    return len(found) / len(heads)


def term_coverage(text: str, category: str) -> float:
    pats = CATEGORIES[category].relevance
    return (
        sum(bool(re.search(p, text, re.IGNORECASE)) for p in pats) / len(pats)
        if pats
        else 0.0
    )


def profile_only_text(report) -> str:
    prof = report.profile
    cat = CATEGORIES[prof.category]
    ev = "; ".join(e for k, _ in prof.ranked() for e in prof.evidence.get(k, []))
    return f"{report.classifier_only()}\nSuspected: {cat.title}. {cat.description}\nEvidence: {ev or 'none'}"


def run_comparison(
    n_samples: int = 20,
    backends=("extractive",),
    seed: int = config.RANDOM_SEED,
    verbose: bool = True,
) -> dict:
    df = data.load_dataset()
    df = df[data.assign_splits(df) == "test"]
    # Retrieval is shared by every arm: deterministic reformulation only.
    assistant = DiagnosisAssistant("extractive", llm_rewrite=False)
    df = df.assign(p=assistant.detector.predict_proba(df))
    flagged = df[df["p"] >= assistant.detector.threshold]
    sample = flagged.sample(min(n_samples, len(flagged)), random_state=seed)
    gens = {name: get_backend(name) for name in backends}

    rows, examples = [], {}
    for i, (_, row) in enumerate(sample.iterrows(), start=1):
        t0 = time.perf_counter()
        report = assistant.diagnose(row, generate_text=False)
        t_det = report.timings["classify_s"]
        t_prof = time.perf_counter() - t0
        cat = report.profile.category
        ranked = report.profile.ranked()
        arms = [
            ("A detector", report.classifier_only(), t_det, None),
            ("B detector+profile", profile_only_text(report), t_prof, None),
        ]
        for name, backend in gens.items():
            t1 = time.perf_counter()
            dx = generate(
                backend,
                report.profile.description,
                cat,
                ranked,
                report.retrieval.passages,
            )
            t_gen = time.perf_counter() - t1
            g = groundedness(
                dx.text, report.retrieval.passages, report.profile.description
            )
            arms.append(
                (
                    f"C detector+RAG ({name})",
                    dx.text,
                    t_det + report.timings["retrieve_s"] + t_gen,
                    g,
                )
            )
            if name not in examples:
                report.diagnosis = dx
                examples[name] = {
                    "markdown": report.to_markdown(),
                    "groundedness": g.details,
                }
        for arm, text, latency, g in arms:
            rows.append(
                {
                    "arm": arm,
                    "category": cat,
                    "true_fault": int(row["label"]),
                    "words": len(text.split()),
                    "sections_present": has_sections(text),
                    "remediation_steps": remediation_steps(text),
                    "category_term_coverage": term_coverage(text, cat),
                    "citations": len(re.findall(r"\[\d+(?:,\s*\d+)*\]", text)),
                    "n_claims": g.n_claims if g else None,
                    "passage_grounded": g.passage_grounded if g else None,
                    "telemetry_grounded": g.telemetry_grounded if g else None,
                    "ungrounded": g.ungrounded if g else None,
                    "citation_accuracy": g.citation_accuracy
                    if g and g.cited_claims
                    else None,
                    "latency_s": latency,
                }
            )
        if verbose:
            print(f"  sample {i}/{len(sample)} ({cat}) done")

    res = pd.DataFrame(rows)
    summary = (
        res.groupby("arm", sort=False).mean(numeric_only=True).round(3).reset_index()
    )
    out = {
        "backends": {n: getattr(b, "model", n) for n, b in gens.items()},
        "n_samples": len(sample),
        "true_faults_in_sample": int(sample["label"].sum()),
        "precision_of_flagged_samples": float(sample["label"].mean()),
        "categories": res[res["arm"] == "A detector"]["category"]
        .value_counts()
        .to_dict(),
        "summary": summary.astype(object)
        .where(summary.notna(), None)
        .to_dict(orient="records"),
    }
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "rag_comparison.json").write_text(
        json.dumps(
            out | {"examples": examples, "per_sample": res.to_dict(orient="records")},
            indent=2,
            default=str,
        )
    )
    md = [
        "# Classifier vs. classifier + RAG",
        "",
        f"{out['n_samples']} detector-flagged samples from the SOFI test split "
        f"({out['true_faults_in_sample']} are true faults). Generation backends: "
        + ", ".join(f"{n} ({m})" for n, m in out["backends"].items())
        + ".",
        "",
        (
            "Groundedness and citation accuracy apply to generated text only (arms C). "
            "Citation accuracy is computed over claims that carry a citation."
        ),
        "",
        summary.to_markdown(index=False),
        "",
    ]
    for name, ex in examples.items():
        md += [f"## Example output ({name})", "", ex["markdown"], ""]
    (config.REPORTS_DIR / "rag_comparison.md").write_text("\n".join(md) + "\n")
    return out
