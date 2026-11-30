"""Groundedness: share of generated claims traceable to the retrieved passages.

Each sentence / bullet of the generated diagnosis is a claim. A claim is
*passage-grounded* when its best embedding similarity to any sentence of the
retrieved passages is at least ``threshold`` or it shares most of its content
words with one; otherwise, if it restates the input telemetry, it is
*telemetry-grounded*; otherwise it is *ungrounded*. Citation accuracy checks that
an inline ``[n]`` points at a passage that actually supports the claim.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from ..generation import split_sentences
from ..retrieval import Passage, embed

STOP = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "for",
    "with",
    "by",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "it",
    "this",
    "that",
    "these",
    "those",
    "as",
    "at",
    "from",
    "into",
    "can",
    "may",
    "might",
    "should",
    "must",
    "will",
    "would",
    "not",
    "no",
    "if",
    "then",
    "than",
    "so",
    "such",
    "its",
    "their",
    "there",
    "which",
    "who",
    "what",
    "when",
    "where",
    "how",
    "also",
    "any",
    "all",
    "each",
    "per",
    "via",
}


def _content_words(text: str) -> set[str]:
    return {
        w
        for w in re.findall(r"[a-z0-9]+", text.lower())
        if w not in STOP and len(w) > 2
    }


def extract_claims(text: str) -> list[str]:
    claims = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "_")):
            continue
        line = re.sub(r"^([-*]|\d+[.)])\s+", "", line)
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z])", line):
            if len(_content_words(sent)) >= 3:
                claims.append(sent.strip())
    return claims


@dataclass
class GroundednessResult:
    n_claims: int
    passage_grounded: float
    telemetry_grounded: float
    ungrounded: float
    cited_claims: float
    citation_accuracy: float
    details: list[dict]


def groundedness(
    text: str,
    passages: list[Passage],
    telemetry: str,
    threshold: float = 0.6,
    overlap: float = 0.6,
) -> GroundednessResult:
    claims = extract_claims(text)
    if not claims:
        return GroundednessResult(0, 0.0, 0.0, 0.0, 0.0, 0.0, [])
    src = [
        (i, s)
        for i, p in enumerate(passages, start=1)
        for s in split_sentences(p.text) or [p.text]
    ]
    tel = split_sentences(telemetry) or [telemetry]
    clean_claims = [re.sub(r"\[\d+(,\s*\d+)*\]", "", c) for c in claims]
    vecs = embed(clean_claims + [s for _, s in src] + tel)
    cv, sv, tv = (
        vecs[: len(claims)],
        vecs[len(claims) : len(claims) + len(src)],
        vecs[len(claims) + len(src) :],
    )
    sim_src = cv @ sv.T if len(src) else np.zeros((len(claims), 0))
    sim_tel = cv @ tv.T

    details, n_pass, n_tel, n_cited, n_cite_ok = [], 0, 0, 0, 0
    for j, claim in enumerate(clean_claims):
        words = _content_words(claim)
        lex = [len(words & _content_words(s)) / max(len(words), 1) for _, s in src]
        best = int(np.argmax(sim_src[j])) if len(src) else -1
        supported_by = {
            src[i][0]
            for i in range(len(src))
            if sim_src[j, i] >= threshold or lex[i] >= overlap
        }
        restates_telemetry = sim_tel[j].max() >= threshold or (
            bool(re.search(r"\d", claim))
            and len(words & _content_words(telemetry)) / max(len(words), 1) >= overlap
        )
        status = (
            "passage"
            if supported_by
            else ("telemetry" if restates_telemetry else "ungrounded")
        )
        cites = {
            int(n)
            for grp in re.findall(r"\[(\d+(?:,\s*\d+)*)\]", claims[j])
            for n in grp.split(",")
        }
        if cites:
            n_cited += 1
            n_cite_ok += bool(cites & supported_by)
        n_pass += status == "passage"
        n_tel += status == "telemetry"
        details.append(
            {
                "claim": claims[j],
                "status": status,
                "cited": sorted(cites),
                "supported_by": sorted(supported_by),
                "best_similarity": float(sim_src[j, best]) if best >= 0 else 0.0,
            }
        )
    n = len(claims)
    return GroundednessResult(
        n,
        n_pass / n,
        n_tel / n,
        1 - (n_pass + n_tel) / n,
        n_cited / n,
        n_cite_ok / n_cited if n_cited else 0.0,
        details,
    )
