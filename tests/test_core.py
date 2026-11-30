"""Unit tests that run without downloaded data (synthetic SOFI-shaped frames)."""

import math

import numpy as np
import pandas as pd
import pytest
from netdiag import data, symptoms
from netdiag.classifier import TrafficDropHeuristic, best_f1_threshold
from netdiag.evaluation.compare import has_sections, remediation_steps, term_coverage
from netdiag.evaluation.groundedness import extract_claims
from netdiag.evaluation.labeling import _kappa
from netdiag.evaluation.retrieval_eval import metrics_at_k
from netdiag.generation import ExtractiveBackend, build_user_prompt, split_sentences
from netdiag.kb.ingest import (
    chunk_document,
    parse_html,
    parse_rfc,
    parse_wikipedia,
    word_count,
)
from netdiag.retrieval import Passage, Retriever, build_query
from netdiag.taxonomy import CATEGORIES


def synthetic_sofi(n=40, device="sw", start=1_560_000_000, drop_at=None, label_at=()):
    rows = []
    for i in range(n):
        traffic = 100_000.0 if drop_at is None or i < drop_at else 300.0
        r = {
            "device": device,
            "timestamp": start + 180 * i,
            "range": 61,
            "ICMP_ping": 1,
            "ICMP_loss": 0.0,
            "ICMP_response_time": 0.012,
            "Device_uptime": 1000 + 165 * i,
            "SNMP_availability": 1,
            "class": "F" if i in label_at else "NE",
        }
        for itf in data.INTERFACES:
            for c in data.COUNTERS:
                r[f"{itf}_{c}"] = traffic if "Bits" in c else 0
            r[f"{itf}_Operational_status"] = 1
            r[f"{itf}_Speed"] = 1_000_000_000
            r[f"{itf}_Interface_type"] = 6
        rows.append(r)
    df = pd.DataFrame(rows)
    df["label"] = (df["class"] == "F").astype(int)
    return df


def test_clean_replaces_sentinels():
    df = synthetic_sofi(5)
    df.loc[0, "ICMP_ping"] = -1
    df.loc[1, "IN_Bits_received"] = -2
    df.loc[2, "IN_Operational_status"] = 0
    df.loc[3, "ICMP_loss"] = 666.667
    out = data.clean(df)
    assert math.isnan(out.loc[0, "ICMP_ping"])
    assert math.isnan(out.loc[1, "IN_Bits_received"])
    assert math.isnan(out.loc[2, "IN_Operational_status"])
    assert math.isnan(out.loc[3, "ICMP_loss"])
    assert out.loc[4, "EX_Bits_sent"] == 100_000


def test_features_are_causal():
    """Changing a future sample must not change features of earlier samples."""
    a = data.add_features(data.clean(synthetic_sofi(30)))
    b_raw = synthetic_sofi(30)
    b_raw.loc[25:, "EX_Bits_received"] = 5
    b = data.add_features(data.clean(b_raw))
    cols = data.feature_columns(a)
    pd.testing.assert_frame_equal(a.loc[:24, cols], b.loc[:24, cols])


def test_traffic_drop_is_visible_in_features():
    df = data.add_features(data.clean(synthetic_sofi(30, drop_at=20)))
    assert df.loc[21, "total_traffic__log_ratio"] < -3
    assert abs(df.loc[15, "total_traffic__log_ratio"]) < 1e-9


def test_rolling_baseline_resets_on_gap():
    df = synthetic_sofi(20)
    df.loc[10:, "timestamp"] += 10_000  # collection gap
    out = data.add_features(data.clean(df))
    assert out.loc[10, "segment"] != out.loc[9, "segment"]
    assert math.isnan(out.loc[10, "EX_Bits_received__baseline"])


def test_splits_keep_time_blocks_together():
    frames = [
        synthetic_sofi(
            480, device=d, label_at=set(range(0, 480, 37)), start=1_560_000_000
        )
        for d in ("a", "b")
    ]
    df = pd.concat(frames, ignore_index=True)
    split = data.assign_splits(df, block_hours=1)
    block = df["timestamp"] // 3600
    assert (pd.crosstab(block, split) > 0).sum(axis=1).max() == 1
    assert set(split) == {"train", "test"}
    # the test split gets at least three fault-bearing blocks, and about 15% of rows
    assert df.loc[split == "test"].groupby(block)["label"].max().sum() >= 3
    assert 0.1 < (split == "test").mean() < 0.3


def test_split_groups_merge_episode_crossing_block_boundary():
    # 20 polls an hour; a fault episode at polls 18-22 crosses the boundary between hours 0 and 1
    df = synthetic_sofi(
        60, label_at=set(range(18, 23)), start=1_560_000_000 - 1_560_000_000 % 3600
    )
    groups = data.split_groups(df, block_hours=1)
    assert groups[17] == groups[23]  # hours 0 and 1 merged
    assert groups[45] != groups[0]  # hour 2 untouched


def test_random_row_split_is_stratified():
    df = synthetic_sofi(400, label_at=set(range(0, 400, 10)))
    split = data.random_row_splits(df)
    assert set(split) == {"train", "test"}
    assert df.loc[split == "test", "label"].mean() == pytest.approx(0.1, abs=0.02)


def test_profiler_detects_traffic_loss():
    df = data.add_features(data.clean(synthetic_sofi(30, drop_at=20)))
    prof = symptoms.profile(df.loc[22], 0.9)
    assert prof.category == "traffic_loss"
    assert "Traffic loss" in prof.description
    assert "probability 0.90" in prof.description


def test_profiler_detects_link_down_and_errors():
    df = data.add_features(data.clean(synthetic_sofi(30)))
    row = df.loc[25].copy()
    row["EX_Operational_status"] = 2
    assert symptoms.profile(row).category == "link_down"
    row = df.loc[25].copy()
    row["IN_Inbound_packets_with_errors"] = 40
    row["IN_Inbound_packets_with_errors__excess"] = 40
    assert symptoms.profile(row).category == "interface_errors"


def test_profiler_defaults_to_unclassified():
    df = data.add_features(data.clean(synthetic_sofi(30)))
    assert symptoms.profile(df.loc[25]).category == "unclassified"


def test_metrics_at_k():
    m = metrics_at_k(["a", "x", "b", "y"], {"a", "b", "c", "d"}, ks=(1, 3))
    assert m["P@1"] == 1.0 and m["R@1"] == 0.25
    assert m["P@3"] == pytest.approx(2 / 3) and m["R@3"] == 0.5
    assert m["MRR"] == 1.0
    assert metrics_at_k(["x"], {"a"}, ks=(1,))["MRR"] == 0.0


def test_rfc_parser_and_chunker_skip_boilerplate():
    text = (
        "1.  Introduction\n\n"
        + "The ifOperStatus object reports the state. " * 40
        + "\n\nRFC 2863          The Interfaces Group MIB            June 2000\n"
        "McCloghrie & Kastenholz     Standards Track                    [Page 3]\n\n"
        "8.  References\n\n" + "[1] Some reference text here please. " * 20
    )
    chunks = chunk_document("rfc", "RFC", "u", parse_rfc(text), size=100, overlap=10)
    assert chunks and all(c.section == "1.  Introduction" for c in chunks)
    assert not any("Page 3" in c.text for c in chunks)


def test_rfc_parser_handles_unnumbered_headings_and_bare_running_headers():
    body = "   The gateway sends an echo reply message to the source host. " * 30
    text = (
        f"Introduction\n\n{body}\n\n[Page 2]\n\fSeptember 1981\nRFC 792\n\n"
        f"Echo or Echo Reply Message\n\n{body}\n"
    )
    pairs = list(parse_rfc(text))
    assert {s for s, _ in pairs} == {"Introduction", "Echo or Echo Reply Message"}
    assert not any("September 1981" in p or "RFC 792" in p for _, p in pairs)


def test_chunker_respects_token_budget():
    pairs = [("Sec", " ".join(f"w{i}" for i in range(400)))]
    # count tokens as words: budget 60 minus the 3-word "T - Sec:" prefix -> at most 57 words
    chunks = chunk_document(
        "d",
        "T",
        "u",
        pairs,
        size=180,
        overlap=10,
        token_budget=60,
        count_tokens=word_count,
    )
    assert len(chunks) > 5
    assert all(word_count(c.embedding_text()) <= 60 for c in chunks)
    # without a budget the word limit applies
    assert (
        max(
            word_count(c.text)
            for c in chunk_document("d", "T", "u", pairs, size=180, overlap=10)
        )
        == 180
    )


def test_html_parser_tracks_sections():
    html = (
        "<html><body><main><h2>Basic Connectivity Tests¶</h2><p>Use ping and traceroute to verify "
        "reachability.</p><nav>skip me</nav></main></body></html>"
    )
    assert list(parse_html(html)) == [
        ("Basic Connectivity Tests", "Use ping and traceroute to verify reachability.")
    ]


def test_wikipedia_parser_sections():
    pairs = list(
        parse_wikipedia(
            "Intro text here.\n\n== Causes ==\nCable faults cause errors.\n\n== See also ==\nX"
        )
    )
    assert ("Causes", "Cable faults cause errors.") in pairs


class FakeStore:
    """Stands in for the Chroma vector store: returns canned passages per query, no embeddings."""

    def __init__(self, first_score, expansion_hits=()):
        self.first_score = first_score
        self.expansion_hits = list(expansion_hits)
        self.queries = []

    def query(self, text, k):
        self.queries.append(text)
        if len(self.queries) == 1:
            return [Passage("orig", "Doc", "Sec", "u", "text", self.first_score)]
        return self.expansion_hits


def test_build_query_uses_category_and_evidence():
    q = build_query("traffic_loss", ["traffic down 99%", "all interfaces up"])
    assert q.startswith(CATEGORIES["traffic_loss"].title)
    assert "traffic down 99%; all interfaces up" in q


def test_retriever_skips_reformulation_when_confident():
    store = FakeStore(first_score=0.9)
    res = Retriever(store, k=5, threshold=0.45).retrieve(
        "traffic_loss", ["x"], alt_categories=["link_down"]
    )
    assert not res.reformulated and len(store.queries) == 1
    assert res.confidence == 0.9


def test_retriever_reformulates_and_merges_when_low_confidence():
    better = Passage("better", "Doc", "Sec", "u", "text", 0.7)
    store = FakeStore(first_score=0.2, expansion_hits=[better])
    res = Retriever(store, k=5, threshold=0.45).retrieve(
        "traffic_loss", ["x"], alt_categories=["traffic_loss", "link_down"]
    )
    # one expansion for the category itself, one for the distinct alternative
    assert res.reformulated and len(store.queries) == 3
    assert CATEGORIES["link_down"].query_terms in store.queries[-1]
    assert [p.chunk_id for p in res.passages] == ["better", "orig"]


def test_retriever_agentic_flag_disables_reformulation():
    store = FakeStore(
        first_score=0.1, expansion_hits=[Passage("b", "D", "S", "u", "t", 0.8)]
    )
    res = Retriever(store, threshold=0.45).retrieve(
        "traffic_loss", ["x"], agentic=False
    )
    assert not res.reformulated and len(store.queries) == 1


def test_feature_columns_exclude_identifiers():
    df = data.add_features(data.clean(synthetic_sofi(10)))
    cols = data.feature_columns(df)
    assert not {"timestamp", "range", "label", "device", "Device_uptime"} & set(cols)
    assert np.isfinite(df[cols].select_dtypes("number").fillna(0).to_numpy()).all()


def test_traffic_drop_heuristic_ranks_drops_higher():
    X = pd.DataFrame({"total_traffic__log_ratio": [0.0, -4.0, np.nan, -1.0]})
    p = TrafficDropHeuristic().fit(X).predict_proba(X)[:, 1]
    assert p[1] > p[3] > p[0] == p[2]


def test_best_f1_threshold_separates_perfectly():
    y = np.array([0, 0, 0, 1, 1])
    assert best_f1_threshold(y, np.array([0.1, 0.2, 0.3, 0.8, 0.9])) == pytest.approx(
        0.8
    )


def test_claim_extraction_and_rag_metrics():
    text = (
        "## Likely root cause\nA duplex mismatch on the uplink port [1].\n\n## Explanation\nx\n\n"
        "## Remediation steps\n1. Check autonegotiation settings on both ends [2].\n"
        "2. Replace the patch cable if CRC errors persist.\n"
    )
    claims = extract_claims(text)
    assert len(claims) == 3 and not any(c.startswith("#") for c in claims)
    assert remediation_steps(text) == 2
    assert has_sections(text) == 0.75
    assert term_coverage(text, "interface_errors") > 0


def test_split_sentences_filters_fragments():
    s = split_sentences(
        "Check the cable on both ends of the link. Ok. Replace the transceiver if errors persist."
    )
    assert s == [
        "Check the cable on both ends of the link.",
        "Replace the transceiver if errors persist.",
    ]


def test_user_prompt_numbers_passages():
    passages = [
        Passage("a", "RFC 2863", "3.1", "u", "ifOperStatus text", 0.7),
        Passage("b", "Wiki", "Intro", "u", "other text", 0.6),
    ]
    prompt = build_user_prompt(
        "telemetry here", "link_down", [("link_down", 1.0)], passages
    )
    assert "[1] RFC 2863, 3.1" in prompt and "[2] Wiki, Intro" in prompt
    assert "<telemetry>\ntelemetry here" in prompt


def test_extractive_backend_without_passages():
    out = ExtractiveBackend().diagnose("x", "traffic_loss", [("traffic_loss", 1.0)], [])
    assert out.startswith("## Likely root cause") and "No supporting passages" in out


def test_kappa():
    a = np.array([1, 1, 0, 0])
    assert _kappa(a, a) == 1.0
    assert _kappa(a, 1 - a) == -1.0
