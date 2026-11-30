"""Figures for the final report: EDA, detector results, retrieval ablation, RAG comparison
and the system architecture diagram. Written to ``artifacts/figures/`` as PNG.

Every figure reads only the SOFI data and the JSON/CSV reports produced by the other
commands, so ``netdiag figures`` can be rerun at any time.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import precision_recall_curve, roc_curve

from . import config, data
from .classifier import DISPLAY

FIG_DIR = config.ARTIFACTS_DIR / "figures"
# Validated categorical palette, used in fixed order (never cycled).
SERIES = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CLASS_COLORS = {0: SERIES[0], 1: SERIES[1]}
CLASS_NAMES = {0: "NE (no error)", 1: "F (fault)"}
MODEL_ORDER = [
    "majority",
    "traffic_drop_heuristic",
    "logistic_regression",
    "gbdt",
    "random_forest",
    "mlp",
]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "lines.linewidth": 2,
    }
)


def _save(fig, name: str) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return str(path)


def _report(name: str):
    path = config.REPORTS_DIR / name
    return json.loads(path.read_text()) if path.exists() else None


# --------------------------------------------------------------------------- EDA


def fig_class_distribution(df: pd.DataFrame) -> str:
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1, 2.4]}
    )
    counts = df.groupby(["device", "label"]).size().unstack(fill_value=0)
    x = np.arange(len(counts))
    for j, lab in enumerate((0, 1)):
        bars = a.bar(
            x + (j - 0.5) * 0.38,
            counts[lab],
            0.36,
            color=CLASS_COLORS[lab],
            label=CLASS_NAMES[lab],
        )
        a.bar_label(bars, fmt="%d", fontsize=8, color=TEXT, padding=2)
    a.set_yscale("log")
    a.set_xticks(x, counts.index)
    a.set_ylabel("samples (log scale)")
    a.set_title("Class balance per switch")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)

    day = pd.to_datetime(df["timestamp"], unit="s").dt.date
    per_day = df.assign(day=day).groupby("day")["label"].agg(["size", "sum"])
    per_day = per_day / 2  # both switches observe the same samples / episodes
    labels = [d.strftime("%m-%d") for d in per_day.index]
    b.bar(range(len(per_day)), per_day["sum"], color=CLASS_COLORS[1], width=0.7)
    b.set_xticks(range(len(per_day)), labels, rotation=90, fontsize=7)
    b.set_ylabel("fault samples per switch")
    b.set_title("Fault samples by polling day (2019)")
    return _save(fig, "eda_class_distribution.png")


def fig_missing(df: pd.DataFrame) -> str:
    cols = (
        data.ICMP_COLS
        + data.TRAFFIC_COLS
        + data.ERROR_COLS
        + data.STATUS_COLS
        + data.DEVICE_COLS
    )
    miss = df[cols].isna().mean().sort_values()
    miss = miss[miss > 0]
    fig, ax = plt.subplots(figsize=(7, 0.25 * len(miss) + 1))
    ax.barh(miss.index, 100 * miss.values, color=SERIES[0], height=0.65)
    ax.set_xlabel("% of samples missing (sentinel -1 / -2 / status 0 after cleaning)")
    ax.set_title("Missing values by column")
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", visible=False)
    return _save(fig, "eda_missing_values.png")


def fig_histograms(df: pd.DataFrame) -> str:
    feats = [
        ("total_traffic__log_ratio", "total traffic vs 30-min baseline (log ratio)"),
        ("fwd_ratio_ex_to_in", "forwarding balance EX→IN (log ratio)"),
        ("ICMP_response_time__ratio", "ICMP RTT / baseline RTT"),
        ("EX_Bits_received__log", "log(1 + EX bits received)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for ax, (col, title) in zip(axes.flat, feats):
        v = df[[col, "label"]].replace([np.inf, -np.inf], np.nan).dropna()
        if col == "ICMP_response_time__ratio":
            v = v[v[col] < 6]
        bins = np.histogram_bin_edges(v[col], bins=50)
        for lab in (0, 1):
            ax.hist(
                v.loc[v["label"] == lab, col],
                bins=bins,
                density=True,
                histtype="step",
                linewidth=2,
                color=CLASS_COLORS[lab],
                label=CLASS_NAMES[lab],
            )
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("density")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle(
        "Feature distributions by class (densities, so the 1.5% fault class is visible)",
        fontsize=11,
        color=TEXT,
    )
    fig.tight_layout()
    return _save(fig, "eda_histograms.png")


def fig_boxplots(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(10, 3.8))
    pos, ticks = [], []
    for i, col in enumerate(data.TRAFFIC_COLS):
        for lab in (0, 1):
            vals = np.log10(1 + df.loc[df["label"] == lab, col].dropna())
            p = i * 3 + lab
            bp = ax.boxplot(
                vals,
                positions=[p],
                widths=0.8,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": TEXT},
                whiskerprops={"color": MUTED},
                capprops={"color": MUTED},
            )
            bp["boxes"][0].set(
                facecolor=CLASS_COLORS[lab], edgecolor="white", linewidth=2
            )
        ticks.append(i * 3 + 0.5)
        pos.append(
            col.replace("_Bits_", " ").replace("received", "rx").replace("sent", "tx")
        )
    ax.set_xticks(ticks, pos)
    ax.set_ylabel("log10(1 + bits per poll)")
    ax.set_title("Traffic counters by interface and class (outliers hidden)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[k]) for k in (0, 1)]
    ax.legend(handles, [CLASS_NAMES[0], CLASS_NAMES[1]], loc="lower left")
    return _save(fig, "eda_boxplots.png")


def fig_correlation(df: pd.DataFrame) -> str:
    cols = (
        ["ICMP_response_time", "ICMP_loss"]
        + data.TRAFFIC_COLS
        + [
            "EX_Inbound_packets_with_errors",
            "IN_Inbound_packets_with_errors",
            "EX_Outbound_packets_discarded",
            "IN_Outbound_packets_discarded",
            "total_traffic__log_ratio",
            "fwd_ratio_ex_to_in",
            "fwd_ratio_in_to_ex",
            "label",
        ]
    )
    cols = [c for c in cols if df[c].nunique() > 1]
    corr = df[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=7)
    ax.set_yticks(range(len(cols)), cols, fontsize=7)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.iloc[i, j]
            if abs(v) >= 0.5 and i != j:
                ax.text(
                    j,
                    i,
                    f"{v:.1f}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white" if abs(v) > 0.75 else TEXT,
                )
    fig.colorbar(im, ax=ax, fraction=0.04, label="Spearman correlation")
    ax.set_title("Correlation of measurements, engineered features and the label")
    return _save(fig, "eda_correlation_heatmap.png")


def fig_scatter(df: pd.DataFrame) -> str:
    v = df[["total_traffic__log_ratio", "fwd_ratio_ex_to_in", "label"]].dropna()
    fig, ax = plt.subplots(figsize=(6.5, 5))
    normal = v[v["label"] == 0].sample(
        min(6000, (v["label"] == 0).sum()), random_state=config.RANDOM_SEED
    )
    ax.scatter(
        normal.iloc[:, 0],
        normal.iloc[:, 1],
        s=8,
        color=CLASS_COLORS[0],
        alpha=0.25,
        linewidths=0,
        label=f"{CLASS_NAMES[0]} (random 6,000)",
    )
    f = v[v["label"] == 1]
    ax.scatter(
        f.iloc[:, 0],
        f.iloc[:, 1],
        s=22,
        color=CLASS_COLORS[1],
        edgecolors="white",
        linewidths=0.8,
        label=f"{CLASS_NAMES[1]} (all {len(f)})",
    )
    ax.set_xlabel("total traffic vs 30-min baseline (log ratio)")
    ax.set_ylabel("forwarding balance EX→IN (log ratio)")
    ax.set_title("Faults: traffic collapse, often with forwarding imbalance")
    ax.legend(loc="upper left")
    return _save(fig, "eda_scatter_traffic_vs_forwarding.png")


# --------------------------------------------------------------------------- results


def fig_detector(results: dict) -> list[str]:
    out = []
    names = [n for n in MODEL_ORDER if n in results["cv"]]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(names))
    mean = [results["cv"][n]["pr_auc_mean"] for n in names]
    sd = [results["cv"][n]["pr_auc_std"] for n in names]
    test = [results["models"][n]["test"]["pr_auc"] for n in names]
    ax.barh(
        y - 0.19,
        mean,
        0.36,
        xerr=sd,
        color=SERIES[0],
        label="grouped 5-fold CV (mean ± sd)",
        error_kw={"ecolor": MUTED, "capsize": 3},
    )
    ax.barh(y + 0.19, test, 0.36, color=SERIES[1], label="held-out test split")
    ax.set_yticks(
        y,
        [DISPLAY[n] + (" ★" if n == results["selected_model"] else "") for n in names],
    )
    ax.invert_yaxis()
    ax.set_xlabel("PR-AUC (fault class)")
    ax.set_title("Fault detector comparison (★ = selected)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax.grid(axis="y", visible=False)
    out.append(_save(fig, "detector_pr_auc.png"))

    preds_path = config.REPORTS_DIR / "test_predictions.csv"
    if preds_path.exists():
        preds = pd.read_csv(preds_path)
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
        for i, n in enumerate(names):
            if n == "majority":
                continue
            p, r, _ = precision_recall_curve(preds["label"], preds[n])
            fpr, tpr, _ = roc_curve(preds["label"], preds[n])
            lw = 2.6 if n == results["selected_model"] else 1.6
            a.plot(r, p, color=SERIES[i], lw=lw, label=DISPLAY[n])
            b.plot(fpr, tpr, color=SERIES[i], lw=lw, label=DISPLAY[n])
        prev = preds["label"].mean()
        a.axhline(prev, color=MUTED, ls="--", lw=1)
        a.text(
            0.02,
            prev + 0.03,
            f"always-fault precision {prev:.3f}",
            ha="left",
            fontsize=7,
            color=MUTED,
        )
        b.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
        a.set(
            xlabel="recall",
            ylabel="precision",
            title="Precision–recall (test split)",
            ylim=(0, 1.02),
        )
        b.set(
            xlabel="false positive rate",
            ylabel="true positive rate",
            title="ROC (test split)",
        )
        b.legend(loc="lower right", fontsize=8)
        out.append(_save(fig, "detector_pr_roc_curves.png"))

    sel = results["selected_model"]
    cm = np.array(results["models"][sel]["test"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(np.log1p(cm), cmap="Blues")
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                fontsize=12,
                color="white"
                if np.log1p(cm[i, j]) > np.log1p(cm).max() * 0.6
                else TEXT,
            )
    ax.set_xticks([0, 1], ["pred NE", "pred F"])
    ax.set_yticks([0, 1], ["true NE", "true F"])
    ax.set_title(
        f"Confusion matrix: {DISPLAY[sel]}\n(test split, threshold {results['models'][sel]['test']['threshold']:.2f})"
    )
    out.append(_save(fig, "detector_confusion_matrix.png"))

    leak = results.get("leakage_comparison")
    if leak:
        cands = list(leak)
        fig, ax = plt.subplots(figsize=(7, 3.4))
        x = np.arange(len(cands))
        g = [results["cv"][n]["pr_auc_mean"] for n in cands]
        r = [leak[n]["cv_pr_auc_mean"] for n in cands]
        b1 = ax.bar(
            x - 0.2,
            g,
            0.38,
            color=SERIES[0],
            label="grouped by episode-aware day blocks",
        )
        b2 = ax.bar(x + 0.2, r, 0.38, color=SERIES[1], label="random rows (leaky)")
        ax.bar_label(b1, fmt="%.2f", fontsize=8, padding=2)
        ax.bar_label(b2, fmt="%.2f", fontsize=8, padding=2)
        ax.set_xticks(x, [DISPLAY[n] for n in cands])
        ax.set_ylabel("CV PR-AUC (mean)")
        ax.set_title("A random row split overstates detector quality")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
        ax.grid(axis="x", visible=False)
        out.append(_save(fig, "detector_split_leakage.png"))
    return out


def fig_retrieval(res: dict) -> str:
    summ = pd.DataFrame(res["summary"])
    sources = list(dict.fromkeys(summ["source"]))
    arms = list(dict.fromkeys(summ["arm"]))
    metrics = ["P@1", "P@5", "Hit@5", "MRR"]
    fig, axes = plt.subplots(
        1, len(sources), figsize=(5 * len(sources), 3.6), squeeze=False
    )
    for ax, src in zip(axes[0], sources):
        s = summ[summ["source"] == src].set_index("arm")
        x = np.arange(len(metrics))
        w = 0.8 / len(arms)
        for i, arm in enumerate(arms):
            xs = x + (i - (len(arms) - 1) / 2) * w
            vals = [s.loc[arm, m] for m in metrics]
            ax.bar(xs, vals, w * 0.92, color=SERIES[i], label=arm)
            for xi, v in zip(xs, vals):
                if v == 0:  # make empty results visible rather than missing
                    ax.text(
                        xi, 0.01, "0", ha="center", va="bottom", fontsize=8, color=TEXT
                    )
        ax.set_xticks(x, metrics)
        ax.set_ylim(0, 1.05)
        n = int(s["n"].iloc[0])
        ax.set_title(f"{src} queries (n = {n})")
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("score (keyword-proxy relevance)")
    axes[0][0].legend(
        loc="upper center",
        bbox_to_anchor=(1.0 if len(sources) > 1 else 0.5, -0.1),
        ncol=3,
    )
    fig.suptitle(
        "Retrieval ablation: raw text → structured query → + reformulation", fontsize=11
    )
    return _save(fig, "retrieval_ablation.png")


def fig_rag(res: dict) -> str:
    summ = pd.DataFrame(res["summary"])
    c = summ[summ["arm"].str.startswith("C")]
    if c.empty:
        return ""
    fig, ax = plt.subplots(figsize=(7, 0.7 * len(c) + 1.6))
    y = np.arange(len(c))
    left = np.zeros(len(c))
    parts = [
        ("passage_grounded", "passage-grounded", SERIES[0]),
        ("telemetry_grounded", "telemetry-grounded", SERIES[2]),
        ("ungrounded", "ungrounded", SERIES[7]),
    ]
    for col, label, color in parts:
        vals = c[col].astype(float).to_numpy()
        ax.barh(
            y,
            vals,
            0.55,
            left=left,
            color=color,
            label=label,
            edgecolor="white",
            linewidth=2,
        )
        for yi, (l, v) in enumerate(zip(left, vals)):
            if v >= 0.08:
                ax.text(
                    l + v / 2,
                    yi,
                    f"{v:.0%}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                )
        left += vals
    names = {
        "extractive": "Extractive (no LLM)",
        "transformers": "Qwen2.5-1.5B (transformers)",
        "ollama": "Mistral 7B (Ollama)",
    }
    ax.set_yticks(
        y,
        [names.get(a.replace("C detector+RAG ", "").strip("()"), a) for a in c["arm"]],
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of generated claims")
    ax.set_title("Groundedness of generated diagnoses")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3)
    ax.grid(axis="y", visible=False)
    return _save(fig, "rag_groundedness.png")


# --------------------------------------------------------------------------- architecture


def fig_architecture() -> str:
    fig, ax = plt.subplots(figsize=(11, 5.4))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    def box(x, y, w, h, title, sub, color):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                facecolor="white",
                edgecolor=color,
                linewidth=2,
            )
        )
        ax.text(
            x + w / 2,
            y + h - 0.22,
            title,
            ha="center",
            va="top",
            fontsize=9.5,
            weight="bold",
            color=TEXT,
        )
        ax.text(
            x + w / 2,
            y + h - 0.52,
            sub,
            ha="center",
            va="top",
            fontsize=7.5,
            color=MUTED,
            linespacing=1.3,
        )

    def arrow(x1, y1, x2, y2, label=""):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=12,
                color=MUTED,
                linewidth=1.4,
            )
        )
        if label:
            ax.text(
                (x1 + x2) / 2,
                (y1 + y2) / 2 + 0.1,
                label,
                ha="center",
                fontsize=7,
                color=MUTED,
            )

    s1, s2, kb = SERIES[0], SERIES[1], SERIES[2]
    ax.text(
        0.2, 5.15, "Stage 1 - fault detection", fontsize=10, weight="bold", color=s1
    )
    box(
        0.2,
        3.4,
        2.0,
        1.5,
        "SOFI telemetry",
        "2 core switches\nSNMP + ICMP, 180 s polls\n25,942 samples",
        s1,
    )
    box(
        2.6,
        3.4,
        2.1,
        1.5,
        "Clean + features",
        "sentinels → NaN + flags\ncausal 30-min baselines\nforwarding balance",
        s1,
    )
    box(
        5.1,
        3.4,
        2.2,
        1.5,
        "Fault detector",
        "RF (selected) vs GBDT vs MLP\n+ 3 baselines\nOOF-tuned threshold",
        s1,
    )
    box(
        7.7,
        3.4,
        3.1,
        1.5,
        "Symptom profiler",
        "rule-based category scores\n(7 fault types from the proposal)\n+ plain-language description",
        s1,
    )
    arrow(2.2, 4.15, 2.6, 4.15)
    arrow(4.7, 4.15, 5.1, 4.15)
    arrow(7.3, 4.15, 7.7, 4.15)
    ax.text(7.5, 3.15, "if fault", ha="center", fontsize=7, color=MUTED)

    ax.text(
        0.2,
        2.75,
        "Stage 2 - retrieval-augmented diagnosis",
        fontsize=10,
        weight="bold",
        color=s2,
    )
    box(
        0.2,
        0.3,
        2.4,
        2.2,
        "Knowledge base",
        "16 RFCs, 29 Wikipedia articles\nLinux + VyOS docs\n(+ data/kb/local vendor guides)\n≤254-token chunks",
        kb,
    )
    box(
        3.0,
        0.3,
        2.0,
        2.2,
        "Vector index",
        "MiniLM-L6-v2 embeddings\nChromaDB (cosine)",
        kb,
    )
    box(
        5.4,
        0.3,
        2.4,
        2.2,
        "Retriever (agentic)",
        "structured query → top-5\nbest cosine < 0.45 →\nreformulate + merge",
        s2,
    )
    box(
        8.2,
        0.3,
        2.6,
        2.2,
        "Generator",
        "local LLM (Ollama Mistral /\ntransformers) or extractive\n→ cited root cause +\nremediation report",
        s2,
    )
    arrow(2.6, 1.4, 3.0, 1.4)
    arrow(5.0, 1.4, 5.4, 1.4)
    arrow(7.8, 1.4, 8.2, 1.4, "passages")
    arrow(9.25, 3.4, 6.6, 2.5, "query")
    arrow(9.5, 3.4, 9.5, 2.5, "telemetry")
    ax.text(
        5.5,
        0.05,
        "Evaluation: detector (PR-AUC, F1, episode recall) · retrieval (P@k, Hit@k, MRR) · "
        "generation (groundedness, citation accuracy)",
        ha="center",
        fontsize=7.5,
        color=MUTED,
    )
    return _save(fig, "architecture.png")


def make_all() -> list[str]:
    df = data.load_dataset()
    paths = [
        fig_architecture(),
        fig_class_distribution(df),
        fig_missing(df),
        fig_histograms(df),
        fig_boxplots(df),
        fig_correlation(df),
        fig_scatter(df),
    ]
    if r := _report("classifier_metrics.json"):
        paths += fig_detector(r)
    if r := _report("retrieval_metrics.json"):
        paths.append(fig_retrieval(r))
    if r := _report("rag_comparison.json"):
        paths.append(fig_rag(r))
    return [p for p in paths if p]


__all__ = ["make_all"]
