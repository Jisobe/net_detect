"""Stage 1: supervised fault detector trained on SOFI symptom features.

Compares a gradient-boosted decision tree, a random forest and a neural network
(MLP) against three baselines (always "no fault", a traffic-drop heuristic and a
logistic regression).

Evaluation protocol (leakage-safe):

* Train/test splits are drawn over episode-aware one-day blocks shared by both
  switches, stratified by whether a block contains faults (``data.assign_splits``).
  Validation is grouped 5-fold cross-validation inside the training partition; the
  test split is scored once, for the report.
* Faults are ~1.5 % of samples, so every learned model uses balanced class weights.
  Each model's decision threshold maximises fault-class F1 on its pooled
  *out-of-fold* CV predictions (a few hundred faults) rather than on the small
  validation split alone.
* The detector chosen by mean grouped-CV PR-AUC is fitted on all training data; that same
  fitted model is the one scored on test and the one deployed.
* A random-row split is run with the identical protocol to show how much a leaky
  evaluation would overstate performance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from . import config, data

LABELS = ["NE (no error)", "F (fault)"]
CANDIDATES = ("gbdt", "random_forest", "mlp")  # models eligible for deployment
BASELINES = ("majority", "traffic_drop_heuristic", "logistic_regression")
DISPLAY = {
    "majority": 'Always "no fault"',
    "traffic_drop_heuristic": "Traffic-drop heuristic",
    "logistic_regression": "Logistic regression",
    "gbdt": "GBDT (HistGradientBoosting)",
    "random_forest": "Random forest",
    "mlp": "MLP",
}


class TrafficDropHeuristic:
    """Rule baseline: the larger the drop in total traffic vs. its 30-min baseline, the
    more likely a fault. Only the decision threshold is tuned; nothing is learned."""

    feature = "total_traffic__log_ratio"

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        drop = X[self.feature].fillna(0.0).to_numpy()
        p = 1.0 / (1.0 + np.exp(np.clip(drop, -50, 50)))  # monotone in -drop
        return np.column_stack([1 - p, p])


def build_models(seed: int = config.RANDOM_SEED) -> dict:
    return {
        "majority": DummyClassifier(strategy="prior"),
        "traffic_drop_heuristic": TrafficDropHeuristic(),
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000),
        ),
        "gbdt": HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=400,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            class_weight="balanced",
            early_stopping=True,
            validation_fraction=0.15,
            random_state=seed,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
        "mlp": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(128, 64),
                alpha=1e-3,
                max_iter=300,
                early_stopping=True,
                random_state=seed,
            ),
        ),
    }


def _fit(name: str, model, X: pd.DataFrame, y: np.ndarray):
    if name == "mlp":
        model.fit(
            X, y, mlpclassifier__sample_weight=compute_sample_weight("balanced", y)
        )
    else:
        model.fit(X, y)  # class weighting is configured on the estimator
    return model


def best_f1_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    report = classification_report(
        y_true,
        pred,
        labels=[0, 1],
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "per_class": {k: report[k] for k in LABELS},
        "macro_f1": report["macro avg"]["f1-score"],
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }


def episode_recall(df: pd.DataFrame, pred: np.ndarray) -> tuple[float, int, int]:
    """Share of device-level fault episodes with at least one flagged sample (+ counts)."""
    ep = data.fault_episodes(df)
    hit = pd.Series(pred, index=df.index)[ep >= 0].groupby(ep[ep >= 0]).max()
    if not len(hit):
        return float("nan"), 0, 0
    return float(hit.mean()), int(hit.sum()), len(hit)


def bootstrap_ci(
    df: pd.DataFrame,
    proba: np.ndarray,
    threshold: float,
    n_boot: int = 1000,
    seed: int = config.RANDOM_SEED,
) -> dict:
    """95 % CIs for test fault-F1 and PR-AUC, resampling whole episode-aware day groups."""
    rng = np.random.default_rng(seed)
    groups = data.split_groups(df)
    uniq = np.unique(groups)
    idx_by_group = {g: np.flatnonzero(groups == g) for g in uniq}
    y = df["label"].to_numpy()
    f1s, prs = [], []
    for _ in range(n_boot):
        idx = np.concatenate([idx_by_group[g] for g in rng.choice(uniq, len(uniq))])
        if y[idx].sum() == 0:
            continue
        f1s.append(f1_score(y[idx], proba[idx] >= threshold, zero_division=0))
        prs.append(average_precision_score(y[idx], proba[idx]))
    pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"fault_f1_95ci": pct(f1s), "pr_auc_95ci": pct(prs), "n_boot": len(f1s)}


@dataclass
class FaultDetector:
    """A fitted model plus the feature list and decision threshold it was tuned with."""

    name: str
    model: object
    features: list[str]
    threshold: float
    metrics: dict = field(default_factory=dict)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(df[self.features])[:, 1]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df) >= self.threshold).astype(int)

    def save(self, path=config.MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path=config.MODEL_PATH) -> FaultDetector:
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - run `netdiag train` first")
        return joblib.load(path)


def cross_validate(
    df: pd.DataFrame,
    features: list[str],
    names=None,
    n_splits: int = 5,
    grouped: bool = True,
    verbose: bool = True,
) -> dict:
    """K-fold CV on ``df`` (the training split). Returns per-model fold metrics, pooled OOF
    predictions and the OOF-tuned decision threshold.

    ``grouped=True`` uses stratified folds over episode-aware day blocks (leakage-safe);
    ``grouped=False`` uses plain stratified row folds (the leaky comparison).
    """
    y = df["label"].to_numpy()
    if grouped:
        cv = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=config.RANDOM_SEED
        )
        folds = list(cv.split(np.zeros(len(df)), y, data.split_groups(df)))
    else:
        cv = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=config.RANDOM_SEED
        )
        folds = list(cv.split(np.zeros(len(df)), y))
    out = {}
    for name in names or build_models():
        oof = np.zeros(len(df))
        pr, roc = [], []
        for tr, te in folds:
            model = _fit(name, build_models()[name], df.iloc[tr][features], y[tr])
            oof[te] = model.predict_proba(df.iloc[te][features])[:, 1]
            pr.append(average_precision_score(y[te], oof[te]))
            roc.append(roc_auc_score(y[te], oof[te]))
        # "Always no fault" never fires; every other model gets an OOF-tuned threshold.
        thr = 1.0 if name == "majority" else best_f1_threshold(y, oof)
        pooled = evaluate(y, oof, thr)
        out[name] = {
            "pr_auc_mean": float(np.mean(pr)),
            "pr_auc_std": float(np.std(pr)),
            "roc_auc_mean": float(np.mean(roc)),
            "roc_auc_std": float(np.std(roc)),
            "oof_threshold": float(thr),
            "pooled_oof_fault_f1": pooled["per_class"][LABELS[1]]["f1-score"],
            "pooled_oof_accuracy": pooled["accuracy"],
        }
        if verbose:
            print(
                f"  CV {name}: PR-AUC {np.mean(pr):.3f} ± {np.std(pr):.3f}, "
                f"ROC-AUC {np.mean(roc):.3f} ± {np.std(roc):.3f}, OOF threshold {thr:.3f}"
            )
    return out


def _fit_and_test(
    names,
    train_df: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    cv: dict,
    ci: bool = True,
) -> tuple[dict, dict]:
    results, fitted = {}, {}
    for name in names:
        model = _fit(
            name, build_models()[name], train_df[features], train_df["label"].to_numpy()
        )
        thr = cv[name]["oof_threshold"]
        proba = model.predict_proba(test[features])[:, 1]
        pred = (proba >= thr).astype(int)
        er, hit, n_ep = episode_recall(test, pred)
        m = evaluate(test["label"].to_numpy(), proba, thr) | {
            "episode_recall": er,
            "episodes_flagged": hit,
            "episodes_total": n_ep,
        }
        if ci:
            m |= bootstrap_ci(test, proba, thr)
        results[name] = {"test": m}
        fitted[name] = (model, proba)
    return results, fitted


def train_and_compare(
    df: pd.DataFrame | None = None, verbose: bool = True, leakage_check: bool = True
) -> tuple[FaultDetector, dict]:
    """Cross-validate, fit and test every model, select and return the deployed detector."""
    df = data.load_dataset() if df is None else df
    df = df.assign(split=data.assign_splits(df))
    features = data.feature_columns(df)
    train_df = df[df["split"] == "train"]
    test = df[df["split"] == "test"]

    results: dict = {
        "protocol": "episode-aware day-block train/test split; grouped 5-fold CV on train; "
        "thresholds from pooled out-of-fold predictions; models fitted on all of train",
        "split_sizes": {
            s: {
                "rows": int((df["split"] == s).sum()),
                "faults": int(df.loc[df["split"] == s, "label"].sum()),
            }
            for s in ("train", "test")
        },
    }
    if verbose:
        print("Grouped 5-fold CV on the training split ...")
    results["cv"] = cross_validate(train_df, features, verbose=verbose)
    if verbose:
        print("Fitting on the training split and scoring the test split ...")
    results["models"], fitted = _fit_and_test(
        build_models(), train_df, test, features, results["cv"]
    )
    for name, m in results["models"].items():
        m["cv"] = results["cv"][name]
        if verbose:
            t = m["test"]
            print(
                f"  {name}: test acc={t['accuracy']:.4f} fault-F1={t['per_class'][LABELS[1]]['f1-score']:.3f} "
                f"PR-AUC={t['pr_auc']:.3f} episodes {t['episodes_flagged']}/{t['episodes_total']}"
            )

    best = max(CANDIDATES, key=lambda n: results["cv"][n]["pr_auc_mean"])
    results["selection_criterion"] = (
        "mean grouped-CV PR-AUC among GBDT / random forest / MLP"
    )
    results["selected_model"] = best
    results["test_majority_accuracy"] = float(1 - test["label"].mean())
    results["full_majority_accuracy"] = float(1 - df["label"].mean())

    if leakage_check:
        if verbose:
            print("Leakage comparison: random row split with the same protocol ...")
        results["leakage_comparison"] = leakage_comparison(
            df, features, verbose=verbose
        )

    # Per-sample test predictions, for figures and error analysis.
    preds = test[["device", "timestamp", "label"]].copy()
    for name, (_, proba) in fitted.items():
        preds[name] = proba
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    preds.to_csv(config.REPORTS_DIR / "test_predictions.csv", index=False)

    model, _ = fitted[best]
    detector = FaultDetector(
        best,
        model,
        features,
        results["cv"][best]["oof_threshold"],
        results["models"][best],
    )
    return detector, results


def leakage_comparison(
    df: pd.DataFrame, features: list[str], verbose: bool = True
) -> dict:
    """Same protocol on a random row split vs. the grouped split, for the three candidates."""
    rand = df.assign(split=data.random_row_splits(df))
    train_df, test = rand[rand["split"] == "train"], rand[rand["split"] == "test"]
    cv = cross_validate(
        train_df, features, names=CANDIDATES, grouped=False, verbose=verbose
    )
    res, _ = _fit_and_test(CANDIDATES, train_df, test, features, cv, ci=False)
    return {
        name: {
            "cv_pr_auc_mean": cv[name]["pr_auc_mean"],
            "cv_pr_auc_std": cv[name]["pr_auc_std"],
            "test_pr_auc": r["test"]["pr_auc"],
            "test_fault_f1": r["test"]["per_class"][LABELS[1]]["f1-score"],
            "test_episode_recall": r["test"]["episode_recall"],
        }
        for name, r in res.items()
    }


def write_report(results: dict, path=None) -> None:
    path = path or config.REPORTS_DIR / "classifier_metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, default=float))

    sel = results["selected_model"]
    lines = [
        "# Fault detector comparison",
        "",
        f"Protocol: {results['protocol']}.",
        "",
        f"Selected: **{sel}** (by {results['selection_criterion']}).",
        "",
        (
            f'Always-"no fault" accuracy: {results["full_majority_accuracy"]:.4f} on the full dataset, '
        ),
        f"{results['test_majority_accuracy']:.4f} on the test split.",
        "",
        "## Test split",
        "",
        (
            "| model | accuracy | balanced acc | fault precision | fault recall | fault F1 (95% CI) | "
            "PR-AUC (95% CI) | ROC-AUC | episodes flagged | threshold |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in results["models"].items():
        t = m["test"]
        f = t["per_class"][LABELS[1]]
        tp = t["confusion_matrix"][1][1]
        fp = t["confusion_matrix"][0][1]
        prec = f"{f['precision']:.3f}" if tp + fp else "n/a"
        f1ci, prci = t["fault_f1_95ci"], t["pr_auc_95ci"]
        label = DISPLAY[name] + (" (**selected**)" if name == sel else "")
        lines.append(
            f"| {label} | {t['accuracy']:.4f} | {t['balanced_accuracy']:.3f} | {prec} | "
            f"{f['recall']:.3f} | {f['f1-score']:.3f} ({f1ci[0]:.2f}–{f1ci[1]:.2f}) | "
            f"{t['pr_auc']:.3f} ({prci[0]:.2f}–{prci[1]:.2f}) | {t['roc_auc']:.3f} | "
            f"{t['episodes_flagged']}/{t['episodes_total']} ({t['episode_recall']:.0%}) | "
            f"{t['threshold']:.3f} |"
        )
    lines += [
        "",
        "## Grouped 5-fold cross-validation (training split, episode-aware day blocks)",
        "",
        "| model | PR-AUC (mean ± sd) | ROC-AUC (mean ± sd) | OOF threshold | pooled OOF fault F1 |",
        "|---|---|---|---|---|",
    ]
    for name, c in results["cv"].items():
        lines.append(
            f"| {DISPLAY[name]} | {c['pr_auc_mean']:.3f} ± {c['pr_auc_std']:.3f} | "
            f"{c['roc_auc_mean']:.3f} ± {c['roc_auc_std']:.3f} | {c['oof_threshold']:.3f} | "
            f"{c['pooled_oof_fault_f1']:.3f} |"
        )
    if "leakage_comparison" in results:
        lines += [
            "",
            "## Split-leakage comparison (same protocol, random row split)",
            "",
            (
                "| model | CV PR-AUC grouped → random | test PR-AUC grouped → random | "
                "test fault F1 grouped → random | episode recall grouped → random |"
            ),
            "|---|---|---|---|---|",
        ]
        for name, r in results["leakage_comparison"].items():
            g, c = results["models"][name]["test"], results["cv"][name]
            lines.append(
                f"| {DISPLAY[name]} | {c['pr_auc_mean']:.3f} → {r['cv_pr_auc_mean']:.3f} | "
                f"{g['pr_auc']:.3f} → {r['test_pr_auc']:.3f} | "
                f"{g['per_class'][LABELS[1]]['f1-score']:.3f} → {r['test_fault_f1']:.3f} | "
                f"{g['episode_recall']:.0%} → {r['test_episode_recall']:.0%} |"
            )
    lines += [
        "",
        "Split sizes: "
        + ", ".join(
            f"{s}={v['rows']} rows / {v['faults']} faults"
            for s, v in results["split_sizes"].items()
        ),
    ]
    (path.parent / "classifier_metrics.md").write_text("\n".join(lines) + "\n")
