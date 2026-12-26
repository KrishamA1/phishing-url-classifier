"""Train and evaluate the model, and write the report.

    python tools/download_dataset.py            (once, ~15 MB download)
    python -m urlguard.train --data data/PhiUSIIL_Phishing_URL_Dataset.csv

What it does:
  1. Shows the SHORTCUT PROBLEM: the same model trained on full URLs,
     hostnames and registrable domains, evaluated the same way.
  2. Trains the final model (registrable domain n-grams + numeric features).
  3. Evaluates it on domains it has NEVER seen (group split by domain).
  4. Exports the model to JSON and checks the pure-Python scorer gives the
     same answers as scikit-learn.
  5. Writes reports/metrics.json, reports/roc_curves.png, reports/confusion_matrix.png.
"""

import argparse
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from . import __version__
from .features import NUMERIC_FEATURES, domain_key, hostname, numeric
from .model import Model

ROOT = Path(__file__).resolve().parent.parent
NGRAMS = (2, 5)
MAX_FEATURES = 40000

# Real-world spot checks. The legitimate ones deliberately have paths and
# subdomains, which the shortcut models get wrong.
SPOT_CHECKS = [
    ("https://github.com/KrishamA1", "legitimate"),
    ("https://www.bbc.co.uk/news/technology", "legitimate"),
    ("https://login.microsoftonline.com/common/oauth2/authorize", "legitimate"),
    ("https://docs.python.org/3/library/urllib.parse.html", "legitimate"),
    ("https://www.cardiffmet.ac.uk/study/postgraduate", "legitimate"),
    ("https://www.gov.uk/check-state-pension", "legitimate"),
    ("http://paypal-secure-login.firebaseapp.com/verify", "phishing pattern"),
    ("https://metamask-wallet-restore.godaddysites.com", "phishing pattern"),
    ("https://hmrc-tax-refund-claim-online.com/login", "phishing pattern"),
    ("https://secure-account-verify-microsoft365.web.app", "phishing pattern"),
    ("http://198.51.100.23/office365/login.php", "phishing pattern"),
]


def strip_www(host):
    return host[4:] if host.startswith("www.") else host


def as_input(url, kind):
    """What each experiment's model sees: the full URL, the hostname, or the registrable domain."""
    if kind == "URL":
        return url
    if kind == "host":
        return strip_www(hostname(url))
    return domain_key(url)


def metrics(y, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(y, prob)
    return {"accuracy": round(accuracy_score(y, pred), 4), "precision": round(precision_score(y, pred), 4),
            "recall": round(recall_score(y, pred), 4), "f1": round(f1_score(y, pred), 4),
            "roc_auc": round(roc_auc_score(y, prob), 4), "false_positive_rate": round(fp / (fp + tn), 4),
            "recall_at_1pct_fpr": round(float(np.interp(0.01, fpr, tpr)), 4),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def ngram_model(train_text, y):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=NGRAMS, min_df=3, sublinear_tf=True,
                          max_features=MAX_FEATURES, dtype=np.float64)
    X = vec.fit_transform(train_text)
    return vec, LogisticRegression(max_iter=3000).fit(X, y)


def build_final(domains, y):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=NGRAMS, min_df=3, sublinear_tf=True,
                          max_features=MAX_FEATURES, dtype=np.float64)
    num = pd.DataFrame([numeric(d) for d in domains])[NUMERIC_FEATURES].astype(float)
    scaler = StandardScaler()
    X = hstack([vec.fit_transform(domains), csr_matrix(scaler.fit_transform(num))]).tocsr()
    clf = LogisticRegression(max_iter=3000).fit(X, y)
    return vec, scaler, clf


def final_predict(parts, domains):
    vec, scaler, clf = parts
    num = pd.DataFrame([numeric(d) for d in domains])[NUMERIC_FEATURES].astype(float)
    X = hstack([vec.transform(domains), csr_matrix(scaler.transform(num))]).tocsr()
    return clf.predict_proba(X)[:, 1]


def export(parts, path, meta):
    vec, scaler, clf = parts
    coef = clf.coef_[0]
    n_text = len(vec.vocabulary_)
    data = {
        "format": 1,
        "ngram_range": list(NGRAMS),
        "intercept": float(clf.intercept_[0]),
        "vocab": {g: [float(vec.idf_[i]), float(coef[i])] for g, i in sorted(vec.vocabulary_.items())},
        "numeric": {name: [float(scaler.mean_[j]), float(scaler.scale_[j]), float(coef[n_text + j])]
                    for j, name in enumerate(NUMERIC_FEATURES)},
        "meta": meta,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


def plot_roc(curves, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # validated categorical slots 1-4, in order
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=150)
    ax.plot([0, 1], [0, 1], linestyle=(0, (4, 4)), color="#9aa3ab", linewidth=1)
    for (name, (fpr, tpr, auc)), colour in zip(curves.items(), colours):
        ax.plot(fpr, tpr, color=colour, linewidth=2, label=f"{name} (AUC {auc:.3f})")
    ax.set_xlabel("False positive rate (safe sites wrongly flagged)", color="#444")
    ax.set_ylabel("True positive rate (phishing caught)", color="#444")
    ax.set_title("ROC curves on domains never seen in training", loc="left", fontsize=12, color="#191919")
    ax.grid(color="#e9edf0", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c5ccd3")
    ax.tick_params(colors="#555")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_confusion(c, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=150)
    ax.imshow(m / m.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    names = [["Correctly\nallowed", "Wrongly\nflagged"], ["Missed\nphishing", "Caught\nphishing"]]
    for i in range(2):
        for j in range(2):
            share = m[i, j] / m[i].sum()
            ax.text(j, i, f"{names[i][j]}\n{m[i, j]:,}\n({share:.1%})", ha="center", va="center", fontsize=9,
                    color="white" if share > 0.5 else "#191919")
    ax.set_xticks([0, 1], ["Predicted safe", "Predicted phishing"])
    ax.set_yticks([0, 1], ["Actually safe", "Actually phishing"])
    ax.set_title("Final model on unseen domains", loc="left", fontsize=12, color="#191919")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description="Train and evaluate URLGuard")
    p.add_argument("--data", default=str(ROOT / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"))
    p.add_argument("--model", default=str(ROOT / "models" / "urlguard.json"))
    p.add_argument("--reports", default=str(ROOT / "reports"))
    p.add_argument("--sample", type=int, help="use only N rows (quick experiments and tests)")
    args = p.parse_args(argv)
    t0 = time.time()
    reports = Path(args.reports)
    reports.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data, usecols=["URL", "label"]).drop_duplicates("URL")
    if args.sample:
        df = df.sample(min(args.sample, len(df)), random_state=0)
    df["y"] = (df["label"] == 0).astype(int)   # PhiUSIIL: 0 = phishing, 1 = legitimate
    df["host"] = df["URL"].map(lambda u: as_input(u, "host"))
    df["domain"] = df["URL"].map(domain_key)
    print(f"{len(df):,} unique URLs ({df.y.sum():,} phishing, {(1 - df.y).sum():,} legitimate), "
          f"{df.domain.nunique():,} domains")

    # Bias report: how different the two classes look in ways that are NOT about risk.
    bias = {
        "legit_https_www_share": round(float(df[df.y == 0].URL.str.startswith("https://www.").mean()), 4),
        "phish_https_www_share": round(float(df[df.y == 1].URL.str.startswith("https://www.").mean()), 4),
        "legit_with_path_share": round(float(df[df.y == 0].URL.str.replace(r"^https?://[^/]+/?$", "", regex=True)
                                             .ne("").mean()), 4),
        "phish_with_path_share": round(float(df[df.y == 1].URL.str.replace(r"^https?://[^/]+/?$", "", regex=True)
                                             .ne("").mean()), 4),
    }
    print("Bias check:", bias)

    # Split by domain: every domain is entirely in train OR test, never both.
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(df, df.y, df.domain))
    train, test = df.iloc[tr], df.iloc[te]

    experiments, curves = {}, {}
    for name, col in [("Full URL (shortcut)", "URL"), ("Hostname (shortcut)", "host"),
                      ("Registrable domain", "domain")]:
        vec, clf = ngram_model(train[col], train.y)
        prob = clf.predict_proba(vec.transform(test[col]))[:, 1]
        experiments[name] = metrics(test.y.values, prob)
        fpr, tpr, _ = roc_curve(test.y, prob)
        curves[name] = (fpr, tpr, experiments[name]["roc_auc"])
        experiments[name]["spot_checks"] = {
            u: round(float(clf.predict_proba(vec.transform([as_input(u, col)]))[0, 1]), 3) for u, _ in SPOT_CHECKS}
        print(f"  {name:<24} {experiments[name]['accuracy']:.4f} acc  {experiments[name]['roc_auc']:.4f} AUC")

    parts = build_final(list(train.domain), train.y)
    prob = final_predict(parts, list(test.domain))
    final = metrics(test.y.values, prob)
    fpr, tpr, _ = roc_curve(test.y, prob)
    curves["Final: domain + numeric features"] = (fpr, tpr, final["roc_auc"])
    print(f"  {'Final model':<24} {final['accuracy']:.4f} acc  {final['roc_auc']:.4f} AUC  "
          f"recall@1%FPR {final['recall_at_1pct_fpr']:.4f}")

    # Ship a model trained on ALL the data (the evaluation above used only 80%).
    parts_all = build_final(list(df.domain), df.y)
    meta = {"trained": date.today().isoformat(), "tool_version": __version__,
            "dataset": "PhiUSIIL Phishing URL Dataset (UCI #967, CC BY 4.0)",
            "rows": int(len(df)), "test_metrics": final}
    export(parts_all, Path(args.model), meta)

    # The pure-Python scorer must agree with scikit-learn.
    model = Model.load(args.model)
    check = list(test.domain.sample(min(2000, len(test)), random_state=1))
    sk = final_predict(parts_all, check)
    ours = np.array([model.score(d)["probability"] for d in check])
    max_diff = float(np.abs(sk - ours).max())
    print(f"Pure-Python scorer vs scikit-learn: max difference {max_diff:.2e}")
    assert max_diff < 1e-6, "exported model does not match scikit-learn"

    spot = [{"url": u, "expected": exp, **{k: v for k, v in model.score(u).items()
                                          if k in ("domain", "probability", "verdict")}} for u, exp in SPOT_CHECKS]
    report = {"bias": bias, "split": "GroupShuffleSplit by registrable domain, 80/20, seed 42",
              "test_size": int(len(test)), "experiments": experiments, "final": final,
              "spot_checks_final": spot, "export_max_difference": max_diff,
              "seconds": round(time.time() - t0, 1)}
    (reports / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_roc(curves, reports / "roc_curves.png")
    plot_confusion(final["confusion"], reports / "confusion_matrix.png")
    print(f"Model written to {args.model}; report in {reports} ({report['seconds']}s)")
    return report


if __name__ == "__main__":
    main()
