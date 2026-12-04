"""
Pipeline for the article
"Beyond 99.9 % Accuracy: A Leakage-Aware and Explainable Machine Learning Audit of
 Phishing URL Detection on the PhiUSIIL Benchmark".

Run:  python data/download_data.py && python experiments/run_all.py
All numbers in the paper come from results/ produced by this script (seed-controlled).
Convention: phishing = positive class (1). The raw file uses label 1 = legitimate.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from urltools import canonical_host, has_path, registered_domain  # noqa: E402

RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
SUMMARY: dict = {}
SEEDS = (0, 1, 2)

URL_FEATS = ["URLLength", "DomainLength", "IsDomainIP", "CharContinuationRate", "TLDLegitimateProb",
             "URLCharProb", "TLDLength", "NoOfSubDomain", "HasObfuscation", "NoOfObfuscatedChar",
             "ObfuscationRatio", "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL", "DegitRatioInURL",
             "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL", "NoOfOtherSpecialCharsInURL",
             "SpacialCharRatioInURL", "IsHTTPS"]


def load():
    d = pd.read_csv(os.path.join(ROOT, "data", "PhiUSIIL_Phishing_URL_Dataset.csv"), encoding="utf-8-sig")
    d["y"] = 1 - d["label"]                       # phishing = 1
    d["host"] = d.URL.map(canonical_host)
    d["regdom"] = d.URL.map(registered_domain)
    d["has_path"] = d.URL.map(has_path)
    return d


def scores(y, p, s):
    return dict(Accuracy=accuracy_score(y, p), Precision=precision_score(y, p), Recall=recall_score(y, p),
                F1=f1_score(y, p), MCC=matthews_corrcoef(y, p), AUC=roc_auc_score(y, s))


# ---------------------------------------------------------------------------
# E1 profiling / artefact table
# ---------------------------------------------------------------------------
def profile(d):
    rows = []
    for name, mask in (("Legitimate", d.y == 0), ("Phishing", d.y == 1)):
        s = d[mask]
        rows.append(dict(cls=name, n=len(s),
                         pct_has_path_or_query=100 * s.has_path.mean(),
                         pct_trailing_slash=100 * s.URL.str.endswith("/").mean(),
                         pct_https_www=100 * s.URL.str.startswith("https://www.").mean(),
                         pct_http=100 * s.URL.str.startswith("http://").mean(),
                         mean_url_len=s.URL.str.len().mean(),
                         unique_regdom=s.regdom.nunique()))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(RES, "e1_profile.csv"), index=False)
    SUMMARY["profile"] = t.to_dict("records")
    SUMMARY["duplicate_urls"] = int(d.URL.duplicated().sum())
    SUMMARY["regdom_in_both_classes"] = int(len(set(d[d.y == 0].regdom) & set(d[d.y == 1].regdom)))
    return t


# ---------------------------------------------------------------------------
# E2 single-feature separability (leakage screen)
# ---------------------------------------------------------------------------
def single_feature(d, num_cols):
    Xtr, Xte, ytr, yte = train_test_split(d[num_cols], d.y, test_size=0.2, random_state=0, stratify=d.y)
    rows = []
    for c in num_cols:
        auc = roc_auc_score(d.y, d[c])
        stump = DecisionTreeClassifier(max_depth=1, random_state=0).fit(Xtr[[c]], ytr)
        rows.append(dict(feature=c, AUC=max(auc, 1 - auc),
                         stump_accuracy=accuracy_score(yte, stump.predict(Xte[[c]])),
                         stump_threshold=float(stump.tree_.threshold[0])))
    t = pd.DataFrame(rows).sort_values("AUC", ascending=False)
    t.to_csv(os.path.join(RES, "e2_single_feature.csv"), index=False)
    return t


# ---------------------------------------------------------------------------
# Model zoo
# ---------------------------------------------------------------------------
def tab_models():
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
        "Gradient boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0),
    }


def text_model(analyzer="char_wb", ngram=(2, 5)):
    return make_pipeline(TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, min_df=3, max_features=300_000,
                                         sublinear_tf=True, lowercase=True, dtype=np.float32),
                         LogisticRegression(max_iter=2000, C=4.0, solver="liblinear"))


def fit_eval(model, Xtr, ytr, Xte, yte):
    t0 = time.perf_counter()
    model.fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    s = model.predict_proba(Xte)[:, 1]
    ms = (time.perf_counter() - t0) / len(yte) * 1e3
    r = scores(yte, (s >= 0.5).astype(int), s)
    r.update(fit_s=fit_s, ms_per_url=ms)
    return r, model


# ---------------------------------------------------------------------------
# E3 feature-set ladder under random and domain-grouped splits
# ---------------------------------------------------------------------------
def ladder(d, num_cols, content_cols):
    sets = {
        "F1 All 50 provided features": ("tab", num_cols),
        "F2 All minus URLSimilarityIndex": ("tab", [c for c in num_cols if c != "URLSimilarityIndex"]),
        "F3 Page-content features only": ("tab", content_cols),
        "F4 Provided URL-string features": ("tab", URL_FEATS),
        "F5 Char n-grams of raw URL": ("text", "URL"),
        "F6 Char n-grams of canonical host (debiased)": ("text", "host"),
    }
    recs = []
    for split in ("random", "domain-grouped"):
        for seed in SEEDS:
            if split == "random":
                tr, te = train_test_split(np.arange(len(d)), test_size=0.2, random_state=seed, stratify=d.y)
            else:
                gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                tr, te = next(gss.split(d, d.y, groups=d.regdom))
            ytr, yte = d.y.values[tr], d.y.values[te]
            for sname, (kind, cols) in sets.items():
                if kind == "tab":
                    Xtr, Xte = d.iloc[tr][cols], d.iloc[te][cols]
                    for mname, m in tab_models().items():
                        r, _ = fit_eval(m, Xtr, ytr, Xte, yte)
                        recs.append(dict(split=split, seed=seed, features=sname, model=mname, **r))
                else:
                    r, _ = fit_eval(text_model(), d.iloc[tr][cols].values, ytr, d.iloc[te][cols].values, yte)
                    recs.append(dict(split=split, seed=seed, features=sname, model="TF-IDF + logistic regression", **r))
            print(f"  ladder {split} seed {seed}", flush=True)
    raw = pd.DataFrame(recs)
    raw.to_csv(os.path.join(RES, "e3_ladder_raw.csv"), index=False)
    agg = raw.groupby(["split", "features", "model"]).agg(
        Accuracy=("Accuracy", "mean"), Acc_sd=("Accuracy", "std"), F1=("F1", "mean"), F1_sd=("F1", "std"),
        Recall=("Recall", "mean"), Precision=("Precision", "mean"), MCC=("MCC", "mean"), AUC=("AUC", "mean"),
        fit_s=("fit_s", "mean"), ms_per_url=("ms_per_url", "mean")).reset_index()
    agg.to_csv(os.path.join(RES, "e3_ladder_summary.csv"), index=False)
    return agg


# ---------------------------------------------------------------------------
# E4 counterfactual probes on the string models
# ---------------------------------------------------------------------------
def probes(d):
    tr, te = train_test_split(np.arange(len(d)), test_size=0.2, random_state=0, stratify=d.y)
    m_raw = text_model().fit(d.URL.values[tr], d.y.values[tr])
    m_host = text_model().fit(d.host.values[tr], d.y.values[tr])
    test = d.iloc[te]
    legit = test[test.y == 0].URL
    phish = test[(test.y == 1)].URL

    def rate(model, urls, field, positive=True):
        x = urls.map(canonical_host).values if field == "host" else urls.values
        p = model.predict(x)
        return 100 * (p.mean() if positive else 1 - p.mean())

    variants = {
        "Legitimate, unchanged (false-alarm %)": (legit, True),
        "Legitimate + '/about-us' path (false-alarm %)": (legit.map(lambda u: u.rstrip("/") + "/about-us"), True),
        "Legitimate + '/login.php?id=1' (false-alarm %)": (legit.map(lambda u: u.rstrip("/") + "/login.php?id=1"), True),
        "Legitimate, 'https://www.' -> 'http://' (false-alarm %)": (legit.str.replace("https://www.", "http://", regex=False), True),
        "Phishing, unchanged (miss %)": (phish, False),
        "Phishing, rewritten as 'https://www.'+host (miss %)": (phish.map(lambda u: "https://www." + canonical_host(u)), False),
    }
    rows = []
    for name, (urls, pos) in variants.items():
        rows.append(dict(probe=name, raw_URL_model=rate(m_raw, urls, "url", pos),
                         canonical_host_model=rate(m_host, urls, "host", pos)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(RES, "e4_counterfactual_probes.csv"), index=False)

    # top n-grams of each string model
    out = {}
    for nm, m in (("raw_URL", m_raw), ("canonical_host", m_host)):
        vec, lr = m.steps[0][1], m.steps[1][1]
        names = np.array(vec.get_feature_names_out())
        co = lr.coef_[0]
        idx = np.argsort(co)
        out[nm] = dict(phishing=[(names[i], float(co[i])) for i in idx[::-1][:15]],
                       legitimate=[(names[i], float(co[i])) for i in idx[:15]])
    with open(os.path.join(RES, "e4_top_ngrams.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return t, out


# ---------------------------------------------------------------------------
# E5 permutation importance for the F2 gradient-boosting model
# ---------------------------------------------------------------------------
def importance(d, cols):
    tr, te = train_test_split(np.arange(len(d)), test_size=0.2, random_state=0, stratify=d.y)
    m = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(d.iloc[tr][cols], d.y.values[tr])
    sub = te[:20000]
    r = permutation_importance(m, d.iloc[sub][cols], d.y.values[sub], n_repeats=5, random_state=0,
                               scoring="roc_auc", n_jobs=1)
    t = pd.DataFrame(dict(feature=cols, mean=r.importances_mean, std=r.importances_std)).sort_values("mean", ascending=False)
    t.to_csv(os.path.join(RES, "e5_permutation_importance_F2.csv"), index=False)
    return t


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def figures(sf, agg, probe_t, imp, prof):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e5e5",
                         "grid.linewidth": 0.6, "savefig.dpi": 300})
    C = ["#2a6fdb", "#e0782b", "#2a9d6f", "#8a5cd1"]

    # Fig A: single-feature AUC top 15
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    s = sf.head(15).iloc[::-1]
    ax.barh(s.feature, s.AUC, color=[C[1] if a >= 0.95 else C[0] for a in s.AUC])
    ax.axvline(0.95, color="#555", lw=0.8, ls="--")
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("ROC-AUC of the feature used alone")
    ax.text(0.952, -0.9, "0.95", fontsize=8, color="#555")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "figA_single_feature_auc.png"))
    plt.close(fig)

    # Fig B: ladder F1 random vs grouped (best model per feature set)
    best = agg.sort_values("F1", ascending=False).groupby(["split", "features"]).head(1)
    order = sorted(best.features.unique())
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    y = np.arange(len(order))
    for j, (sp, col) in enumerate((("random", C[0]), ("domain-grouped", C[1]))):
        b = best[best.split == sp].set_index("features").loc[order]
        ax.barh(y + (j - 0.5) * 0.38, 100 * b.MCC, 0.36, color=col, label=f"{sp} split")
    ax.set_yticks(y, [o.split(" ", 1)[1] for o in order], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("MCC x 100 (best model per feature set)")
    ax.set_xlim(60, 101)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "figB_feature_ladder.png"))
    plt.close(fig)

    # Fig C: probes
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    p = probe_t.iloc[::-1]
    yy = np.arange(len(p))
    ax.barh(yy + 0.19, p.raw_URL_model, 0.36, color=C[1], label="raw URL (F5)")
    ax.barh(yy - 0.19, p.canonical_host_model, 0.36, color=C[0], label="canonical host (F6)")
    ax.set_yticks(yy, p.probe, fontsize=8)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Error rate on the probe (%)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "figC_counterfactual_probes.png"))
    plt.close(fig)

    # Fig D: permutation importance F2
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    s = imp.head(12).iloc[::-1]
    ax.barh(s.feature, s["mean"], xerr=s["std"], color=C[0])
    ax.set_xlabel("Permutation importance (drop in ROC-AUC)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "figD_importance_F2.png"))
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    d = load()
    num_cols = [c for c in d.select_dtypes("number").columns if c not in ("label", "y")]
    content_cols = [c for c in num_cols if c not in URL_FEATS + ["URLSimilarityIndex"]]
    SUMMARY["n_numeric_features"] = len(num_cols)
    SUMMARY["n_content_features"] = len(content_cols)
    print("E1"); prof = profile(d); print(prof.round(2).to_string())
    print("E2"); sf = single_feature(d, num_cols); print(sf.head(12).round(4).to_string())
    print("E3"); agg = ladder(d, num_cols, content_cols)
    print("E4"); probe_t, ngr = probes(d); print(probe_t.round(2).to_string())
    print("E5"); imp = importance(d, [c for c in num_cols if c != "URLSimilarityIndex"])
    figures(sf, agg, probe_t, imp, prof)
    SUMMARY["runtime_s"] = time.perf_counter() - t0
    with open(os.path.join(RES, "summary.json"), "w") as fh:
        json.dump(SUMMARY, fh, indent=1, default=float)
    pd.set_option("display.width", 250)
    print(agg.round(4).to_string())
    print(imp.head(12).round(4).to_string())
    print(json.dumps(ngr, indent=0)[:3000])


if __name__ == "__main__":
    main()
