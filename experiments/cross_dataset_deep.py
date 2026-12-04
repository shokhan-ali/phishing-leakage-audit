"""
E6-E8: deep learning models and cross-dataset evaluation.

E6  In-domain: TF-IDF+LR, URLNet-style character CNN and a character Transformer, each on the
    raw URL and on the canonical host, trained on the seed-0 PhiUSIIL split (random and domain-grouped).
E7  Cross-dataset: models trained on PhiUSIIL are tested on the independent dataset of
    Aung & Yamana (WI-IAT 2021): balanced (10k/10k) and imbalanced (50k/5k) versions;
    and the reverse direction (train on Aung-Yamana balanced, test on the PhiUSIIL test split).
E8  Counterfactual probes for the deep models.

Run after data/download_data.py:  python experiments/cross_dataset_deep.py
"""
from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit, train_test_split

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))
from run_all import load, scores, text_model  # noqa: E402
from urltools import canonical_host, has_path, registered_domain  # noqa: E402

RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
tf.keras.utils.set_random_seed(0)
tf.config.threading.set_intra_op_parallelism_threads(2)
EPOCHS, BATCH = 3, 256
MAXLEN = {"url": 128, "host": 64}


# ---------------------------------------------------------------------------
# character encoding
# ---------------------------------------------------------------------------
def encode(strings, maxlen):
    out = np.zeros((len(strings), maxlen), dtype=np.int32)
    for i, s in enumerate(strings):
        b = [min(max(ord(c) - 30, 1), 97) for c in s[:maxlen]]   # printable ASCII -> 2..96, other -> 1/97
        out[i, :len(b)] = b
    return out


def char_cnn(maxlen):
    """Character branch of URLNet (Le et al., 2018): emb 32, filters 256 x widths 3-6, max-pool."""
    inp = tf.keras.Input((maxlen,), dtype="int32")
    x = tf.keras.layers.Embedding(98, 32, mask_zero=False)(inp)
    pools = []
    for k in (3, 4, 5, 6):
        c = tf.keras.layers.Conv1D(256, k, activation="relu")(x)
        pools.append(tf.keras.layers.GlobalMaxPooling1D()(c))
    h = tf.keras.layers.Concatenate()(pools)
    h = tf.keras.layers.Dropout(0.5)(h)
    h = tf.keras.layers.Dense(128, activation="relu")(h)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(h)
    m = tf.keras.Model(inp, out)
    m.compile(tf.keras.optimizers.Adam(1e-3), "binary_crossentropy")
    return m


class PosEmb(tf.keras.layers.Layer):
    def __init__(self, maxlen, d, **kw):
        super().__init__(**kw)
        self.tok = tf.keras.layers.Embedding(98, d)
        self.pos = tf.keras.layers.Embedding(maxlen, d)
        self.maxlen = maxlen

    def call(self, x):
        return self.tok(x) + self.pos(tf.range(self.maxlen))


def char_transformer(maxlen, d=64, heads=4, ff=128, layers=2):
    inp = tf.keras.Input((maxlen,), dtype="int32")
    x = PosEmb(maxlen, d)(inp)
    for _ in range(layers):
        a = tf.keras.layers.MultiHeadAttention(heads, d // heads, dropout=0.1)(x, x)
        x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(x + a)
        f = tf.keras.layers.Dense(ff, activation="gelu")(x)
        f = tf.keras.layers.Dense(d)(f)
        x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(x + tf.keras.layers.Dropout(0.1)(f))
    h = tf.keras.layers.GlobalAveragePooling1D()(x)
    h = tf.keras.layers.Dropout(0.2)(h)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(h)
    m = tf.keras.Model(inp, out)
    m.compile(tf.keras.optimizers.Adam(5e-4), "binary_crossentropy")
    return m


class Wrapped:
    """Common predict_proba interface for TF and sklearn models over strings."""
    def __init__(self, kind, field):
        self.kind, self.field = kind, field
        self.m = None

    def prep(self, urls):
        return [canonical_host(u) for u in urls] if self.field == "host" else [str(u) for u in urls]

    def fit(self, urls, y):
        x = self.prep(urls)
        t0 = time.perf_counter()
        if self.kind == "tfidf":
            self.m = text_model().fit(x, y)
        else:
            L = MAXLEN[self.field]
            self.m = char_cnn(L) if self.kind == "cnn" else char_transformer(L)
            self.m.fit(encode(x, L), np.asarray(y, dtype=np.float32), epochs=EPOCHS, batch_size=BATCH, verbose=2)
        self.fit_s = time.perf_counter() - t0
        return self

    def proba(self, urls):
        x = self.prep(urls)
        if self.kind == "tfidf":
            return self.m.predict_proba(x)[:, 1]
        return self.m.predict(encode(x, MAXLEN[self.field]), batch_size=2048, verbose=0).ravel()


NAMES = {"tfidf": "TF-IDF + LR", "cnn": "Char-CNN (URLNet-style)", "trf": "Char-Transformer"}


def ev(model, urls, y):
    t0 = time.perf_counter()
    s = model.proba(urls)
    ms = (time.perf_counter() - t0) / len(y) * 1e3
    r = scores(np.asarray(y), (s >= 0.5).astype(int), s)
    r["ms_per_url"] = ms
    return r


def load_ay(name):
    d = pd.read_excel(os.path.join(ROOT, "data", name))
    d = d.rename(columns={"URLs": "URL", "Labels": "y"})
    d["URL"] = d.URL.astype(str).str.strip()
    return d


def profile_ay(ay_bal, ay_imb, phi):
    rows = []
    for nm, d in (("Aung-Yamana balanced", ay_bal), ("Aung-Yamana imbalanced", ay_imb)):
        for lab, cls in ((0, "Legitimate"), (1, "Phishing")):
            s = d[d.y == lab].URL
            rows.append(dict(dataset=nm, cls=cls, n=len(s), pct_https_www=100 * s.str.startswith("https://www.").mean(),
                             pct_http=100 * s.str.startswith("http://").mean(),
                             pct_has_path_or_query=100 * s.map(has_path).mean(), mean_len=s.str.len().mean()))
    t = pd.DataFrame(rows)
    phi_rd = set(phi.regdom)
    ov = {nm: int(d.URL.map(registered_domain).isin(phi_rd).sum()) for nm, d in (("bal", ay_bal), ("imb", ay_imb))}
    t.to_csv(os.path.join(RES, "e7_aung_yamana_profile.csv"), index=False)
    return t, ov


def main():
    t_all = time.perf_counter()
    phi = load()
    ay_bal, ay_imb = load_ay("AungYamana_balanced_20000.xlsx"), load_ay("AungYamana_imbalanced_55000.xlsx")
    prof, overlap = profile_ay(ay_bal, ay_imb, phi)
    print(prof.round(2).to_string(), overlap)
    # overlap-free version of the balanced set (registered domains never seen in PhiUSIIL)
    phi_rd = set(phi.regdom)
    ay_bal_new = ay_bal[~ay_bal.URL.map(registered_domain).isin(phi_rd)]

    splits = {}
    tr, te = train_test_split(np.arange(len(phi)), test_size=0.2, random_state=0, stratify=phi.y)
    splits["random"] = (tr, te)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
    splits["domain-grouped"] = next(gss.split(phi, phi.y, groups=phi.regdom))

    recs = []
    probe_rows = []
    trained = {}
    for split, (tr, te) in splits.items():
        kinds = ("tfidf", "cnn", "trf") if split == "random" else ("tfidf",)   # deep models: random split only (CPU budget)
        for kind in kinds:
            for field in ("url", "host"):
                print(f"== {split} {kind} {field}", flush=True)
                m = Wrapped(kind, field).fit(phi.URL.values[tr], phi.y.values[tr])
                base = dict(model=NAMES[kind], input="raw URL" if field == "url" else "canonical host",
                            train="PhiUSIIL", split=split, fit_s=m.fit_s)
                recs.append(dict(**base, test="PhiUSIIL test", **ev(m, phi.URL.values[te], phi.y.values[te])))
                if split == "random":
                    recs.append(dict(**base, test="Aung-Yamana balanced", **ev(m, ay_bal.URL.values, ay_bal.y.values)))
                    recs.append(dict(**base, test="Aung-Yamana balanced, unseen domains", **ev(m, ay_bal_new.URL.values, ay_bal_new.y.values)))
                    recs.append(dict(**base, test="Aung-Yamana imbalanced", **ev(m, ay_imb.URL.values, ay_imb.y.values)))
                    trained[(kind, field)] = m
                pd.DataFrame(recs).to_csv(os.path.join(RES, "e6_e7_deep_cross_raw.csv"), index=False)

    # reverse direction: train on Aung-Yamana balanced, test on PhiUSIIL random test split
    tr, te = splits["random"]
    for kind in ("tfidf", "cnn", "trf"):
        for field in ("url", "host"):
            print(f"== reverse {kind} {field}", flush=True)
            m = Wrapped(kind, field).fit(ay_bal.URL.values, ay_bal.y.values)
            recs.append(dict(model=NAMES[kind], input="raw URL" if field == "url" else "canonical host",
                             train="Aung-Yamana balanced", split="-", fit_s=m.fit_s, test="PhiUSIIL test",
                             **ev(m, phi.URL.values[te], phi.y.values[te])))
    res = pd.DataFrame(recs)
    res.to_csv(os.path.join(RES, "e6_e7_deep_cross_raw.csv"), index=False)

    # E8 probes for the random-split models
    test = phi.iloc[splits["random"][1]]
    legit, phish = test[test.y == 0].URL, test[test.y == 1].URL
    variants = {
        "Legitimate, unchanged (false-alarm %)": (legit, True),
        "Legitimate + '/about-us' path (false-alarm %)": (legit.map(lambda u: u.rstrip("/") + "/about-us"), True),
        "Legitimate + '/login.php?id=1' (false-alarm %)": (legit.map(lambda u: u.rstrip("/") + "/login.php?id=1"), True),
        "Legitimate, 'https://www.' -> 'http://' (false-alarm %)": (legit.str.replace("https://www.", "http://", regex=False), True),
        "Phishing, unchanged (miss %)": (phish, False),
        "Phishing, rewritten as 'https://www.'+host (miss %)": (phish.map(lambda u: "https://www." + canonical_host(u)), False),
    }
    for (kind, field), m in trained.items():
        row = dict(model=NAMES[kind], input="raw URL" if field == "url" else "canonical host")
        for nm, (urls, pos) in variants.items():
            p = (m.proba(urls.values) >= 0.5).mean()
            row[nm] = 100 * (p if pos else 1 - p)
        probe_rows.append(row)
    pr = pd.DataFrame(probe_rows)
    pr.to_csv(os.path.join(RES, "e8_probes_all_models.csv"), index=False)

    pd.set_option("display.width", 250)
    cols = ["model", "input", "train", "split", "test", "Accuracy", "Precision", "Recall", "F1", "MCC", "AUC", "fit_s", "ms_per_url"]
    print(res[cols].round(4).to_string())
    print(pr.round(2).to_string())
    with open(os.path.join(RES, "e7_summary.json"), "w") as fh:
        json.dump(dict(overlap_regdom_with_phiusiil=overlap, ay_bal_unseen_n=int(len(ay_bal_new)),
                       ay_bal_unseen_pos=int(ay_bal_new.y.sum()), runtime_s=time.perf_counter() - t_all,
                       tensorflow=tf.__version__, epochs=EPOCHS, batch=BATCH, maxlen=MAXLEN), fh, indent=1)
    figure(res, pr)


def figure(res, pr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e5e5", "savefig.dpi": 300})
    C = ["#2a6fdb", "#e0782b", "#2a9d6f", "#8a5cd1"]
    r = res[(res.train == "PhiUSIIL") & (res.split == "random")]
    tests = ["PhiUSIIL test", "Aung-Yamana balanced", "Aung-Yamana imbalanced"]
    labels = [f"{m}\n({i})" for m, i in r[r.test == tests[0]][["model", "input"]].values]
    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    y = np.arange(len(labels))
    for j, (t, col) in enumerate(zip(tests, C)):
        v = r[r.test == t].MCC.values
        ax.barh(y + (j - 1) * 0.27, v, 0.25, color=col, label=t)
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_yticks(y, labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("MCC (trained on PhiUSIIL)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "figE_cross_dataset.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
