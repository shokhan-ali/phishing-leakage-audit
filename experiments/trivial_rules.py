"""One-line rules that need no machine learning, used as sanity baselines in the paper."""
import json, os, sys
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from urltools import has_path  # noqa: E402

d = pd.read_csv(os.path.join(ROOT, "data", "PhiUSIIL_Phishing_URL_Dataset.csv"), encoding="utf-8-sig")
y = 1 - d.label
rules = {
    "R1: phishing if URL does not start with 'https://www.'": (~d.URL.str.startswith("https://www.")).astype(int),
    "R2: phishing if URL has a path or query": d.URL.map(has_path).astype(int),
    "R3: phishing if URLSimilarityIndex < 100": (d.URLSimilarityIndex < 100).astype(int),
    "R4: R1 OR R2": ((~d.URL.str.startswith("https://www.")) | d.URL.map(has_path)).astype(int),
}
out = {k: dict(Accuracy=accuracy_score(y, p), F1=f1_score(y, p), MCC=matthews_corrcoef(y, p)) for k, p in rules.items()}
pd.DataFrame(out).T.to_csv(os.path.join(ROOT, "results", "e0_trivial_rules.csv"))
print(json.dumps(out, indent=1))
