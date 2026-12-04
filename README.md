# Leakage-Aware ML Audit of Phishing URL Detection (PhiUSIIL)

Code for the article

> S. A. Omer, "Beyond 99.9 % Accuracy: Shortcut Learning in Phishing URL Detection. A Leakage-Aware, Cross-Dataset and Deep Learning Audit of the PhiUSIIL Benchmark," manuscript, 2026.

## Key findings (reproduced by this code)

| Finding | Number |
|---|---|
| Legitimate URLs starting with `https://www.` | 100.00 % (phishing: 2.43 %) |
| One-line rule "not `https://www.` ⇒ phishing" | 98.96 % accuracy, no learning |
| Gradient boosting, all 50 features | 100.00 % accuracy |
| Raw-URL model, legit URL with `http://` instead of `https://www.` | 100 % false alarms |
| Raw-URL model, phishing rewritten as `https://www.`+host | 81.7 % missed |
| Debiased canonical-host model (random / unseen domains) | 88.76 % / 86.36 % accuracy |
| Char-CNN (URLNet-style) / Char-Transformer on raw URL, PhiUSIIL test | 99.80 % / 99.76 % accuracy |
| Same models on the independent Aung-Yamana dataset | 50.03 % / 49.99 % accuracy (MCC 0.01 / -0.01) |
| Canonical-host models on Aung-Yamana (balanced) | MCC 0.58-0.61 |
| Raw-URL Transformer trained on Aung-Yamana, tested on PhiUSIIL | 93.55 % accuracy |

## Data

PhiUSIIL Phishing URL Dataset, Prasad & Chandra (2024), CC BY 4.0 —
UCI ML Repository #967 (https://archive.ics.uci.edu/dataset/967), Mendeley doi:10.17632/shwpxscxy2.2.
The CSV (54 MB) is not stored in this repository; `data/download_data.py` downloads it and checks its SHA-256.

Independent cross-dataset test set: Aung & Yamana (WI-IAT 2021), https://github.com/ESDAUNG/PhishDataset
(downloaded and checksum-verified by `data/download_data.py`).

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python data/download_data.py
python tests/test_urltools.py
python experiments/trivial_rules.py
python experiments/run_all.py              # ~9 minutes on a 2-core laptop
python experiments/cross_dataset_deep.py   # ~47 minutes on CPU (char-CNN, Transformer, cross-dataset)
```

| Path | Content |
|---|---|
| `src/urltools.py` | URL canonicalisation, registered-domain grouping, path detection |
| `experiments/trivial_rules.py` | E0: no-learning baselines |
| `experiments/run_all.py` | E1 profiling, E2 single-feature leakage screen, E3 feature ladder (random & domain-grouped splits), E4 counterfactual probes + top n-grams, E5 permutation importance, figures |
| `experiments/cross_dataset_deep.py` | E6 deep models, E7 cross-dataset (both directions), E8 probes for all models |
| `results/` | All CSV/JSON results and the run log |
| `figures/` | 300-dpi figures |

## Upload to GitHub

```bash
git init && git add . && git commit -m "Phishing leakage audit: code and results"
git branch -M main
git remote add origin https://github.com/shokhan-ali/phishing-leakage-audit.git
git push -u origin main
```

## License

MIT (code). Dataset: CC BY 4.0, cite Prasad & Chandra (2024).
