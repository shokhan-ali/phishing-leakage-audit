"""Download the PhiUSIIL Phishing URL Dataset (Prasad & Chandra, 2024; CC BY 4.0).

Primary source : UCI ML Repository #967  https://archive.ics.uci.edu/dataset/967
                 Mendeley Data            https://doi.org/10.17632/shwpxscxy2.2
The script tries the UCI zip first, then a public GitHub mirror, and checks the SHA-256
of the CSV used in the paper.
"""
import hashlib, io, os, sys, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "PhiUSIIL_Phishing_URL_Dataset.csv")
SHA256 = "8e7e0331987e0f4dee0ca29df3b04e1913c19f2d60802c9a929c3e02aed2ff9a"
SOURCES = [
    ("zip", "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"),
    ("csv", "https://raw.githubusercontent.com/elaaatif/DATA-MINING-PhiUSIIL-Phishing-URL/main/PhiUSIIL_Phishing_URL_Dataset.csv"),
]

def main():
    if os.path.exists(OUT):
        print("already present:", OUT)
    else:
        for kind, url in SOURCES:
            try:
                print("downloading", url)
                raw = urllib.request.urlopen(url, timeout=120).read()
                if kind == "zip":
                    with zipfile.ZipFile(io.BytesIO(raw)) as z:
                        name = [n for n in z.namelist() if n.endswith(".csv")][0]
                        raw = z.read(name)
                open(OUT, "wb").write(raw)
                break
            except Exception as e:  # noqa: BLE001
                print("  failed:", e)
        else:
            sys.exit("could not download the dataset; fetch it manually from UCI #967")
    h = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
    print("sha256", h, "(matches paper)" if h == SHA256 else "(DIFFERENT from the file used in the paper)")

AY = {
    "AungYamana_balanced_20000.xlsx": ("https://raw.githubusercontent.com/ESDAUNG/PhishDataset/main/data_bal%20-%2020000.xlsx",
                                       "58e4654e5e10587f297a258d7b7374b609752fabe90668917f511223e8655603"),
    "AungYamana_imbalanced_55000.xlsx": ("https://raw.githubusercontent.com/ESDAUNG/PhishDataset/main/data_imbal%20-%2055000.xlsx",
                                         "5373af0d644bcb39b1850c2a3e90e28824f1c704c0492df3df95fc8b65ad1c92"),
}


def cross_dataset():
    """Independent dataset of Aung & Yamana (WI-IAT 2021), used for cross-dataset tests."""
    for name, (url, sha) in AY.items():
        out = os.path.join(HERE, name)
        if not os.path.exists(out):
            print("downloading", url)
            open(out, "wb").write(urllib.request.urlopen(url, timeout=120).read())
        h = hashlib.sha256(open(out, "rb").read()).hexdigest()
        print(name, "sha256 ok" if h == sha else "sha256 DIFFERENT")


if __name__ == "__main__":
    main()
    cross_dataset()
