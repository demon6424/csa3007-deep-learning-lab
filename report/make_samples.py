"""Write the "Sample dataset" files used by build_report.py.

Each dataset is loaded the same way as in its notebook (data/ is the folder the notebooks
read as ../data). Output goes to report/samples/: one expN.json per experiment and, for
Exp 1, a PNG grid of MNIST digits. These files are committed so the report can be rebuilt
from a fresh clone without data/. No model is trained here. Usage:

    python report/make_samples.py [--root ROOT]
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def exp1(data_dir, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(data_dir / "mnist.npz") as d:
        x_train_full, y_train_full = d["x_train"], d["y_train"]
    idx = [int(np.flatnonzero(y_train_full == k)[0]) for k in range(10)]
    fig, axes = plt.subplots(2, 5, figsize=(7.5, 3.6))
    for ax, i in zip(axes.ravel(), idx):
        ax.imshow(x_train_full[i], cmap="gray_r", vmin=0, vmax=255)
        ax.set_title(f"Label: {int(y_train_full[i])}\nRow {i}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.6)
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(out_dir / "exp1_mnist_samples.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return {"image": "exp1_mnist_samples.png",
            "intro": "The first training image of each digit 0 to 9 from mnist.npz. Each "
                     "image is 28 x 28 grayscale pixels with values 0 to 255. The title "
                     "shows the label and the row number in the 60,000 image training set.",
            "caption": "Sample dataset: one 28 x 28 MNIST training image per digit, with "
                       "its label"}


def exp2(data_dir):
    df = pd.read_csv(data_dir / "sms_spam" / "SMSSpamCollection", sep="\t", header=None,
                     names=["label", "text"], quoting=csv.QUOTE_NONE, encoding="utf-8")
    df["y"] = (df["label"] == "spam").astype("int32")
    ok = ~df["text"].str.contains("&", regex=False)
    pick = sorted(list(df[ok & (df["label"] == "ham")].index[:3]) +
                  list(df[ok & (df["label"] == "spam")].index[:2]))
    rows = [[str(i), df.at[i, "text"], df.at[i, "label"], str(int(df.at[i, "y"]))]
            for i in pick]
    return {"intro": "Five messages from the SMSSpamCollection file: the first three ham "
                     "and the first two spam messages in file order. The model input is "
                     "the message text and the target y is 1 for spam and 0 for ham.",
            "columns": ["Row", "Message text", "Label", "y"],
            "fracs": [0.5, 7, 0.8, 0.4],
            "rows": rows}


def exp3(data_dir):
    from sklearn.datasets import fetch_california_housing
    housing = fetch_california_housing(data_home=data_dir, as_frame=True)
    X_df, y_ser = housing.data, housing.target
    cols = list(X_df.columns) + [y_ser.name]
    full = pd.concat([X_df, y_ser], axis=1).head(5)
    dec = {"Latitude": 2, "Longitude": 2, "Population": 0, "HouseAge": 0}
    rows = []
    for i, r in full.iterrows():
        cells = [str(i)]
        for c in cols:
            d = dec.get(c, 3)
            cells.append(f"{r[c]:.{d}f}")
        rows.append(cells)
    return {"intro": "The first five rows of the California Housing data (8 input features "
                     "and the target), before the train, validation and test split and "
                     "before scaling. The target MedHouseVal is the median house value in "
                     "units of $100,000.",
            "columns": ["Row"] + cols,
            "fracs": [0.5] + [1] * (len(cols) - 1) + [1.35],
            "rows": rows}


def exp4():
    from sklearn.datasets import load_iris
    iris = load_iris()
    X, y = iris.data.astype("float32"), iris.target
    class_names = [str(c) for c in iris.target_names]
    pick = [0, 1, 50, 51, 100, 101]
    rows = [[str(i)] + [f"{v:.1f}" for v in X[i]] + [class_names[y[i]], str(int(y[i]))]
            for i in pick]
    return {"intro": "Six rows of the Iris data, two for each species (rows 0 and 1, 50 and "
                     "51, 100 and 101). The four measurements are in centimetres. The "
                     "target is the species, coded 0, 1 and 2.",
            "columns": ["Row", "Sepal length", "Sepal width", "Petal length",
                        "Petal width", "Species", "Label"],
            "fracs": [0.5, 1, 1, 1, 1, 1.2, 0.6],
            "rows": rows}


def exp5():
    from sklearn.datasets import load_breast_cancer
    data = load_breast_cancer()
    X, y = data.data.astype("float32"), data.target.astype("float32")
    class_names = [str(c) for c in data.target_names]
    names = list(data.feature_names)
    keep = ["mean radius", "mean texture", "mean perimeter", "mean area",
            "mean smoothness", "mean concave points"]
    dec = {"mean radius": 2, "mean texture": 2, "mean perimeter": 2, "mean area": 1,
           "mean smoothness": 4, "mean concave points": 4}
    rows = []
    for i in range(5):
        cells = [str(i)] + [f"{X[i, names.index(k)]:.{dec[k]}f}" for k in keep]
        cells += [str(int(y[i])), class_names[int(y[i])]]
        rows.append(cells)
    labels = sorted(set(r[-1] for r in rows))
    note = (f"All five of these rows are {labels[0]} cases." if len(labels) == 1 else "")
    return {"intro": "The first five rows of the Wisconsin Breast Cancer data. The table "
                     "shows 6 of the 30 input features. The label is 0 for malignant and "
                     "1 for benign. " + note,
            "columns": ["Row"] + [k.capitalize() for k in keep] + ["Label", "Class"],
            "fracs": [0.5, 1, 1, 1.1, 0.9, 1.2, 1.2, 0.6, 1],
            "rows": rows}


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=os.environ.get("LAB_ROOT", str(here.parent)))
    a = ap.parse_args()
    root = Path(a.root).resolve()
    data_dir = root / "data"
    out_dir = root / "report" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = {1: exp1(data_dir, out_dir), 2: exp2(data_dir), 3: exp3(data_dir),
               4: exp4(), 5: exp5()}
    for n, s in samples.items():
        with open(out_dir / f"exp{n}.json", "w") as f:
            json.dump(s, f, indent=1, ensure_ascii=False)
        print(f"Wrote {out_dir / f'exp{n}.json'}")


if __name__ == "__main__":
    main()
