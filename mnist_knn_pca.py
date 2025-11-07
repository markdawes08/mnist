#!/usr/bin/env python3
"""
MNIST KNN (simple & elegant): PCA + KNN
- Loads MNIST CSVs where column 'labels' is the target, and '0'..'783' are pixels.
- Drops any 'index'/'Unnamed: 0' columns if present.
- Binarizes not needed; we normalize to [0,1], reduce with PCA, then KNN.
- Defaults are picked to exceed 87% quickly even on a modest CPU.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import json

def load_csv(path: Path):
    df = pd.read_csv(path)
    # Infer columns
    if "labels" not in df.columns:
        raise ValueError("Expected a 'labels' column in the CSV.")
    # pixel columns are named as digits "0".."783"
    pixel_cols = [c for c in df.columns if str(c).isdigit()]
    pixel_cols = sorted(pixel_cols, key=lambda x: int(x))
    X = df[pixel_cols].astype(np.float32).values / 255.0
    y = df["labels"].astype(np.int64).values
    return X, y

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", type=Path, required=True)
    ap.add_argument("--test_csv", type=Path, required=True)
    ap.add_argument("--subset", type=int, default=3000,
                    help="Number of training examples to use (random subset). 3000 is fast and strong.")
    ap.add_argument("--pca_components", type=int, default=40,
                    help="Number of PCA components. 40 is a good speed/accuracy tradeoff.")
    ap.add_argument("--k", type=int, default=3, help="K in KNN.")
    ap.add_argument("--weights", choices=["uniform", "distance"], default="distance",
                    help="KNN weighting scheme.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", type=Path, default=Path("mnist_knn_outputs"))
    args = ap.parse_args()

    X_train, y_train = load_csv(args.train_csv)
    X_test, y_test = load_csv(args.test_csv)

    # Subsample
    rng = np.random.default_rng(args.seed)
    if args.subset is not None and args.subset < len(X_train):
        idx = rng.choice(len(X_train), size=args.subset, replace=False)
        Xtr = X_train[idx]
        ytr = y_train[idx]
    else:
        Xtr, ytr = X_train, y_train

    # PCA
    pca = PCA(n_components=args.pca_components, random_state=args.seed)
    Xtr_pca = pca.fit_transform(Xtr)
    Xte_pca = pca.transform(X_test)

    # KNN
    knn = KNeighborsClassifier(n_neighbors=args.k, weights=args.weights, n_jobs=-1)
    knn.fit(Xtr_pca, ytr)
    y_pred = knn.predict(Xte_pca)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    # Output
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "metrics.json", "w") as f:
        json.dump({"accuracy": acc, "k": args.k, "subset": args.subset,
                   "pca_components": args.pca_components, "weights": args.weights}, f, indent=2)
    pd.DataFrame(report).to_csv(args.out_dir / "classification_report.csv")
    pd.DataFrame(cm).to_csv(args.out_dir / "confusion_matrix.csv", header=False, index=False)
    np.save(args.out_dir / "y_pred.npy", y_pred)

    print(f"Accuracy: {acc:.4f}")
    print(f"Saved metrics to: {args.out_dir.resolve()}")
    print(" - classification_report.csv")
    print(" - confusion_matrix.csv")
    print(" - y_pred.npy")

if __name__ == "__main__":
    main()
