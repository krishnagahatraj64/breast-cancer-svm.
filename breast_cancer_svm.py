"""Compare linear and RBF SVMs on the uploaded Wisconsin diagnostic CSV.
Run: python breast_cancer_svm.py --data /absolute/path/breast-cancer.csv
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    confusion_matrix, ConfusionMatrixDisplay, f1_score, precision_score,
    recall_score, roc_auc_score, RocCurveDisplay)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(
        "/mnt/data/assistant-7Gxiy6rzA7hErVR2bmsMfh-breast-cancer.csv"))
    parser.add_argument("--out", type=Path, default=Path("/mnt/data/svm_results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.data)
    empty = raw.columns[raw.isna().all()].tolist()
    data = raw.drop(columns=empty)
    X = data.drop(columns=["id", "diagnosis"])
    y = data["diagnosis"].map({"B": 0, "M": 1})
    train_idx, test_idx = train_test_split(
        np.arange(len(data)), test_size=0.2, stratify=y, random_state=42)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    c_values = [0.01, 0.1, 1, 10, 100]
    grids = {
        "Linear": {"svc__kernel": ["linear"], "svc__C": c_values},
        "RBF": {"svc__kernel": ["rbf"], "svc__C": c_values,
                "svc__gamma": [0.001, 0.01, 0.1, 1]},
    }
    predictions = pd.DataFrame({"row_index": test_idx,
        "id": data.iloc[test_idx]["id"].values, "malignant": y_test.values})
    rows, fitted = [], {}
    for name, grid in grids.items():
        pipe = Pipeline([("scale", StandardScaler()), ("svc", SVC())])
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv,
                              n_jobs=1, refit=True)
        search.fit(X_train, y_train)
        model = search.best_estimator_
        pred = model.predict(X_test)
        scores = model.decision_function(X_test)
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        rows.append({"model": name,
            "C": search.best_params_["svc__C"],
            "gamma": search.best_params_.get("svc__gamma", None),
            "cv_auc_mean": search.best_score_,
            "cv_auc_sd": search.cv_results_["std_test_score"][search.best_index_],
            "train_accuracy": accuracy_score(y_train, model.predict(X_train)),
            "test_accuracy": accuracy_score(y_test, pred),
            "balanced_accuracy": balanced_accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "sensitivity": recall_score(y_test, pred),
            "specificity": tn / (tn + fp), "f1": f1_score(y_test, pred),
            "test_auc": roc_auc_score(y_test, scores),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "support_vectors": int(model.named_steps["svc"].n_support_.sum())})
        pd.DataFrame(search.cv_results_).to_csv(
            args.out / f"{name.lower()}_cv.csv", index=False)
        predictions[f"{name.lower()}_prediction"] = pred
        predictions[f"{name.lower()}_score"] = scores
        fitted[name] = model
    results = pd.DataFrame(rows)
    results.to_csv(args.out / "metrics.csv", index=False)
    predictions.to_csv(args.out / "test_predictions.csv", index=False)
    metadata = {"rows": len(data), "features": X.shape[1],
        "class_counts": raw.diagnosis.value_counts().to_dict(),
        "dropped_empty_columns": empty,
        "missing_predictor_values": int(X.isna().sum().sum()),
        "duplicate_ids": int(data.id.duplicated().sum()),
        "duplicate_predictor_rows": int(X.duplicated().sum()),
        "train_n": len(train_idx), "test_n": len(test_idx),
        "train_malignant": int(y_train.sum()), "test_malignant": int(y_test.sum()),
        "train_indices": train_idx.tolist(), "test_indices": test_idx.tolist(),
        "split_seed": 42, "cv_seed": 42, "selection_metric": "roc_auc",
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "matplotlib": matplotlib.__version__}}
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, (name, model) in zip(axes, fitted.items()):
        ConfusionMatrixDisplay.from_predictions(y_test, model.predict(X_test),
            display_labels=["Benign", "Malignant"], colorbar=False,
            cmap="Blues", ax=ax)
        ax.set_title(name + " SVM")
    fig.tight_layout()
    fig.savefig(args.out / "confusion_matrices.pdf", bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for name, model in fitted.items():
        RocCurveDisplay.from_predictions(y_test, model.decision_function(X_test),
                                        name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_title("Held-out test ROC curves")
    fig.tight_layout()
    fig.savefig(args.out / "roc_curves.pdf", bbox_inches="tight")
    plt.close(fig)
    print(results.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
