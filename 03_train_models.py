"""Custom6Axis collision classification: training and validation only.

Run from PyCharm or: python 03_train_models.py
Optional smoke test: python 03_train_models.py --quick
The test partition is exported, never scored or used for model selection here.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
import pandas as pd
import sklearn
import joblib
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, fbeta_score, roc_auc_score, average_precision_score,
    confusion_matrix, make_scorer)

BASE = Path(__file__).resolve().parent
FEATURES = [f"q{i}" for i in range(1, 7)] + [
    f"{part}_{axis}" for part in ("ee", "j2", "j3", "j4") for axis in "xyz"]
TARGET = "collision"
SEED = 42

def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=lambda x: x.item()
        if isinstance(x, np.generic) else str(x)), encoding="utf-8")

def metrics(y, prob, threshold):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(threshold=float(threshold), accuracy=accuracy_score(y, pred),
        precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred, zero_division=0),
        f1=f1_score(y, pred, zero_division=0),
        f2=fbeta_score(y, pred, beta=2, zero_division=0),
        roc_auc=roc_auc_score(y, prob),
        average_precision=average_precision_score(y, prob),
        specificity=tn/(tn+fp), false_negative_rate=fn/(fn+tp),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

def choose_threshold(y, prob):
    # All distinct probability breakpoints, plus standard threshold.
    # F2 prioritizes collision recall; ties favor recall, then precision.
    # Efficient cumulative counts, including tied probabilities.
    y = np.asarray(y, dtype=int)
    prob = np.asarray(prob)
    order = np.argsort(-prob, kind="stable")
    s, labels = prob[order], y[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s)-1]
    tp = np.cumsum(labels)[ends]
    fp = ends + 1 - tp
    fn = y.sum() - tp
    f2 = 5*tp/(5*tp+4*fn+fp)
    recall = tp/y.sum()
    precision = tp/(tp+fp)
    thresholds = s[ends]
    best = np.lexsort((thresholds, precision, recall, f2))[-1]
    return float(thresholds[best])

def specifications(quick):
    configs = {
        "LR": (Pipeline([("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, random_state=SEED))]),
            {"model__C": [0.01, 0.1, 1, 10],
             "model__class_weight": [None, "balanced"]}),
        "DT": (DecisionTreeClassifier(random_state=SEED),
            {"max_depth": [5, 10, 20, None], "min_samples_leaf": [1, 5, 15],
             "class_weight": [None, "balanced"]}),
        "RF": (RandomForestClassifier(random_state=SEED, n_jobs=1),
            {"n_estimators": [100, 200], "max_depth": [12, None],
             "min_samples_leaf": [1, 4], "max_features": ["sqrt", 0.7],
             "class_weight": [None, "balanced"]})
    }
    if quick:
        configs = {k: (m, {a: [b[0]] for a,b in g.items()})
                   for k,(m,g) in configs.items()}
        configs["RF"][1]["n_estimators"] = [10]
    return configs

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE/"robot_collision_15000.csv")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--quick", action="store_true", help="Smoke test only")
    args = parser.parse_args()
    tag = "_quick" if args.quick else ""
    results = BASE/"results"/("training"+tag)
    models = BASE/"models"/("collision"+tag)
    results.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.data)
    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if not args.quick and len(df) != 15000:
        raise ValueError(f"Expected 15000 rows, got {len(df)}")
    X = df[FEATURES].apply(pd.to_numeric, errors="raise")
    y = pd.to_numeric(df[TARGET], errors="raise")
    if not np.isfinite(X.to_numpy()).all() or set(y.unique()) != {0,1}:
        raise ValueError("Invalid features or binary labels")
    y = y.astype(int)
    # Duplicate configurations can leak across partitions. Stop rather than
    # silently dropping rows or changing the planned sample counts.
    if X.duplicated().any() or X[FEATURES[:6]].duplicated().any():
        raise ValueError("Duplicate feature vectors or joint configurations; audit/group before splitting")
    idx = np.arange(len(df))
    train, rest = train_test_split(idx, test_size=0.30, random_state=SEED,
                                   stratify=y)
    val, test = train_test_split(rest, test_size=0.50, random_state=SEED,
                                 stratify=y.iloc[rest])
    assert len(set(train) | set(val) | set(test)) == len(df)
    split = pd.DataFrame({"row_id": idx, "split": ""})
    for name, ids in [("train", train), ("validation", val), ("test", test)]:
        split.loc[ids, "split"] = name
        part = df.iloc[ids][required].copy()
        part.insert(0, "row_id", ids)
        part.to_csv(results/f"{name}.csv", index=False)
    split.to_csv(results/"split_indices.csv", index=False)
    print("Dataset:", X.shape, flush=True)
    print(f"Train: {len(train)} | Validation: {len(val)} | Test: {len(test)}", flush=True)
    print("Test set reserved for 04_model_evaluation.py", flush=True)
    Xtr, ytr = X.iloc[train], y.iloc[train]
    Xv, yv = X.iloc[val], y.iloc[val]
    cv = StratifiedKFold(n_splits=3 if args.quick else 5, shuffle=True, random_state=SEED)
    scoring = {"f2": make_scorer(fbeta_score, beta=2, zero_division=0),
               "roc_auc": "roc_auc", "average_precision": "average_precision"}
    rows, threshold_rows = [], []
    val_predictions = pd.DataFrame({"row_id": val, TARGET: yv.to_numpy()})
    details = {}
    for name, (estimator, grid) in specifications(args.quick).items():
        print(f"Training {name} ...", flush=True)
        start = time.perf_counter()
        search = GridSearchCV(estimator, grid, scoring=scoring, refit="f2",
            cv=cv, n_jobs=args.jobs, error_score="raise", verbose=1,
            return_train_score=False)
        search.fit(Xtr, ytr)
        elapsed = time.perf_counter()-start
        model = search.best_estimator_
        prob = model.predict_proba(Xv)[:, list(model.classes_).index(1)]
        threshold = choose_threshold(yv, prob)
        tuned = metrics(yv, prob, threshold)
        default = metrics(yv, prob, 0.5)
        rows.append({"model": name, "cv_f2": search.best_score_,
                     "training_seconds": elapsed, **tuned})
        for mode, record in [("default", default), ("tuned", tuned)]:
            threshold_rows.append({"model": name, "mode": mode, **record})
        pd.DataFrame(search.cv_results_).to_csv(results/f"{name}_cv_results.csv", index=False)
        joblib.dump(model, models/f"{name}.joblib")
        save_json(models/f"{name}_metadata.json", {
            "model": name, "features": FEATURES, "target": TARGET,
            "positive_class": 1, "threshold": threshold,
            "decision_rule": "collision_probability >= threshold",
            "best_params": search.best_params_, "sklearn_version": sklearn.__version__,
            "quick": args.quick})
        val_predictions[f"{name}_probability"] = prob
        val_predictions[f"{name}_prediction"] = (prob >= threshold).astype(int)
        details[name] = {"best_params": search.best_params_, "threshold": threshold,
                         "cv_f2": search.best_score_}
        print(f"{name}: CV F2={search.best_score_:.4f}, validation F2={tuned['f2']:.4f}, "
              f"recall={tuned['recall']:.4f}, threshold={threshold:.6f}", flush=True)
    summary = pd.DataFrame(rows).sort_values(
        ["f2", "recall", "precision"], ascending=False, kind="stable")
    summary.to_csv(results/"validation_metrics.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(results/"threshold_comparison.csv", index=False)
    val_predictions.to_csv(results/"validation_predictions.csv", index=False)
    best = str(summary.iloc[0]["model"])
    save_json(results/"training_manifest.json", {
        "source": str(args.data.resolve()), "sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "features": FEATURES, "target": TARGET, "seed": SEED,
        "split_sizes": {"train": len(train), "validation": len(val), "test": len(test)},
        "selected_model": best, "selection_rule": "validation F2, recall, precision",
        "threshold_rule": "maximize validation F2; tie: recall, precision, threshold",
        "test_evaluated": False, "quick": args.quick, "sklearn_version": sklearn.__version__,
        "model_directory": str(models), "models": details})
    print("\\nValidation results (not test results):".replace("\\n","\n"))
    print(summary[["model","accuracy","precision","recall","f1","f2","roc_auc","average_precision","threshold"]].to_string(index=False))
    print("Selected model:", best)
    print("Training completed successfully.")
    print("Results:", results)
    print("Models:", models)

if __name__ == "__main__":
    main()
