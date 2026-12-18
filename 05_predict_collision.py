"""Custom6Axis frozen RF inference bridge (Python / MATLAB).

Only load trusted local joblib artifacts. No training or threshold adjustment.
MATLAB: import module using importlib.import_module("05_predict_collision").
Pass an N x 18 numpy array to predict_for_matlab, or a JSON array to
predict_json. See get_model_info() for the exact input contract.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import threading
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier

BASE = Path(__file__).resolve().parent
FEATURES = tuple([f"q{i}" for i in range(1, 7)] +
                 [f"{part}_{axis}" for part in ("ee", "j2", "j3", "j4") for axis in "xyz"])
_LOCK = threading.RLock()
_CACHE = {}
_LOG_LOCK = threading.Lock()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _model_dir(model_dir):
    return (BASE / "models" / "collision" if model_dir is None
            else Path(str(model_dir))).resolve()


def _load(model_dir=None, allow_quick=False):
    """Cache one immutable model snapshot per resolved directory and mode."""
    directory = _model_dir(model_dir)
    key = (directory, bool(allow_quick))
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key], True
        started = time.perf_counter()
        path = directory / "RF.joblib"
        metadata_path = directory / "RF_metadata.json"
        meta = _json(metadata_path)
        _require(meta["model"] == "RF" and meta["target"] == "collision",
                 "Expected RF collision classifier metadata")
        _require(tuple(meta["features"]) == FEATURES, "Metadata feature order mismatch")
        _require(meta["positive_class"] == 1, "Positive class must be collision=1")
        _require(meta["decision_rule"] == "collision_probability >= threshold",
                 "Unexpected decision rule")
        _require(isinstance(meta["quick"], bool) and (allow_quick or not meta["quick"]),
                 "Quick-test models are forbidden in production mode")
        _require(meta["sklearn_version"] == sklearn.__version__,
                 f"scikit-learn version mismatch: trained={meta['sklearn_version']}, "
                 f"current={sklearn.__version__}. Use original training environment.")
        threshold = float(meta["threshold"])
        _require(math.isfinite(threshold) and 0 <= threshold <= 1, "Invalid threshold")
        params = meta["best_params"]
        _require(set(params) == {"class_weight", "max_depth", "max_features",
                                "min_samples_leaf", "n_estimators"}, "Unexpected RF parameter schema")
        tag = "_quick" if meta["quick"] else ""
        # Standard stage-03/04 directory layout. If manifests are present,
        # cross-check them; standalone deployments can use just two RF files.
        project = directory.parent.parent
        train_path = project / "results" / ("training" + tag) / "training_manifest.json"
        eval_path = project / "results" / ("evaluation" + tag) / "evaluation_manifest.json"
        model_hash = _sha(path)
        checks = ["RF metadata schema", "scikit-learn version"]
        if train_path.exists():
            train = _json(train_path)
            _require(tuple(train["features"]) == FEATURES and train["target"] == "collision"
                     and train["quick"] == meta["quick"] and train["seed"] == 42
                     and train["sklearn_version"] == sklearn.__version__
                     and train["models"]["RF"]["threshold"] == threshold
                     and train["models"]["RF"]["best_params"] == params,
                     "Stage-03 manifest mismatch")
            if not meta["quick"]:
                _require(train["selected_model"] == "RF", "RF is not the selected production model")
            checks.append("stage-03 manifest")
        if eval_path.exists():
            evaluation = _json(eval_path)
            _require(evaluation["status"] == "complete"
                     and evaluation["quick"] == meta["quick"]
                     and evaluation["thresholds"]["RF"] == threshold
                     and evaluation["model_sha256"]["RF"] == model_hash
                     and evaluation["sklearn_version"] == sklearn.__version__
                     and evaluation["retrained"] is False
                     and evaluation["test_used_for_selection"] is False,
                     "Stage-04 manifest or RF SHA-256 mismatch")
            if train_path.exists():
                _require(evaluation["training_manifest_sha256"] == _sha(train_path),
                         "Stage-04 training manifest hash mismatch")
            checks.append("stage-04 evaluated RF SHA-256")
        model = joblib.load(path)
        _require(isinstance(model, RandomForestClassifier), "Not a RandomForestClassifier")
        _require(model.n_features_in_ == len(FEATURES)
                 and tuple(model.feature_names_in_) == FEATURES, "Model feature schema mismatch")
        _require(set(model.classes_) == {0, 1}, "Unexpected classifier classes")
        _require(all(model.get_params()[k] == v for k, v in params.items())
                 and model.random_state == 42, "RF fitted parameter mismatch")
        checks.append("loaded RF schema and parameters")
        snapshot = dict(model=model, threshold=threshold, directory=str(directory),
                        metadata=meta, model_sha256=model_hash, checks=checks,
                        load_ms=(time.perf_counter()-started)*1000,
                        positive_index=list(model.classes_).index(1))
        _CACHE[key] = snapshot
        return snapshot, False


def clear_model_cache():
    """Explicitly discard cached models, e.g. after changing project files."""
    with _LOCK:
        _CACHE.clear()


def feature_names():
    return list(FEATURES)


def get_model_info(model_dir=None, allow_quick=False):
    snapshot, hit = _load(model_dir, allow_quick)
    return dict(model="RF", features=list(FEATURES), n_features=18,
                threshold=snapshot["threshold"], positive_class=1,
                decision_rule="score >= threshold",
                best_params=snapshot["metadata"]["best_params"],
                sklearn_version=sklearn.__version__, model_dir=snapshot["directory"],
                model_sha256=snapshot["model_sha256"], audit_checks=snapshot["checks"].copy(),
                cache_hit=hit, initial_load_ms=snapshot["load_ms"],
                quick=snapshot["metadata"]["quick"])


def _frame(values, feature_order=None):
    if feature_order is not None:
        _require(tuple(str(x) for x in feature_order) == FEATURES,
                 "Explicit input feature order mismatch")
    if isinstance(values, pd.DataFrame):
        _require(tuple(values.columns) == FEATURES,
                 "DataFrame columns must match all 18 features in exact order")
        raw = values.to_numpy()
    else:
        raw = np.asarray(values)
    _require(raw.dtype.kind in "iuf", "Input must contain real numeric values (no strings, bools or complex values)")
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    _require(raw.ndim == 2 and raw.shape[1] == 18 and raw.shape[0] > 0,
             f"Expected non-empty N x 18 feature matrix, got {raw.shape}")
    arr = np.asarray(raw, dtype=np.float64)
    _require(np.isfinite(arr).all(), "NaN or infinity in input features")
    _require(np.max(np.abs(arr)) <= np.finfo(np.float32).max,
             "Input exceeds RF numeric range")
    return pd.DataFrame(arr, columns=FEATURES)


def _log(path, row):
    """Optional per-call timing CSV; disabled by default to avoid planning I/O."""
    path = Path(str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOG_LOCK:
        empty = not path.exists() or path.stat().st_size == 0
        if not empty:
            with path.open("r", encoding="utf-8", newline="") as handle:
                _require(next(csv.reader(handle), []) == list(row), "Timing log schema mismatch")
        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if empty:
                writer.writeheader()
            writer.writerow(row)


def predict_batch(values, feature_order=None, model_dir=None, log_path=None,
                  allow_quick=False):
    """Return plain Python lists, full-precision threshold and timing.

    Positional arrays require the caller to honor FEATURES; feature_order
    can be supplied to explicitly verify column names. Never assumes a failed
    prediction means safe. Errors propagate to the caller.
    """
    start = time.perf_counter()
    X = _frame(values, feature_order)
    input_ms = (time.perf_counter()-start)*1000
    snapshot, hit = _load(model_dir, allow_quick)
    pred_start = time.perf_counter()
    scores = snapshot["model"].predict_proba(X)[:, snapshot["positive_index"]]
    _require(np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all(),
             "Invalid RF prediction scores")
    labels = (scores >= snapshot["threshold"]).astype(np.int64)
    inference_ms = (time.perf_counter()-pred_start)*1000
    total_ms = (time.perf_counter()-start)*1000
    timing = dict(n_samples=len(X), cache_hit=hit, input_validation_ms=input_ms,
                  model_load_ms=0.0 if hit else snapshot["load_ms"],
                  inference_ms=inference_ms, total_ms=total_ms,
                  inference_ms_per_sample=inference_ms/len(X))
    result = dict(scores=scores.tolist(), labels=labels.tolist(),
                  threshold=snapshot["threshold"], timing=timing)
    if log_path is not None:
        log_start = time.perf_counter()
        _log(log_path, dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
                            model_sha256=snapshot["model_sha256"],
                            threshold=snapshot["threshold"], **timing))
        timing["log_write_ms"] = (time.perf_counter()-log_start)*1000
    return result


def predict_one(values, feature_order=None, model_dir=None, log_path=None,
                allow_quick=False):
    X = _frame(values, feature_order)
    _require(len(X) == 1, "predict_one expects exactly one configuration")
    result = predict_batch(X, FEATURES, model_dir, log_path, allow_quick)
    return dict(score=result["scores"][0], label=result["labels"][0],
                threshold=result["threshold"], timing=result["timing"])


def predict_for_matlab(values, feature_order=None, model_dir=None, log_path=None):
    """MATLAB-friendly dictionary: scores, labels, threshold, timing."""
    return predict_batch(values, feature_order, model_dir, log_path)


def predict_json(payload, model_dir=None, log_path=None, allow_quick=False):
    """JSON bridge: accept N x 18 array or {features, values}; return JSON.
    On failure return ok=false, with no scores or labels. MATLAB must check ok.
    """
    try:
        data = json.loads(str(payload))
        if isinstance(data, dict):
            result = predict_batch(data["values"], data["features"], model_dir,
                                   log_path, allow_quick)
        else:
            result = predict_batch(data, None, model_dir, log_path, allow_quick)
        return json.dumps(dict(ok=True, **result), allow_nan=False)
    except Exception as exc:
        return json.dumps(dict(ok=False, error_type=type(exc).__name__,
                               error=str(exc)), allow_nan=False)


def model_info_json(model_dir=None, allow_quick=False):
    return json.dumps(get_model_info(model_dir, allow_quick), allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--quick", action="store_true", help="Explicitly permit smoke-test model")
    parser.add_argument("--info", action="store_true", help="Load and audit RF; print model metadata")
    parser.add_argument("--input", type=Path, help="CSV with exactly the 18 named feature columns")
    parser.add_argument("--output", type=Path, help="New prediction CSV (required with --input)")
    parser.add_argument("--log", type=Path, help="Optional append-only inference timing CSV")
    args = parser.parse_args()
    if args.quick and args.model_dir is None:
        args.model_dir = BASE / "models" / "collision_quick"
    if args.input is None:
        print(json.dumps(get_model_info(args.model_dir, args.quick), indent=2))
        print("RF inference interface initialized successfully.")
        return
    _require(args.output is not None, "--output is required with --input")
    # Never overwrite any existing file, including source data and models.
    _require(not args.output.exists(), "Output already exists; choose a new filename")
    _require(args.output.resolve() != args.input.resolve(), "Input and output must differ")
    if args.log is not None:
        _require(args.log.resolve() not in {args.input.resolve(), args.output.resolve()},
                 "Timing log must be separate from input and output")
    X = pd.read_csv(args.input, float_precision="round_trip")
    result = predict_batch(X, model_dir=args.model_dir, log_path=args.log,
                           allow_quick=args.quick)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(collision_score=result["scores"], collision_prediction=result["labels"],
                      threshold=result["threshold"])).to_csv(args.output, index=False, mode="x")
    print(json.dumps(dict(threshold=result["threshold"], timing=result["timing"]), indent=2))
    print("Prediction completed successfully:", args.output)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Prediction failed: {type(exc).__name__}: {exc}") from exc
