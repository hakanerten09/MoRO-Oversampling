"""MoRO Reviewer-4 Stage 3 -- matched, separate SOTA comparisons.

Four independent samplers are evaluated on 10 numeric datasets x 5 folds
x 3 classifiers. UGO is evaluated on binary datasets with LR/RF only.
UGO is model-specific; a LinearSVC-equivalent UGO probability callback
is NOT available in this adapter. UGO multiclass is excluded from the main
matched comparison due to observed pathological oversampling in preflight.

All expected 750 combinations are logged; unsupported UGO rows are SKIPPED,
not silently omitted or incorrectly treated as failed/zero F1.
No historical MoRO experiment files or results are modified.
"""

from __future__ import annotations

import argparse
import hashlib
import copy
import json
import os
from datetime import datetime
from pathlib import Path
import subprocess
import tempfile
import time
import traceback
import warnings

import numpy as np
import pandas as pd
import openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
METHODS = ("MCSMOTE", "UGO", "VSSMOTE", "GQEO", "LEAO")
NUMERIC_DATASETS = (
    ("banknote-authentication", 1462),
    ("diabetes", 37),
    ("ecoli", 40671),
    ("glass", 41),
    ("heart-statlog", 53),
    ("page-blocks", 30),
    ("parkinsons", 1488),
    ("vehicle", 54),
    ("vertebra-column", 1524),
    ("wdbc", 1510),
)


def locate_rscript() -> Path:
    import shutil
    from glob import glob
    found = shutil.which("Rscript")
    if found:
        return Path(found)
    paths = []
    for env in ("ProgramFiles", "ProgramW6432"):
        root = os.environ.get(env)
        if root:
            paths.extend(glob(str(Path(root) / "R" / "R-*" / "bin" / "Rscript.exe")))
    if not paths:
        raise RuntimeError("Rscript.exe not found. Check that R for Windows is installed.")
    # Newest version path lexicographically is sufficient for common R-4.x names.
    return Path(sorted(paths, reverse=True)[0])


def get_models() -> dict:
    return {
        "LR": LogisticRegression(max_iter=2000, solver="lbfgs"),
        "LinearSVC": LinearSVC(),
        "RF": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1),
    }


def ugo_classifier_for(method: str, model: str, mode: str) -> str:
    if method != "UGO":
        return "NA"
    # No unsupported surrogate for the target LinearSVC classifier.
    return {"LR": "LogReg", "RF": "RF"}.get(model, "SKIPPED")


def skip_reason(method: str, classifier: str, n_classes: int) -> str:
    if method != "UGO":
        return ""
    if n_classes != 2:
        return ("UGO multiclass excluded from matched primary comparison: "
                "preflight observed extreme growth and majority-class generation")
    if classifier == "LinearSVC":
        return ("UGO classifier-specific: LinearSVC has no equivalent "
                "probability callback in this adapter; LDA is not equivalent")
    return ""


def run_r_bridge(rscript: Path, bridge: Path, xtr: np.ndarray, ytr: np.ndarray,
                 method: str, ugo_classifier: str, seed: int,
                 timeout_s: int) -> tuple[np.ndarray, np.ndarray, float, str]:
    with tempfile.TemporaryDirectory(prefix="moro_sota5_") as tmp:
        tmp = Path(tmp)
        x_in, y_in = tmp / "x_train.csv", tmp / "y_train.csv"
        x_out, y_out = tmp / "x_result.csv", tmp / "y_result.csv"
        x_input = pd.DataFrame(np.asarray(xtr, dtype=float),
                               columns=[f"feature_{i}" for i in range(xtr.shape[1])])
        x_input.to_csv(x_in, index=False, float_format="%.17g")
        pd.DataFrame({"label": np.asarray(ytr, dtype=int).astype(str)}).to_csv(y_in, index=False)
        cmd = [str(rscript), "--vanilla", str(bridge), method, ugo_classifier,
               str(x_in), str(y_in), str(x_out), str(y_out), str(seed)]
        started = time.perf_counter()
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout_s, check=False)
        elapsed = time.perf_counter() - started
        if p.returncode != 0:
            raise RuntimeError(f"R process failed (exit={p.returncode}): {p.stderr[-3000:]}")
        if not x_out.is_file() or not y_out.is_file():
            raise RuntimeError("R exited successfully but output files were not created")
        xr = pd.read_csv(x_out).to_numpy(dtype=float)
        yr = pd.read_csv(y_out, dtype={"label": "string"})["label"].astype(int).to_numpy()
        if xr.shape[1] != xtr.shape[1] or len(yr) != xr.shape[0]:
            raise ValueError("R output dimensions disagree with training data")
        if not np.isfinite(xr).all():
            raise ValueError("R output contains non-finite numeric features")
        if not set(np.unique(yr)).issubset(set(np.unique(ytr))):
            raise ValueError("Sampler created a class not present in the fold")
        if len(yr) < len(ytr):
            raise ValueError("Sampler removed training observations")
        pre_counts = dict(zip(*np.unique(ytr, return_counts=True)))
        post_counts = dict(zip(*np.unique(yr, return_counts=True)))
        if any(post_counts.get(c, 0) < n for c, n in pre_counts.items()):
            raise ValueError("Sampler output has fewer records of an original class")
        return xr, yr, elapsed, p.stdout.strip()


def score_ap(model, x_te, y_te, n_classes):
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(x_te)
        scores = scores[:, 1] if n_classes == 2 else scores
    else:
        scores = model.decision_function(x_te)
    if n_classes == 2:
        return float(average_precision_score(y_te, scores))
    onehot = np.eye(n_classes, dtype=int)[np.asarray(y_te, dtype=int)]
    if np.ndim(scores) != 2 or scores.shape[1] != n_classes:
        return float("nan")
    return float(average_precision_score(onehot, scores, average="macro"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "preflight", "full"), default="preflight")
    parser.add_argument("--rscript", default=None, help="Optional absolute Rscript.exe path")
    parser.add_argument("--timeout", type=int, default=600,
                        help="Maximum seconds per R sampling call")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    bridge = Path(__file__).with_name("imbalancekit_bridge.R")
    if not bridge.exists():
        raise FileNotFoundError(bridge)
    rscript = Path(args.rscript) if args.rscript else locate_rscript()
    datasets = (NUMERIC_DATASETS[:1] if args.mode == "pilot" else
                tuple(ds for ds in NUMERIC_DATASETS if ds[0] in
                      {"banknote-authentication", "diabetes", "glass"})
                if args.mode == "preflight" else NUMERIC_DATASETS)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    outdir = project / "results" / f"sota5_{args.mode}_{stamp}"
    outdir.mkdir(parents=True, exist_ok=False)

    rver = subprocess.run([str(rscript), "--vanilla", "-e",
            'cat(as.character(packageVersion("imbalanceKit")))'],
            capture_output=True, text=True, check=True, timeout=60).stdout.strip()
    metadata = {
        "mode": args.mode,
        "rscript": str(rscript),
        "imbalanceKit_version": rver,
        "seed": SEED,
        "folds": "first of stratified 5 folds" if args.mode in ("pilot", "preflight") else 5,
        "numerical_imputation": "median (train fold only)",
        "scaling": "StandardScaler (train fold only)",
        "ugo": "UGO SMOTE+LogReg with LR, SMOTE+RF with RF; binary datasets only; no LinearSVC surrogate",
        "scope": "4 independent methods: all 10 numeric datasets x 3 classifiers; UGO: binary datasets x LR/RF",
        "skipped_rows": "present with status SKIPPED; exclude from statistics",
        "note": "new results only; not a rerun of historical MoRO",
        "datasets": list(datasets),
    }
    (outdir / "sota5_run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Rscript: {rscript}\nimbalanceKit: {rver}")
    print(f"Results will be saved only in: {outdir}")
    rows = []
    control_rows = []
    for name, did in datasets:
        print(f"\nDATASET {name} — OpenML {did}", flush=True)
        dataset = openml.datasets.get_dataset(did)
        xdf, ys, _, _ = dataset.get_data(dataset_format="dataframe",
                    target=dataset.default_target_attribute)
        non_numeric = [c for c in xdf.columns if not pd.api.types.is_numeric_dtype(xdf[c])]
        if non_numeric:
            raise ValueError(f"{name}: non-numeric columns found: {non_numeric}")
        labels = LabelEncoder().fit_transform(ys.to_numpy())
        kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        splits = kfold.split(xdf, labels)
        for fold, (i_tr, i_te) in enumerate(splits, start=1):
            if args.mode in ("pilot", "preflight") and fold > 1:
                break
            pre = Pipeline([("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler())])
            xtr = np.asarray(pre.fit_transform(xdf.iloc[i_tr]), dtype=float)
            xte = np.asarray(pre.transform(xdf.iloc[i_te]), dtype=float)
            ytr, yte = labels[i_tr], labels[i_te]

            # A non-resampled control, saved separately from the method
            # comparisons, permits historical fold/protocol verification.
            for model_name, model_template in get_models().items():
                try:
                    ctrl = copy.deepcopy(model_template)
                    ctrl.fit(xtr, ytr)
                    ctrl_pred = ctrl.predict(xte)
                    control_rows.append({
                        "dataset": name, "openml_id": did, "fold": fold,
                        "classifier": model_name, "BeforeN": len(ytr),
                        "testN": len(yte),
                        "f1_macro": float(f1_score(yte, ctrl_pred,
                                                   average="macro", zero_division=0)),
                        "accuracy": float(accuracy_score(yte, ctrl_pred)),
                        "error": "",
                    })
                except Exception as exc:
                    control_rows.append({
                        "dataset": name, "openml_id": did, "fold": fold,
                        "classifier": model_name, "BeforeN": len(ytr),
                        "testN": len(yte), "f1_macro": np.nan,
                        "accuracy": np.nan, "error": repr(exc),
                    })

            for method in METHODS:
                for model_name, model_template in get_models().items():
                    reason = skip_reason(method, model_name, len(np.unique(labels)))
                    if reason:
                        rows.append({
                            "dataset": name, "openml_id": did,
                            "detected_type": "numeric", "n_classes": len(np.unique(labels)),
                            "fold": fold, "sampler": method, "classifier": model_name,
                            "ugo_internal_classifier": "NOT_RUN",
                            "BeforeN": len(ytr), "AfterN": np.nan,
                            "GeneratedN": np.nan, "SamplingTime": np.nan,
                            "SamplingOK": 0, "ModelOK": 0,
                            "f1_macro": np.nan, "accuracy": np.nan,
                            "avg_precision": np.nan, "SamplingError": "",
                            "ModelError": "", "RLog": "",
                            "BeforeClassCounts": json.dumps(
                                {str(int(cl)): int(n) for cl, n in
                                 zip(*np.unique(ytr, return_counts=True))}, sort_keys=True),
                            "AfterClassCounts": "", "ResampledDataSHA256": "",
                            "status": "SKIPPED", "SkipReason": reason,
                        })
                        print(f"  fold={fold} {method:9s} {model_name:9s} SKIPPED: {reason}",
                              flush=True)
                        continue
                    # Non-UGO samplers can reuse fold output; UGO is model-specific.
                    if method != "UGO" and model_name in ("LinearSVC", "RF"):
                        result = cache
                    else:
                        ugo = ugo_classifier_for(method, model_name, args.mode)
                        try:
                            result = (True, *run_r_bridge(rscript, bridge,
                                      xtr, ytr, method, ugo, SEED + fold,
                                      args.timeout), "")
                        except Exception as exc:
                            result = (False, None, None, float("nan"), "", repr(exc))
                        if method != "UGO":
                            cache = result
                    success, xr, yr, runtime, rlog, err = result
                    ugo = ugo_classifier_for(method, model_name, args.mode)
                    before_counts = {str(int(cl)): int(n) for cl, n in
                        zip(*np.unique(ytr, return_counts=True))}
                    after_counts = ({str(int(cl)): int(n) for cl, n in
                        zip(*np.unique(yr, return_counts=True))} if success else {})
                    sample_hash = (hashlib.sha256(
                        np.ascontiguousarray(xr, dtype="<f8").tobytes() +
                        np.ascontiguousarray(yr, dtype="<i8").tobytes()
                    ).hexdigest() if success else "")
                    row = {
                        "BeforeClassCounts": json.dumps(before_counts, sort_keys=True),
                        "AfterClassCounts": json.dumps(after_counts, sort_keys=True),
                        "ResampledDataSHA256": sample_hash,
                        "dataset": name, "openml_id": did, "detected_type": "numeric",
                        "n_classes": len(np.unique(labels)), "fold": fold,
                        "sampler": method, "classifier": model_name,
                        "ugo_internal_classifier": ugo if method == "UGO" else "",
                        "BeforeN": len(ytr), "AfterN": len(yr) if success else np.nan,
                        "GeneratedN": (len(yr) - len(ytr)) if success else np.nan,
                        "SamplingTime": runtime if success else np.nan,
                        "SamplingOK": int(success), "ModelOK": 0,
                        "f1_macro": np.nan, "accuracy": np.nan,
                        "avg_precision": np.nan,
                        "SamplingError": err, "ModelError": "",
                        "RLog": rlog,
                        "status": "PENDING", "SkipReason": "",
                    }
                    if success:
                        try:
                            model = copy.deepcopy(model_template)
                            model.fit(xr, yr)
                            ypred = model.predict(xte)
                            row["f1_macro"] = float(f1_score(yte, ypred, average="macro", zero_division=0))
                            row["accuracy"] = float(accuracy_score(yte, ypred))
                            row["avg_precision"] = score_ap(model, xte, yte,
                                                           len(np.unique(labels)))
                            row["ModelOK"] = 1
                        except Exception as exc:
                            row["ModelError"] = repr(exc)
                    status = "OK" if row["SamplingOK"] and row["ModelOK"] else "FAILED"
                    row["status"] = status
                    rows.append(row)
                    print(f"  fold={fold} {method:9s} {model_name:9s} "
                          f"{status:6s} f1={row['f1_macro']}", flush=True)
            pd.DataFrame(rows).to_csv(outdir / "sota5_raw_folds.csv", index=False)
            pd.DataFrame(control_rows).to_csv(
                outdir / "sota5_no_resampling_control.csv", index=False)
    df = pd.DataFrame(rows)
    if not df.empty:
        group = (df[df["SamplingOK"].eq(1) & df["ModelOK"].eq(1)]
                 .groupby(["sampler", "classifier"], dropna=False)
                 .agg(n_ok=("f1_macro", "count"), f1_mean=("f1_macro", "mean"),
                      accuracy_mean=("accuracy", "mean"))
                 .reset_index())
        group.to_csv(outdir / "sota5_summary_valid_only.csv", index=False)
        failures = int((df.status == "FAILED").sum())
        skipped = int((df.status == "SKIPPED").sum())
        succeeded = int((df.status == "OK").sum())
        print(f"\nDone. {len(df)} combinations: {succeeded} OK, "
              f"{skipped} intentionally SKIPPED, {failures} FAILED.")
    print(f"Output: {outdir}")
    if args.mode in ("pilot", "preflight"):
        print("IMPORTANT: pilot/preflight results are not publication comparisons.")
    print("UGO scope: binary datasets with LR/RF only; no LDA/LinearSVC surrogate.")


if __name__ == "__main__":
    main()
