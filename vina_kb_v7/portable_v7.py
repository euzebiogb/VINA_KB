"""Portable pure-NumPy JSON serialization & inference for Vina-KB V7 models (zero sklearn/NumPy ABI lock)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _export_tree(tree_obj: Any) -> dict[str, Any]:
    tr = tree_obj.tree_
    # For binary classification (classes [0, 1]), store probability of class 1 at each node
    vals = tr.value[:, 0, :]
    sums = np.maximum(np.sum(vals, axis=1, keepdims=True), 1e-12)
    if vals.shape[1] >= 2:
        probs = (vals[:, 1:2] / sums)[:, 0]
    else:
        probs = vals[:, 0] / sums[:, 0]
    return {
        "children_left": tr.children_left.tolist(),
        "children_right": tr.children_right.tolist(),
        "feature": tr.feature.tolist(),
        "threshold": [float(t) for t in tr.threshold.tolist()],
        "prob_pos": [float(p) for p in probs.tolist()],
    }


def _export_pipeline(pipe: Any) -> dict[str, Any]:
    steps = list(pipe.named_steps.keys())
    imp = pipe.named_steps["imp"]
    out: dict[str, Any] = {
        "imputer_medians": [float(v) if np.isfinite(v) else 0.0 for v in imp.statistics_.tolist()],
    }
    for sc_name in ("sc", "scaler"):
        if sc_name in pipe.named_steps:
            sc = pipe.named_steps[sc_name]
            center = sc.center_ if hasattr(sc, "center_") else sc.mean_
            out["scaler_mean"] = [float(v) if np.isfinite(v) else 0.0 for v in center.tolist()]
            out["scaler_scale"] = [float(v) if (np.isfinite(v) and abs(v) > 1e-12) else 1.0 for v in sc.scale_.tolist()]
            break
    clf = pipe.named_steps["clf"]
    cls_name = type(clf).__name__
    if cls_name == "LogisticRegression":
        out["model_type"] = "logreg"
        out["coef"] = [float(v) for v in clf.coef_[0].tolist()]
        out["intercept"] = float(clf.intercept_[0])
    elif cls_name == "RandomForestClassifier":
        out["model_type"] = "rf"
        out["trees"] = [_export_tree(est) for est in clf.estimators_]
    else:
        raise TypeError(f"Unsupported classifier for portable JSON export: {cls_name} (steps={steps})")
    return out


def export_bundle_to_json(bundle: dict[str, Any], out_json: Path) -> None:
    payload: dict[str, Any] = {
        "format": "vina_kb_v7_portable_v1",
        "solvers": bundle["solvers"],
        "norm_time": bundle["norm_time"],
        "targets": {},
    }
    for tgt in ("top1_2A", "pb_valid_2A"):
        if tgt not in bundle:
            continue
        payload["targets"][tgt] = {}
        for mode_name, spec in bundle[tgt].items():
            payload["targets"][tgt][mode_name] = {
                "selected_family": spec.get("selected_family", ""),
                "feature_cols": spec["feature_cols"],
                "lambda_time": float(spec.get("lambda_time", 0.0)),
                "crc_cal": spec.get("crc_cal", {}),
                "models": {
                    mkey: _export_pipeline(mpipe)
                    for mkey, mpipe in spec["models"].items()
                },
            }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _eval_tree_single(tr: dict[str, Any], row32: np.ndarray) -> float:
    cl = tr["children_left"]
    cr = tr["children_right"]
    feat = tr["feature"]
    thr = tr["threshold"]
    ppos = tr["prob_pos"]
    node = 0
    while cl[node] != -1:
        if float(row32[feat[node]]) <= float(thr[node]):
            node = cl[node]
        else:
            node = cr[node]
    return float(ppos[node])


def predict_proba_portable(model_spec: dict[str, Any], x_row: np.ndarray) -> float:
    """Evaluate exported portable classifier on a single 1D feature row (NaNs supported)."""
    med = np.asarray(model_spec["imputer_medians"], dtype=float)
    row = np.where(np.isfinite(x_row), x_row, med)
    if "scaler_mean" in model_spec:
        mean = np.asarray(model_spec["scaler_mean"], dtype=float)
        scale = np.asarray(model_spec["scaler_scale"], dtype=float)
        row = (row - mean) / scale

    mtype = model_spec["model_type"]
    if mtype == "logreg":
        coef = np.asarray(model_spec["coef"], dtype=float)
        z = float(np.dot(row, coef) + float(model_spec["intercept"]))
        if z >= 0:
            return float(1.0 / (1.0 + np.exp(-z)))
        ez = float(np.exp(z))
        return float(ez / (1.0 + ez))
    elif mtype == "rf":
        trees = model_spec["trees"]
        # Match scikit-learn DecisionTreeClassifier float32 input cast exactly
        row32 = row.astype(np.float32)
        return float(sum(_eval_tree_single(tr, row32) for tr in trees) / max(len(trees), 1))
    raise ValueError(f"Unknown portable model_type: {mtype}")


def load_v7_portable_bundle(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != "vina_kb_v7_portable_v1":
        raise ValueError(f"Invalid portable V7 JSON format in {path}")
    return data


def predict_portable_instance(
    bundle: dict[str, Any],
    features: dict[str, float],
    mode: str = "V7-Online",
    target: str = "top1_2A",
    alpha: str = "alpha_0.25",
    lambda_time: float | None = None,
) -> dict[str, Any]:
    """Compute conformal solvability p_solv and OOD abstention flags cleanly with zero sklearn dependency."""
    spec = bundle["targets"][target][mode]
    fcols: list[str] = spec["feature_cols"]
    x_row = np.array([float(features.get(c, np.nan)) for c in fcols], dtype=float)

    solvers: list[str] = bundle["solvers"]
    norm_t: dict[str, float] = bundle["norm_time"]
    lam = float(spec["lambda_time"]) if lambda_time is None else float(lambda_time)

    probs = {s: predict_proba_portable(spec["models"][s], x_row) for s in solvers}
    p_dir = predict_proba_portable(spec["models"]["solv_direct"], x_row)
    p_solv = 0.5 * p_dir + 0.5 * max(probs.values())

    cal = spec["crc_cal"].get(alpha, {})
    tau = float(cal.get("tau_solv", 0.50))

    # Deterministic physical OOD guards (prevents false HIGH_CONFIDENCE on >18m macrocycles & NA/binuclear OOD)
    max_ring = float(features.get("max_ring_size", 0.0))
    na_frac = float(features.get("na_atom_frac_10A", 0.0))
    n_met = float(features.get("n_metals_8A", 0.0))
    if max_ring >= 19.0:
        abstained = True
        flag = "WARNING_MACROCYCLE_OOD"
    else:
        eff_tau = max(tau, 0.65) if (na_frac >= 0.15 or n_met >= 2.0) else tau
        abstained = bool(p_solv < eff_tau)
        tau_high = float(spec["crc_cal"].get("alpha_0.15", {}).get("tau_solv", 0.65))
        if na_frac >= 0.15 or n_met >= 2.0:
            tau_high = max(tau_high, 0.72)
        if abstained:
            flag = "WARNING_CASO_OMISSO"
        elif p_solv >= tau_high:
            flag = "HIGH_CONFIDENCE"
        else:
            flag = "MEDIUM_CONFIDENCE"

    utilities = {s: probs[s] - lam * float(norm_t[s]) for s in solvers}
    chosen = max(solvers, key=lambda s: utilities[s])

    return {
        "mode": mode,
        "target": target,
        "alpha": alpha,
        "tau_solv": tau,
        "p_solvable": round(p_solv, 4),
        "abstained": abstained,
        "confidence_flag": flag,
        "chosen_solver": chosen,
        "per_solver_prob": {s: round(probs[s], 4) for s in solvers},
    }
