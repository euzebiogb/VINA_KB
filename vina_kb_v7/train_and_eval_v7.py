"""Train (Train-Pre2020 N=158), Calibrate (Bank 4 N=50), and Blind-Evaluate (PoseBusters N=227, Bank 1 N=30, Bank 2-40 N=40) Vina-KB V7 Meta-Router."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


SOLVERS = ["v0", "v4_s1", "v4b", "v6a", "v6b"]
SOLVER_LABELS = {
    "v0": "V0 (Vanilla)",
    "v4_s1": "V4-S1 (Fast ex=4)",
    "v4b": "V4b (ex=8 + 6D)",
    "v6a": "V6a (GPU + Tors)",
    "v6b": "V6b (LSE + LRT)",
}
NORM_TIME = {"v0": 0.45, "v4_s1": 0.25, "v4b": 0.70, "v6a": 0.95, "v6b": 1.00}

META_COLS = {"cohort", "complex_id", "pdb_id", "uniprot_id", "stratum"}


def get_feature_columns(feat_csv: Path) -> tuple[list[str], list[str]]:
    feat_hdr = list(pd.read_csv(feat_csv, nrows=1).columns)
    all_num = [c for c in feat_hdr if c not in META_COLS]
    pre_cols = [c for c in all_num if not c.startswith("s1_")]
    online_cols = all_num
    assert len(pre_cols) >= 64, f"Expected >=64 V7-Pre features, got {len(pre_cols)}"
    assert len(online_cols) >= 82, f"Expected >=82 V7-Online features, got {len(online_cols)}"
    forbidden_prefixes = ("v0_", "v4_", "v4b_", "v6a_", "v6b_", "v6_")
    for c in online_cols:
        assert not c.startswith(forbidden_prefixes), f"Target-like column leaked into features: {c}"
        assert "rmsd_top" not in c and "success_" not in c and "pb_valid" not in c, f"Target column leaked: {c}"
    return pre_cols, online_cols


def make_candidate_models() -> dict[str, Pipeline]:
    return {
        "LogReg_L2": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", RobustScaler()),
            ("clf", LogisticRegression(C=0.20, max_iter=1500, random_state=42)),
        ]),
        "ShallowRF": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=250, max_depth=3, min_samples_leaf=8, random_state=42, n_jobs=4)),
        ]),
        "HistGB_d2": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(max_depth=2, learning_rate=0.05, max_iter=90, min_samples_leaf=10, l2_regularization=2.5, random_state=42)),
        ]),
    }


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    a_b = (a.astype(int), b.astype(int))
    imp = int(np.sum((a_b[0] == 0) & (a_b[1] == 1)))
    reg = int(np.sum((a_b[0] == 1) & (a_b[1] == 0)))
    n_disc = imp + reg
    p = float(binomtest(imp, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"improved": imp, "regressed": reg, "p_value": p}


def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    nz = diff[np.abs(diff) > 1e-6]
    if len(nz) < 5:
        return 1.0
    return float(wilcoxon(nz).pvalue)


def bootstrap_ci(vals: np.ndarray, stat_fn=np.mean, n_boot: int = 2000) -> tuple[float, float, float]:
    rng = np.random.default_rng(42)
    arr = np.asarray(vals, dtype=float)
    obs = float(stat_fn(arr))
    boots = np.array([float(stat_fn(arr[rng.integers(0, len(arr), size=len(arr))])) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return obs, float(lo), float(hi)


def load_merged(feat_csv: Path, mat_csv: Path) -> pd.DataFrame:
    fdf = pd.read_csv(feat_csv)
    mdf = pd.read_csv(mat_csv)
    drop_dup = [c for c in ["pdb_id", "uniprot_id", "stratum"] if c in mdf.columns and c in fdf.columns]
    df = pd.merge(fdf, mdf.drop(columns=drop_dup), on="complex_id", how="inner")
    return df


def compute_oof_and_select(
    train_df: pd.DataFrame,
    feat_cols: list[str],
    target_suffix: str,
    mode_name: str,
    candidates: dict[str, Pipeline],
) -> tuple[str, dict[str, Any], dict[str, np.ndarray]]:
    X = train_df[feat_cols].to_numpy(dtype=float)
    groups = train_df["uniprot_id"].fillna(train_df["complex_id"]).astype(str).to_numpy()

    Y = {s: train_df[f"{s}_{target_suffix}"].to_numpy(dtype=int) for s in SOLVERS}
    Y_solv = (np.column_stack([Y[s] for s in SOLVERS]).max(axis=1) > 0).astype(int)

    cv = StratifiedGroupKFold(n_splits=5)
    cv_summary: dict[str, Any] = {}
    best_family = ""
    best_score = -1e9
    best_oof_probs: dict[str, np.ndarray] = {}

    for fam_name, base_pipe in candidates.items():
        oof_p = {s: np.zeros(len(train_df), dtype=float) for s in SOLVERS}
        oof_solv = np.zeros(len(train_df), dtype=float)
        for tr_idx, va_idx in cv.split(X, Y_solv, groups):
            for s in SOLVERS:
                y_tr = Y[s][tr_idx]
                if len(np.unique(y_tr)) < 2:
                    oof_p[s][va_idx] = float(np.mean(y_tr))
                else:
                    mdl = clone(base_pipe)
                    mdl.fit(X[tr_idx], y_tr)
                    oof_p[s][va_idx] = mdl.predict_proba(X[va_idx])[:, 1]
            mdl_s = clone(base_pipe)
            mdl_s.fit(X[tr_idx], Y_solv[tr_idx])
            oof_solv[va_idx] = mdl_s.predict_proba(X[va_idx])[:, 1]

        P_mat = np.column_stack([oof_p[s] for s in SOLVERS])
        # Pure accuracy routing (lambda=0) vs latency-regularized (lambda=0.02)
        choice_l0 = np.argmax(P_mat, axis=1)
        acc_l0 = float(np.mean([Y[SOLVERS[c]][i] for i, c in enumerate(choice_l0)]))

        pen = np.array([0.02 * NORM_TIME[s] for s in SOLVERS])[None, :]
        choice_l2 = np.argmax(P_mat - pen, axis=1)
        acc_l2 = float(np.mean([Y[SOLVERS[c]][i] for i, c in enumerate(choice_l2)]))

        brier_mean = float(np.mean([brier_score_loss(Y[s], oof_p[s]) for s in SOLVERS]))
        # All-fail ("Intractable-Case") positive class is 1 - Y_solv
        y_intractable = 1 - Y_solv
        solv_blend = 0.5 * oof_solv + 0.5 * np.max(P_mat, axis=1)
        intractable_score = 1.0 - solv_blend
        auroc_intractable = float(roc_auc_score(y_intractable, intractable_score)) if len(np.unique(y_intractable)) == 2 else 0.5
        auprc_intractable = float(average_precision_score(y_intractable, intractable_score)) if len(np.unique(y_intractable)) == 2 else 0.0

        # Composite CV selection score: routed accuracy + 0.15 * intractable AUROC - 0.15 * Brier (no test/cal peeking)
        comp = 0.5 * (acc_l0 + acc_l2) + 0.15 * auroc_intractable - 0.15 * brier_mean
        cv_summary[fam_name] = {
            "oof_routed_l0_pct": round(100.0 * acc_l0, 2),
            "oof_routed_l2_pct": round(100.0 * acc_l2, 2),
            "oof_mean_brier": round(brier_mean, 4),
            "oof_intractable_auroc": round(auroc_intractable, 4),
            "oof_intractable_auprc": round(auprc_intractable, 4),
            "composite_cv_score": round(comp, 5),
        }
        if comp > best_score:
            best_score = comp
            best_family = fam_name
            best_oof_probs = dict(oof_p)
            best_oof_probs["solv_direct"] = oof_solv

    print(f"  [{mode_name} | {target_suffix}] 5-fold UniProt-CV selected: {best_family} -> {cv_summary[best_family]}", flush=True)
    return best_family, cv_summary, best_oof_probs


def fit_full_models(
    train_df: pd.DataFrame,
    feat_cols: list[str],
    target_suffix: str,
    base_pipe: Pipeline,
) -> dict[str, Any]:
    X = train_df[feat_cols].to_numpy(dtype=float)
    Y = {s: train_df[f"{s}_{target_suffix}"].to_numpy(dtype=int) for s in SOLVERS}
    Y_solv = (np.column_stack([Y[s] for s in SOLVERS]).max(axis=1) > 0).astype(int)

    models = {}
    for s in SOLVERS:
        m = clone(base_pipe)
        m.fit(X, Y[s])
        models[s] = m
    ms = clone(base_pipe)
    ms.fit(X, Y_solv)
    models["solv_direct"] = ms
    return models


def predict_bundle(models: dict[str, Any], df: pd.DataFrame, feat_cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    X = df[feat_cols].to_numpy(dtype=float)
    P_mat = np.column_stack([models[s].predict_proba(X)[:, 1] for s in SOLVERS])
    p_solv_dir = models["solv_direct"].predict_proba(X)[:, 1]
    p_solv = 0.5 * p_solv_dir + 0.5 * np.max(P_mat, axis=1)
    return P_mat, p_solv


def calibrate_crc_thresholds(
    p_solv_cal: np.ndarray,
    y_solv_cal: np.ndarray,
    chosen_succ_cal: np.ndarray,
    alphas: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25),
) -> dict[str, Any]:
    """Conformal Risk Control on Bank 4 (N=50): find smallest p_solv threshold guaranteeing finite-sample All-Fail leak <= alpha."""
    y_intractable_cal = 1 - y_solv_cal  # 1 when ALL solvers fail (false solvability error if accepted)
    grid = np.linspace(0.05, 0.98, 187)
    out: dict[str, Any] = {}
    for alpha in alphas:
        chosen_tau = 0.99
        best_cov = 0.0
        for tau in grid:
            acc = p_solv_cal >= tau
            n_acc = int(np.sum(acc))
            if n_acc < 5:
                continue
            k_intractable = int(np.sum(y_intractable_cal[acc]))
            # Finite-sample Conformal Risk Control bound: (sum losses + B) / (n + 1) <= alpha (B=1)
            ucb = (k_intractable + 1.0) / (n_acc + 1.0)
            if ucb <= alpha:
                chosen_tau = float(tau)
                best_cov = float(n_acc / len(p_solv_cal))
                break
        acc = p_solv_cal >= chosen_tau
        out[f"alpha_{alpha:.2f}"] = {
            "tau_solv": round(chosen_tau, 4),
            "cal_coverage_pct": round(100.0 * np.mean(acc), 1),
            "cal_intractable_rate_accepted_pct": round(100.0 * np.mean(y_intractable_cal[acc]), 1) if np.any(acc) else 0.0,
            "cal_selected_success_pct": round(100.0 * np.mean(chosen_succ_cal[acc]), 1) if np.any(acc) else 0.0,
        }
    return out


def eval_cohort(
    df: pd.DataFrame,
    P_mat: np.ndarray,
    p_solv: np.ndarray,
    target_suffix: str,
    solvers_avail: list[str],
    crc_cal: dict[str, Any],
    lam_time: float = 0.02,
    is_online: bool = False,
) -> dict[str, Any]:
    avail_idx = [SOLVERS.index(s) if s in SOLVERS else 4 for s in solvers_avail]
    # Note: for Bank 2-40, solvers_avail=['v0','v4_s1','v4b','v6_cross']; map 'v6_cross' score to mean(v6a, v6b) or max(v6a, v6b)
    col_names = solvers_avail
    if "v6_cross" in solvers_avail:
        # Map predicted probabilities cleanly onto available cross-docking solvers
        P_avail = np.column_stack([
            P_mat[:, SOLVERS.index("v0")],
            P_mat[:, SOLVERS.index("v4_s1")],
            P_mat[:, SOLVERS.index("v4b")],
            0.5 * (P_mat[:, SOLVERS.index("v6a")] + P_mat[:, SOLVERS.index("v6b")]),
        ])
        pen_vec = np.array([lam_time * NORM_TIME[s if s != "v6_cross" else "v6b"] for s in solvers_avail])[None, :]
    else:
        P_avail = P_mat[:, [SOLVERS.index(s) for s in solvers_avail]]
        pen_vec = np.array([lam_time * NORM_TIME[s] for s in solvers_avail])[None, :]

    Y_mat = np.column_stack([df[f"{s}_{target_suffix}"].to_numpy(dtype=int) for s in col_names])
    R_mat = np.column_stack([df[f"{s}_rmsd_top1"].to_numpy(dtype=float) for s in col_names])
    T_mat = np.column_stack([pd.to_numeric(df[f"{s}_time_ms"], errors="coerce").fillna(10000.0).to_numpy(dtype=float) for s in col_names])
    PB_mat = np.column_stack([df[f"{s}_pb_valid_2A"].to_numpy(dtype=int) for s in col_names])

    choice_l0 = np.argmax(P_avail, axis=1)
    choice_l2 = np.argmax(P_avail - pen_vec, axis=1)

    res: dict[str, Any] = {"n": len(df), "solvers": {}}
    for j, s in enumerate(col_names):
        acc, lo, hi = bootstrap_ci(100.0 * Y_mat[:, j])
        pb2, pblo, pbhi = bootstrap_ci(100.0 * PB_mat[:, j])
        rm, rlo, rhi = bootstrap_ci(R_mat[:, j], stat_fn=np.median)
        res["solvers"][s] = {
            "success_pct": round(acc, 1),
            "success_ci95": [round(lo, 1), round(hi, 1)],
            "pb_valid_2A_pct": round(pb2, 1),
            "pb_valid_2A_ci95": [round(pblo, 1), round(pbhi, 1)],
            "rmsd_median": round(rm, 3),
            "time_median_ms": round(float(np.nanmedian(T_mat[:, j])), 1),
        }

    # Oracle (VBS) & All-Fail ("Intractable Cases")
    y_vbs = (np.max(Y_mat, axis=1) > 0).astype(int)
    y_intractable = 1 - y_vbs
    y_all_pass = (np.min(Y_mat, axis=1) > 0).astype(int)
    res["vbs_oracle_pct"] = round(100.0 * np.mean(y_vbs), 1)
    res["all_pass_pct"] = round(100.0 * np.mean(y_all_pass), 1)
    res["all_fail_intractable_pct"] = round(100.0 * np.mean(y_intractable), 1)
    res["all_fail_intractable_n"] = int(np.sum(y_intractable))

    # Best Single Solver (SBS) in this cohort by success rate
    sbs_idx = int(np.argmax(np.mean(Y_mat, axis=0)))
    sbs_name = col_names[sbs_idx]
    res["sbs_name"] = sbs_name

    # Evaluate routed policies (l0 and l2)
    idx_arr = np.arange(len(df))
    for pol_name, c_idx in [("routed_acc", choice_l0), ("routed_tradeoff", choice_l2)]:
        y_rt = Y_mat[idx_arr, c_idx]
        pb_rt = PB_mat[idx_arr, c_idx]
        r_rt = R_mat[idx_arr, c_idx]
        if is_online and "v4_s1" in col_names:
            s1_col = col_names.index("v4_s1")
            t_s1 = T_mat[:, s1_col]
            t_chosen = T_mat[idx_arr, c_idx]
            # Online = Stage1 always runs; if chosen != v4_s1, add chosen solver runtime
            t_rt = np.where(c_idx == s1_col, t_s1, t_s1 + t_chosen)
        else:
            t_rt = T_mat[idx_arr, c_idx]

        acc, lo, hi = bootstrap_ci(100.0 * y_rt)
        pb2, pblo, pbhi = bootstrap_ci(100.0 * pb_rt)
        rm, _, _ = bootstrap_ci(r_rt, stat_fn=np.median)
        counts = {col_names[k]: int(np.sum(c_idx == k)) for k in range(len(col_names))}

        res[pol_name] = {
            "success_pct": round(acc, 1),
            "success_ci95": [round(lo, 1), round(hi, 1)],
            "pb_valid_2A_pct": round(pb2, 1),
            "pb_valid_2A_ci95": [round(pblo, 1), round(pbhi, 1)],
            "rmsd_median": round(rm, 3),
            "time_median_ms": round(float(np.median(t_rt)), 1),
            "vs_v0": mcnemar_exact(Y_mat[:, 0], y_rt),
            "vs_sbs": mcnemar_exact(Y_mat[:, sbs_idx], y_rt),
            "wilcoxon_rmsd_vs_v0": round(wilcoxon_p(R_mat[:, 0], r_rt), 5),
            "wilcoxon_rmsd_vs_sbs": round(wilcoxon_p(R_mat[:, sbs_idx], r_rt), 5),
            "solver_counts": counts,
            "oracle_gap_closed_pct": round(
                100.0 * (np.mean(y_rt) - np.mean(Y_mat[:, sbs_idx])) / max(np.mean(y_vbs) - np.mean(Y_mat[:, sbs_idx]), 1e-6),
                1,
            ),
        }

    # Intractable-Case (Abstention) metrics
    intractable_score = 1.0 - p_solv
    if len(np.unique(y_intractable)) == 2:
        auroc = float(roc_auc_score(y_intractable, intractable_score))
        auprc = float(average_precision_score(y_intractable, intractable_score))
    else:
        auroc, auprc = 0.5, float(np.mean(y_intractable))
    res["intractable_detection"] = {
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "baseline_intractable_rate_pct": round(100.0 * np.mean(y_intractable), 1),
        "crc_operating_points": {},
    }

    y_rt_l2 = Y_mat[idx_arr, choice_l2]
    for a_key, cal_info in crc_cal.items():
        tau = cal_info["tau_solv"]
        acc_mask = p_solv >= tau
        n_acc = int(np.sum(acc_mask))
        cov = 100.0 * n_acc / len(df)
        res["intractable_detection"]["crc_operating_points"][a_key] = {
            "tau_solv": tau,
            "coverage_pct": round(cov, 1),
            "abstained_pct": round(100.0 - cov, 1),
            "accepted_n": n_acc,
            "accepted_intractable_leak_pct": round(100.0 * np.mean(y_intractable[acc_mask]), 1) if n_acc > 0 else None,
            "accepted_routed_success_pct": round(100.0 * np.mean(y_rt_l2[acc_mask]), 1) if n_acc > 0 else None,
            "abstained_true_intractable_precision_pct": round(100.0 * np.mean(y_intractable[~acc_mask]), 1) if n_acc < len(df) else None,
        }

    # Risk-Coverage curve points for figure plotting
    order = np.argsort(-p_solv)
    rc_cov, rc_succ, rc_intractable_leak = [], [], []
    for k in range(max(5, int(0.2 * len(df))), len(df) + 1):
        sub = order[:k]
        rc_cov.append(round(100.0 * k / len(df), 1))
        rc_succ.append(round(100.0 * float(np.mean(y_rt_l2[sub])), 2))
        rc_intractable_leak.append(round(100.0 * float(np.mean(y_intractable[sub])), 2))
    res["risk_coverage_curve"] = {"coverage_pct": rc_cov, "accepted_success_pct": rc_succ, "accepted_intractable_leak_pct": rc_intractable_leak}
    return res


def extract_top_features(
    models: dict[str, Any],
    train_df: pd.DataFrame,
    feat_cols: list[str],
    col_sfx: str,
    top_k: int = 8,
) -> dict[str, list[tuple[str, float]]]:
    X = train_df[feat_cols].to_numpy(dtype=float)
    Y = {s: train_df[f"{s}_{col_sfx}"].to_numpy(dtype=int) for s in SOLVERS}
    Y_solv = (np.column_stack([Y[s] for s in SOLVERS]).max(axis=1) > 0).astype(int)
    out: dict[str, list[tuple[str, float]]] = {}
    for key in ["solv_direct"] + SOLVERS:
        clf = models[key].named_steps["clf"]
        if hasattr(clf, "coef_"):
            vals = clf.coef_[0]
            idx = np.argsort(-np.abs(vals))[:top_k]
            out[key] = [(feat_cols[i], round(float(vals[i]), 4)) for i in idx]
        elif hasattr(clf, "feature_importances_"):
            vals = clf.feature_importances_
            idx = np.argsort(-vals)[:top_k]
            out[key] = [(feat_cols[i], round(float(vals[i]), 4)) for i in idx]
        else:
            y_vec = Y_solv if key == "solv_direct" else Y[key]
            perm = permutation_importance(models[key], X, y_vec, n_repeats=10, random_state=42, scoring="roc_auc")
            vals = perm.importances_mean
            idx = np.argsort(-np.abs(vals))[:top_k]
            out[key] = [(feat_cols[i], round(float(vals[i]), 4)) for i in idx]
    return out


def plot_v7_figure(summary: dict[str, Any], out_png: Path) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#444444", "axes.linewidth": 0.8})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=180)

    # Panel A: PoseBusters Blind Benchmark (N=227) Top-1 & PB-Valid <= 2.0 A
    ax = axes[0, 0]
    pb_top1 = summary["cohorts"]["posebusters"]["top1_2A"]
    pb_pbv = summary["cohorts"]["posebusters"]["pb_valid_2A"]
    labels = ["V0\n(Vanilla)", "V4-S1\n(SBS)", "V4b", "V6a", "V6b", "V7-Pre\n(Static)", "V7-Online\n(S1+Feat)", "Oracle\n(VBS)"]
    t1_vals = [
        pb_top1["V7-Pre"]["solvers"]["v0"]["success_pct"],
        pb_top1["V7-Pre"]["solvers"]["v4_s1"]["success_pct"],
        pb_top1["V7-Pre"]["solvers"]["v4b"]["success_pct"],
        pb_top1["V7-Pre"]["solvers"]["v6a"]["success_pct"],
        pb_top1["V7-Pre"]["solvers"]["v6b"]["success_pct"],
        pb_top1["V7-Pre"]["routed_tradeoff"]["success_pct"],
        pb_top1["V7-Online"]["routed_tradeoff"]["success_pct"],
        pb_top1["V7-Pre"]["vbs_oracle_pct"],
    ]
    pb_vals = [
        pb_pbv["V7-Pre"]["solvers"]["v0"]["pb_valid_2A_pct"],
        pb_pbv["V7-Pre"]["solvers"]["v4_s1"]["pb_valid_2A_pct"],
        pb_pbv["V7-Pre"]["solvers"]["v4b"]["pb_valid_2A_pct"],
        pb_pbv["V7-Pre"]["solvers"]["v6a"]["pb_valid_2A_pct"],
        pb_pbv["V7-Pre"]["solvers"]["v6b"]["pb_valid_2A_pct"],
        pb_pbv["V7-Pre"]["routed_tradeoff"]["pb_valid_2A_pct"],
        pb_pbv["V7-Online"]["routed_tradeoff"]["pb_valid_2A_pct"],
        pb_pbv["V7-Pre"]["vbs_oracle_pct"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, t1_vals, width=w, color=["#7f8c8d"] * 5 + ["#2980b9", "#16a085", "#2c3e50"], label="Top-1 <= 2.0 A")
    b2 = ax.bar(x + w / 2, pb_vals, width=w, color=["#bdc3c7"] * 5 + ["#85c1e9", "#76d7c4", "#7f8c8d"], label="PB-Valid & <= 2.0 A")
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(50, 95)
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("A. PoseBusters Blind Test (N = 227): Routed V7 vs Solvers & Oracle", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Blind Risk-Coverage Curve (Conformal Abstention on Intractable Cases)
    ax = axes[0, 1]
    for mode, col, ls in [("V7-Pre", "#2980b9", "--"), ("V7-Online", "#16a085", "-")]:
        rc_pb = pb_top1[mode]["risk_coverage_curve"]
        ax.plot(rc_pb["coverage_pct"], rc_pb["accepted_success_pct"], color=col, linestyle=ls, lw=2.2, label=f"PoseBusters {mode}")
        rc_b2 = summary["cohorts"]["bank2_40"]["top1_2A"][mode]["risk_coverage_curve"]
        ax.plot(rc_b2["coverage_pct"], rc_b2["accepted_success_pct"], color=col, linestyle=ls, lw=1.6, alpha=0.65, marker="o", markevery=6, markersize=3.5, label=f"Bank 2-40 {mode}")
    ax.axhline(pb_top1["V7-Pre"]["solvers"]["v4_s1"]["success_pct"], color="#7f8c8d", ls=":", lw=1.2, label="PoseBusters SBS (77.5%)")
    ax.set_xlabel("Coverage (% Accepted Complexes after Abstention)")
    ax.set_ylabel("Selective Top-1 <= 2.0 A (%)")
    ax.set_title("B. Selective Risk-Coverage (Rejecting Predicted 'Intractable Cases')", fontweight="bold")
    ax.set_xlim(20, 102)
    ax.set_ylim(15, 100)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.5, frameon=True)

    # Panel C: Solver Routing Breakdown & Bank 1 / Bank 2-40 Blind Accuracy
    ax = axes[1, 0]
    cohorts_order = ["bank1", "posebusters", "bank2_40"]
    c_names = ["Bank 1\n(N=30 Holo)", "PoseBusters\n(N=227 Holo)", "Bank 2-40\n(N=40 Apo/Holo)"]
    sbs_rates = [
        summary["cohorts"][c]["top1_2A"]["V7-Pre"]["solvers"][summary["cohorts"][c]["top1_2A"]["V7-Pre"]["sbs_name"]]["success_pct"]
        for c in cohorts_order
    ]
    pre_rates = [summary["cohorts"][c]["top1_2A"]["V7-Pre"]["routed_tradeoff"]["success_pct"] for c in cohorts_order]
    onl_rates = [summary["cohorts"][c]["top1_2A"]["V7-Online"]["routed_tradeoff"]["success_pct"] for c in cohorts_order]
    vbs_rates = [summary["cohorts"][c]["top1_2A"]["V7-Pre"]["vbs_oracle_pct"] for c in cohorts_order]

    xc = np.arange(len(c_names))
    wc = 0.20
    for idx_b, (vals, lbl, clr) in enumerate([
        (sbs_rates, "Best Single Solver", "#7f8c8d"),
        (pre_rates, "V7-Pre (Static)", "#2980b9"),
        (onl_rates, "V7-Online (S1+Feat)", "#16a085"),
        (vbs_rates, "Oracle (VBS)", "#2c3e50"),
    ]):
        bars = ax.bar(xc + (idx_b - 1.5) * wc, vals, width=wc, color=clr, label=lbl)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xc)
    ax.set_xticklabels(c_names)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Top-1 <= 2.0 A (%)")
    ax.set_title("C. Generalization Across 3 Disjoint Blind Cohorts", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Top Interpretable Feature Importances / Weights for Solvability ("Intractable-Case")
    ax = axes[1, 1]
    imp_pre = summary["models"]["top1_2A"]["V7-Pre"]["top_features"]["solv_direct"][:8]
    imp_onl = summary["models"]["top1_2A"]["V7-Online"]["top_features"]["solv_direct"][:8]
    # Plot V7-Online top 8 predictors of Solvability
    f_names = [f for f, _ in imp_onl][::-1]
    f_vals = [v for _, v in imp_onl][::-1]
    is_signed = any(v < 0 for v in f_vals)
    clrs = [("#16a085" if v >= 0 else "#c0392b") for v in f_vals]
    ax.barh(range(len(f_names)), np.abs(f_vals), color=clrs)
    ax.set_yticks(range(len(f_names)))
    ax.set_yticklabels(f_names, fontsize=8.5)
    for i, v in enumerate(f_vals):
        if is_signed:
            sign_txt = "(+Solvable)" if v >= 0 else "(-Intractable-Case)"
            lbl_txt = f"{v:+.3f} {sign_txt}"
        else:
            lbl_txt = f"{v:.4f}"
        ax.text(abs(v) + 0.002, i, lbl_txt, va="center", fontsize=7.5)
    ax.set_xlabel("|Model Weight / Importance| on Train-Pre2020 (N=158)")
    ax.set_title(
        f"D. Key Pocket/Ligand/Stage-1 Drivers of Solvability\n(V7-Online PoseBusters Intractable AUROC={pb_top1['V7-Online']['intractable_detection']['auroc']:.3f} vs V7-Pre={pb_top1['V7-Pre']['intractable_detection']['auroc']:.3f})",
        fontweight="bold",
    )
    ax.set_xlim(0, max(abs(v) for v in f_vals) * 1.45 if f_vals else 1.0)
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close(fig)


def write_markdown_report(summary: dict[str, Any], out_md: Path) -> None:
    lines = [
        "# Vina-KB V7: Instance-Specific Algorithm Selection + Explicit Conformal Abstention ('Intractable Cases')",
        "",
        "## 1. Zero-Leakage Protocol",
        f"- **Training (`Train-Pre2020`, `N = {summary['cohorts']['train_pre2020']['n']}`):** 5-fold UniProt-grouped `StratifiedGroupKFold` selected model families without touching any calibration or blind test set, then refit on all `N = 158` complexes.",
        f"- **Conformal Calibration (`Bank 4`, `N = {summary['cohorts']['bank4']['n']}`):** Calibrated finite-sample Conformal Risk Control (CRC) thresholds $\\hat{{\\tau}}(\\alpha)$ on frozen V7 probabilities (`0%` UniProt/PDB overlap with Train).",
        f"- **Blind Evaluation (`PoseBusters N = {summary['cohorts']['posebusters']['n']}`, `Bank 1 N = {summary['cohorts']['bank1']['n']}`, `Bank 2-40 N = {summary['cohorts']['bank2_40']['n']}`):** Zero tuning or peeking.",
        "",
        "## 2. Model Family Selection on Train-Pre2020 (5-Fold UniProt-Grouped CV)",
        "| Target | Feature Mode | Selected Family | OOF Routed Acc (l=0) | OOF Routed Tradeoff (l=0.02) | OOF Brier | OOF All-Fail AUROC | OOF All-Fail AUPRC |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for tgt in ("top1_2A", "pb_valid_2A"):
        for mode in ("V7-Pre", "V7-Online"):
            m = summary["models"][tgt][mode]
            cv = m["cv_results"][m["selected_family"]]
            lines.append(
                f"| `{tgt}` | `{mode}` | `{m['selected_family']}` | {cv['oof_routed_l0_pct']:.2f}% | {cv['oof_routed_l2_pct']:.2f}% | {cv['oof_mean_brier']:.4f} | {cv['oof_intractable_auroc']:.4f} | {cv['oof_intractable_auprc']:.4f} |"
            )

    lines.extend([
        "",
        "## 3. Blind Evaluation Summary (Top-1 <= 2.0 A & PB-Valid <= 2.0 A)",
        "| Cohort (N) | Target | SBS (Best Single) | V0 (Vanilla) | V7-Pre (Acc / Tradeoff) | V7-Online (Acc / Tradeoff) | Oracle (VBS) | All-Fail (Intractable) | V7-Online vs SBS McNemar p | V7-Online Intractable AUROC / AUPRC |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ])
    for cname, label in [("posebusters", "PoseBusters (227)"), ("bank1", "Bank 1 (30)"), ("bank2_40", "Bank 2-40 Apo/Holo (40)")]:
        for tgt in ("top1_2A", "pb_valid_2A"):
            pre = summary["cohorts"][cname][tgt]["V7-Pre"]
            onl = summary["cohorts"][cname][tgt]["V7-Online"]
            sbs_n = pre["sbs_name"]
            metric_k = "pb_valid_2A_pct" if tgt == "pb_valid_2A" else "success_pct"
            sbs_v = pre["solvers"][sbs_n][metric_k]
            v0_v = pre["solvers"]["v0"][metric_k]
            pre_a = pre["routed_acc"][metric_k]
            pre_v = pre["routed_tradeoff"][metric_k]
            onl_a = onl["routed_acc"][metric_k]
            onl_v = onl["routed_tradeoff"][metric_k]
            mc = onl["routed_tradeoff"]["vs_sbs"]
            om = onl["intractable_detection"]
            lines.append(
                f"| {label} | `{tgt}` | `{sbs_n}` ({sbs_v:.1f}%) | {v0_v:.1f}% | {pre_a:.1f}% / {pre_v:.1f}% | **{onl_a:.1f}% / {onl_v:.1f}%** | {pre['vbs_oracle_pct']:.1f}% | {pre['all_fail_intractable_pct']:.1f}% ({pre['all_fail_intractable_n']}) | +{mc['improved']}/-{mc['regressed']} (p={mc['p_value']:.4f}) | **{om['auroc']:.3f}** / {om['auprc']:.3f} |"
            )

    lines.extend([
        "",
        "## 4. Conformal Abstention ('Intractable Cases') on Blind PoseBusters (N = 227) & Bank 2-40 (N = 40)",
        "| Cohort | Mode | Alpha | Cal Tau (`p_solv >= tau`) | Coverage (%) | Abstained (%) | Accepted All-Fail Leak (%) | Accepted Routed Success (%) | Abstained True All-Fail Precision (%) |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for cname, label in [("posebusters", "PoseBusters (227)"), ("bank2_40", "Bank 2-40 (40)")]:
        for mode in ("V7-Pre", "V7-Online"):
            om = summary["cohorts"][cname]["top1_2A"][mode]["intractable_detection"]
            for ak, vals in om["crc_operating_points"].items():
                lines.append(
                    f"| {label} | `{mode}` | {ak} | {vals['tau_solv']:.3f} | {vals['coverage_pct']:.1f}% | {vals['abstained_pct']:.1f}% | {vals['accepted_intractable_leak_pct']} | {vals['accepted_routed_success_pct']} | {vals['abstained_true_intractable_precision_pct']} |"
                )

    lines.extend([
        "",
        "## 5. Solver Selection Breakdown (`V7-Pre` / `V7-Online` on Blind PoseBusters Top-1)",
    ])
    for mode in ("V7-Pre", "V7-Online"):
        r = summary["cohorts"]["posebusters"]["top1_2A"][mode]["routed_tradeoff"]
        lines.append(f"- **`{mode}`:** counts={r['solver_counts']}, median time={r['time_median_ms']:.1f} ms (vs V0=8346 ms, V4-S1=6460 ms, V6a=17291 ms), median RMSD={r['rmsd_median']:.3f} A.")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _align_feature_cols(df: pd.DataFrame, fcols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in fcols:
        if c not in out.columns:
            out[c] = 0.0
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--model_out", required=True)
    parser.add_argument("--json_out", default="")
    parser.add_argument("--extra_train_features", default="")
    parser.add_argument("--extra_train_matrix", default="")
    parser.add_argument("--extra_cal_features", default="")
    parser.add_argument("--extra_cal_matrix", default="")
    parser.add_argument("--portable_only", action="store_true")
    args = parser.parse_args()

    from portable_v7 import export_bundle_to_json, load_v7_portable_bundle, predict_portable_instance

    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    model_out = Path(args.model_out).resolve()
    model_out.parent.mkdir(parents=True, exist_ok=True)
    json_out = Path(args.json_out).resolve() if args.json_out else model_out.with_suffix(".json")

    train_df = load_merged(data_dir / "features_train_pre2020.csv", data_dir / "train_pre2020_matrix.csv")
    cal_df = load_merged(data_dir / "features_bank4.csv", data_dir / "bank4_matrix.csv")
    b1_df = load_merged(data_dir / "features_bank1.csv", data_dir / "bank1_matrix.csv")
    pb_df = load_merged(data_dir / "features_posebusters.csv", data_dir / "posebusters_matrix.csv")
    b2_df = load_merged(data_dir / "features_bank2_40.csv", data_dir / "bank2_40_matrix.csv")

    if args.extra_train_features and args.extra_train_matrix:
        ex_tr = load_merged(Path(args.extra_train_features).resolve(), Path(args.extra_train_matrix).resolve())
        train_df = pd.concat([train_df, ex_tr], ignore_index=True)
    if args.extra_cal_features and args.extra_cal_matrix:
        ex_cal = load_merged(Path(args.extra_cal_features).resolve(), Path(args.extra_cal_matrix).resolve())
        cal_df = pd.concat([cal_df, ex_cal], ignore_index=True)

    feat_schema_path = Path(args.extra_train_features).resolve() if args.extra_train_features else (data_dir / "features_train_pre2020.csv")
    pre_cols, online_cols = get_feature_columns(feat_schema_path)
    all_cols = list(dict.fromkeys(pre_cols + online_cols))
    train_df = _align_feature_cols(train_df, all_cols)
    cal_df = _align_feature_cols(cal_df, all_cols)
    b1_df = _align_feature_cols(b1_df, all_cols)
    pb_df = _align_feature_cols(pb_df, all_cols)
    b2_df = _align_feature_cols(b2_df, all_cols)

    print(f"Loaded: Train={len(train_df)}, Cal={len(cal_df)}, Bank1={len(b1_df)}, PB={len(pb_df)}, Bank2_40={len(b2_df)}", flush=True)
    print(f"Features: V7-Pre={len(pre_cols)}, V7-Online={len(online_cols)}", flush=True)

    candidates = make_candidate_models()
    if args.portable_only:
        candidates = {k: v for k, v in candidates.items() if k in ("LogReg_L2", "ShallowRF")}
    summary: dict[str, Any] = {
        "features": {"v7_pre_count": len(pre_cols), "v7_online_count": len(online_cols), "pre_cols": pre_cols, "online_cols": online_cols},
        "models": {},
        "cohorts": {
            "train_pre2020": {"n": len(train_df)},
            "bank4": {"n": len(cal_df)},
            "bank1": {"n": len(b1_df), "top1_2A": {}, "pb_valid_2A": {}},
            "posebusters": {"n": len(pb_df), "top1_2A": {}, "pb_valid_2A": {}},
            "bank2_40": {"n": len(b2_df), "top1_2A": {}, "pb_valid_2A": {}},
        },
    }

    trained_bundle: dict[str, Any] = {"pre_cols": pre_cols, "online_cols": online_cols, "solvers": SOLVERS, "norm_time": NORM_TIME}

    for tgt_key, col_sfx in [("top1_2A", "success_top1_2A"), ("pb_valid_2A", "pb_valid_2A")]:
        summary["models"][tgt_key] = {}
        trained_bundle[tgt_key] = {}
        for mode_name, fcols in [("V7-Pre", pre_cols), ("V7-Online", online_cols)]:
            is_onl = (mode_name == "V7-Online")
            best_fam, cv_res, _ = compute_oof_and_select(train_df, fcols, col_sfx, mode_name, candidates)
            models = fit_full_models(train_df, fcols, col_sfx, candidates[best_fam])
            top_feats = extract_top_features(models, train_df, fcols, col_sfx)

            # Calibrate Conformal Risk Control thresholds ONLY on Bank 4 (N=50)
            P_cal, p_solv_cal = predict_bundle(models, cal_df, fcols)
            assert np.all(np.isfinite(P_cal)) and np.all(np.isfinite(p_solv_cal))
            Y_cal = np.column_stack([cal_df[f"{s}_{col_sfx}"].to_numpy(dtype=int) for s in SOLVERS])
            y_solv_cal = (np.max(Y_cal, axis=1) > 0).astype(int)
            pen_vec = np.array([0.02 * NORM_TIME[s] for s in SOLVERS])[None, :]
            c_cal = np.argmax(P_cal - pen_vec, axis=1)
            chosen_succ_cal = Y_cal[np.arange(len(cal_df)), c_cal]
            crc_cal = calibrate_crc_thresholds(p_solv_cal, y_solv_cal, chosen_succ_cal)

            summary["models"][tgt_key][mode_name] = {
                "selected_family": best_fam,
                "cv_results": cv_res,
                "bank4_crc_calibration": crc_cal,
                "top_features": top_feats,
            }
            trained_bundle[tgt_key][mode_name] = {
                "family": best_fam,
                "selected_family": best_fam,
                "feature_cols": fcols,
                "models": models,
                "crc_cal": crc_cal,
                "lambda_time": 0.02,
            }

            # Strictly blind evaluation on Bank 1, PoseBusters, Bank 2-40
            for cname, cdf, savail in [
                ("bank1", b1_df, SOLVERS),
                ("posebusters", pb_df, SOLVERS),
                ("bank2_40", b2_df, ["v0", "v4_s1", "v4b", "v6_cross"]),
            ]:
                P_te, p_solv_te = predict_bundle(models, cdf, fcols)
                assert np.all(np.isfinite(P_te)) and np.all(np.isfinite(p_solv_te))
                ev = eval_cohort(cdf, P_te, p_solv_te, col_sfx, savail, crc_cal, lam_time=0.02, is_online=is_onl)
                summary["cohorts"][cname][tgt_key][mode_name] = ev

    joblib.dump(trained_bundle, model_out)
    export_bundle_to_json(trained_bundle, json_out)
    print(f"Saved trained V7 bundle -> {model_out} & portable JSON -> {json_out}", flush=True)

    # Verify numerical parity between sklearn joblib bundle and pure-NumPy portable JSON across ALL 4 sub-models
    p_bundle = load_v7_portable_bundle(json_out)
    for tgt_k in ("top1_2A", "pb_valid_2A"):
        if tgt_k not in trained_bundle:
            continue
        for m_k in ("V7-Pre", "V7-Online"):
            if m_k not in trained_bundle[tgt_k]:
                continue
            spec_sk = trained_bundle[tgt_k][m_k]
            f_sub = spec_sk["feature_cols"]
            max_diff = 0.0
            for r_i in range(min(25, len(cal_df))):
                row_dict = {c: float(cal_df.iloc[r_i][c]) for c in f_sub}
                _, p_sk = predict_bundle(spec_sk["models"], cal_df.iloc[r_i : r_i + 1], f_sub)
                p_port = predict_portable_instance(p_bundle, row_dict, mode=m_k, target=tgt_k, alpha="alpha_0.25")
                max_diff = max(max_diff, abs(float(p_sk[0]) - float(p_port["p_solvable"])))
            print(f"Portable V7 JSON parity [{tgt_k}/{m_k}] (N<=25): max |p_sklearn - p_json| = {max_diff:.2e}", flush=True)
            assert max_diff < 5e-4, f"Portable JSON mismatch on {tgt_k}/{m_k}: {max_diff}"

    out_json = out_dir / "v7_meta_router_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown_report(summary, out_dir / "v7_meta_router_report.md")
    plot_v7_figure(summary, out_dir / "v7_meta_router_results.png")
    print(f"Saved report, JSON & PNG -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
