"""March & Willcox (2012) Derivative-Free Trust-Region Multifidelity RBF Optimizer with analytical LF+RBF gradients."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
from scipy.optimize import minimize


def _rodrigues_R_and_dR(rotvec: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Compute rotation matrix R(w) and exact 3x3 partials dR/dw_k (Taylor-safe near w=0)."""
    th2 = float(np.dot(rotvec, rotvec))
    th = np.sqrt(th2)
    wx, wy, wz = float(rotvec[0]), float(rotvec[1]), float(rotvec[2])
    K = np.array([[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]], dtype=np.float64)
    K2 = K @ K

    if th < 1e-4:
        a = 1.0 - th2 / 6.0
        b = 0.5 - th2 / 24.0
        R = np.eye(3) + a * K + b * K2
        # Exact first-order dR/dw_k at small theta
        dKs = [
            np.array([[0, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64),
            np.array([[0, 0, 1], [0, 0, 0], [-1, 0, 0]], dtype=np.float64),
            np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0]], dtype=np.float64),
        ]
        dRs = []
        for k in range(3):
            wk = float(rotvec[k])
            da = -wk / 3.0
            db = -wk / 12.0
            dK2 = dKs[k] @ K + K @ dKs[k]
            dRs.append(a * dKs[k] + da * K + b * dK2 + db * K2)
        return R, dRs

    s = np.sin(th)
    c = np.cos(th)
    a = s / th
    b = (1.0 - c) / th2
    R = np.eye(3) + a * K + b * K2
    da_dth = (th * c - s) / th2
    db_dth = (th * s - 2.0 * (1.0 - c)) / (th2 * th)
    dKs = [
        np.array([[0, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64),
        np.array([[0, 0, 1], [0, 0, 0], [-1, 0, 0]], dtype=np.float64),
        np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0]], dtype=np.float64),
    ]
    dRs = []
    for k in range(3):
        dth = float(rotvec[k]) / th
        dK2 = dKs[k] @ K + K @ dKs[k]
        dRs.append(a * dKs[k] + (da_dth * dth) * K + b * dK2 + (db_dth * dth) * K2)
    return R, dRs


def rodrigues_transform(xyz0: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Apply 6D rigid-body perturbation z = [tx, ty, tz, rx, ry, rz] around ligand centroid."""
    center = np.mean(xyz0, axis=0, keepdims=True)
    pts = xyz0 - center
    R, _ = _rodrigues_R_and_dR(z[3:6])
    return pts @ R.T + center + z[0:3][None, :]


def fit_rbf_error_model(Z: np.ndarray, errs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit cubic RBF + linear polynomial surrogate e(z) = sum c_i ||z - z_i||^3 + a + b^T z."""
    m, d = Z.shape
    diff = Z[:, None, :] - Z[None, :, :]
    r = np.sqrt(np.sum(diff * diff, axis=2))
    Phi = r ** 3
    P = np.column_stack([np.ones(m), Z])

    reg = 1e-6 * np.eye(m)
    top = np.hstack([Phi + reg, P])
    bot = np.hstack([P.T, np.zeros((d + 1, d + 1))])
    M = np.vstack([top, bot])
    rhs = np.concatenate([errs, np.zeros(d + 1)])
    sol = np.linalg.lstsq(M, rhs, rcond=None)[0]
    return Z, sol[:m], sol[m:]


def eval_rbf_and_grad(Z_pts: np.ndarray, c: np.ndarray, p: np.ndarray, z: np.ndarray) -> tuple[float, np.ndarray]:
    dz = z[None, :] - Z_pts  # (m, 6)
    r = np.linalg.norm(dz, axis=1)
    val = float(np.dot(c, r ** 3) + p[0] + np.dot(p[1:], z))
    grad = np.sum((3.0 * c * r)[:, None] * dz, axis=0) + p[1:]
    return val, grad


def refine_pose_mf_rbf(
    xyz0: np.ndarray,
    eval_lf: Callable[[np.ndarray], float],
    eval_hf: Callable[[np.ndarray], float],
    eval_lf_with_grad: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None,
    max_hf_evals: int = 16,
    delta_init: float = 0.45,
) -> dict:
    """
    March & Willcox (AIAA J. 2012) Trust-Region Multifidelity optimization
    without high-fidelity gradients: m_k(z) = f_low(z) + e_k^RBF(z).
    """
    t0 = time.perf_counter()
    dim = 6
    scale = np.array([1.0, 1.0, 1.0, 0.35, 0.35, 0.35], dtype=np.float64)
    center0 = np.mean(xyz0, axis=0, keepdims=True)
    pts0 = xyz0 - center0

    z_curr = np.zeros(dim, dtype=np.float64)
    lf_curr = eval_lf(xyz0)
    hf_curr = eval_hf(xyz0)
    hf_evals = 1

    Z_hist = [z_curr.copy()]
    err_hist = [hf_curr - lf_curr]
    step0 = 0.25 * delta_init
    for axis in range(dim):
        if hf_evals >= max_hf_evals:
            break
        zp = z_curr.copy()
        zp[axis] += step0 * scale[axis]
        xyz_p = rodrigues_transform(xyz0, zp)
        lf_p = eval_lf(xyz_p)
        hf_p = eval_hf(xyz_p)
        hf_evals += 1
        Z_hist.append(zp)
        err_hist.append(hf_p - lf_p)
        if hf_p < hf_curr:
            z_curr, lf_curr, hf_curr = zp, lf_p, hf_p

    delta = delta_init
    for _ in range(max_hf_evals):
        if hf_evals >= max_hf_evals or delta < 0.04:
            break

        Z_arr = np.vstack(Z_hist)
        e_arr = np.array(err_hist, dtype=np.float64)
        if len(Z_arr) > 14:
            dists = np.linalg.norm((Z_arr - z_curr[None, :]) / scale[None, :], axis=1)
            keep = np.argsort(dists)[:14]
            Z_loc, e_loc = Z_arr[keep], e_arr[keep]
        else:
            Z_loc, e_loc = Z_arr, e_arr

        Z_pts, c_rbf, p_lin = fit_rbf_error_model(Z_loc, e_loc)
        e_rbf_curr, _ = eval_rbf_and_grad(Z_pts, c_rbf, p_lin, z_curr)
        m_curr = lf_curr + e_rbf_curr

        bounds = [(z_curr[k] - delta * scale[k], z_curr[k] + delta * scale[k]) for k in range(dim)]

        if eval_lf_with_grad is not None:
            def surrogate_obj_jac(z_try: np.ndarray) -> tuple[float, np.ndarray]:
                R, dRs = _rodrigues_R_and_dR(z_try[3:6])
                xyz_t = pts0 @ R.T + center0 + z_try[0:3][None, :]
                lf_val, g_xyz = eval_lf_with_grad(xyz_t)
                g_t = np.sum(g_xyz, axis=0)
                g_rot = np.array([
                    float(np.sum(g_xyz * (pts0 @ dRs[k].T)))
                    for k in range(3)
                ], dtype=np.float64)
                g_lf = np.concatenate([g_t, g_rot])
                rbf_val, g_rbf = eval_rbf_and_grad(Z_pts, c_rbf, p_lin, z_try)
                return lf_val + rbf_val, g_lf + g_rbf

            res = minimize(
                surrogate_obj_jac,
                z_curr,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 18, "ftol": 1e-4},
            )
        else:
            def surrogate_obj(z_try: np.ndarray) -> float:
                xyz_t = rodrigues_transform(xyz0, z_try)
                rbf_val, _ = eval_rbf_and_grad(Z_pts, c_rbf, p_lin, z_try)
                return eval_lf(xyz_t) + rbf_val

            res = minimize(
                surrogate_obj,
                z_curr,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 18, "ftol": 1e-4},
            )

        z_trial = res.x
        if np.linalg.norm(z_trial - z_curr) < 1e-4:
            delta *= 0.5
            continue

        xyz_trial = rodrigues_transform(xyz0, z_trial)
        lf_trial = eval_lf(xyz_trial)
        hf_trial = eval_hf(xyz_trial)
        hf_evals += 1

        Z_hist.append(z_trial.copy())
        err_hist.append(hf_trial - lf_trial)

        rbf_trial, _ = eval_rbf_and_grad(Z_pts, c_rbf, p_lin, z_trial)
        m_trial = lf_trial + rbf_trial
        pred_red = m_curr - m_trial
        act_red = hf_curr - hf_trial

        rho = act_red / pred_red if pred_red > 1e-6 else (-1.0 if act_red <= 0 else 1.0)
        if rho > 0.0 and hf_trial < hf_curr:
            z_curr, lf_curr, hf_curr = z_trial, lf_trial, hf_trial
            if rho > 0.75:
                delta = min(1.0, 1.5 * delta)
        else:
            delta *= 0.5

    return {
        "xyz_opt": rodrigues_transform(xyz0, z_curr),
        "hf_opt": float(hf_curr),
        "n_hf_evals": hf_evals,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }
