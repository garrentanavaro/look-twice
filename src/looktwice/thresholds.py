from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import precision_recall_curve

BADGES = ("authentic", "uncertain", "manipulated")


def probs_to_logits(prob, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def apply_platt(logits, a: float = 1.0, b: float = 0.0) -> np.ndarray:
    z = np.clip(float(a) * np.asarray(logits, dtype=float) + float(b), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_platt(y_true, logits, balanced: bool = False) -> dict:
    y = np.asarray(y_true, dtype=float)
    z = np.asarray(logits, dtype=float)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return {"a": 1.0, "b": 0.0, "nll_before": float("nan"), "nll_after": float("nan")}
    if balanced:
        pos = float(y.mean())
        w = np.where(y > 0.5, 0.5 / pos, 0.5 / (1.0 - pos))
    else:
        w = np.ones_like(y)

    def nll(params):
        p = np.clip(apply_platt(z, params[0], params[1]), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(w * (y * np.log(p) + (1.0 - y) * np.log(1.0 - p))))

    nll_before = nll((1.0, 0.0))
    res = minimize(nll, [1.0, 0.0], bounds=[(0.1, 10.0), (-5.0, 5.0)], method="L-BFGS-B")
    a, b = float(res.x[0]), float(res.x[1])
    return {"a": a, "b": b, "nll_before": nll_before, "nll_after": float(res.fun)}


def best_f1_threshold(y_true, prob) -> float:
    y_true, prob = np.asarray(y_true).astype(int), np.asarray(prob, dtype=float)
    if len(np.unique(y_true)) < 2:
        return 0.5
    precision, recall, thr = precision_recall_curve(y_true, prob)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    i = int(np.nanargmax(f1))
    return float((thr[i - 1] + thr[i]) / 2) if i > 0 else float(thr[i])


def select_band(y_true, prob, t: float, target_acc: float = 0.95, max_width: float = 0.4,
                step: float = 0.01, min_lo: float = 0.05, max_hi: float = 0.95) -> dict:
    y_true, prob = np.asarray(y_true).astype(int), np.asarray(prob, dtype=float)
    min_side = min(10, max(1, int(0.05 * len(y_true))))
    lo_floor = max(min_lo, t - max_width)
    hi_ceil = min(max_hi, t + max_width)

    lo, lo_ok, best_lo_acc = lo_floor, False, -1.0
    for c in np.arange(t, lo_floor - 1e-9, -step):
        c = float(max(lo_floor, c))
        m = prob < c
        if m.sum() >= min_side:
            side_acc = float((y_true[m] == 0).mean())
            if side_acc > best_lo_acc:
                best_lo_acc, lo = side_acc, c
            if side_acc >= target_acc:
                lo, lo_ok = c, True
                break

    hi, hi_ok, best_hi_acc = hi_ceil, False, -1.0
    for c in np.arange(t, hi_ceil + 1e-9, step):
        c = float(min(hi_ceil, c))
        m = prob >= c
        if m.sum() >= min_side:
            side_acc = float((y_true[m] == 1).mean())
            if side_acc > best_hi_acc:
                best_hi_acc, hi = side_acc, c
            if side_acc >= target_acc:
                hi, hi_ok = c, True
                break

    if lo > hi:
        lo = hi = float(np.clip(t, min_lo, max_hi))
    confident = (prob < lo) | (prob >= hi)
    coverage = float(confident.mean()) if len(prob) else 0.0
    acc = float(((prob[confident] >= hi).astype(int) == y_true[confident]).mean()) if confident.any() else float("nan")
    return {
        "t": float(t), "lo": float(lo), "hi": float(hi),
        "width": round(float(hi - lo) / 2.0, 4),
        "coverage": coverage, "confident_acc": acc,
        "target_acc": target_acc, "reached": bool(lo_ok and hi_ok and confident.any() and acc >= target_acc),
    }


def choose_thresholds(y_true, prob, target_acc: float = 0.95, max_width: float = 0.4,
                      logits=None, calibrate: bool = False, balanced: bool = False) -> dict:
    cal = {"a": 1.0, "b": 0.0, "nll_before": float("nan"), "nll_after": float("nan")}
    p = np.asarray(prob, dtype=float)
    if calibrate:
        z = probs_to_logits(p) if logits is None else np.asarray(logits, dtype=float)
        cal = fit_platt(y_true, z, balanced=balanced)
        p = apply_platt(z, cal["a"], cal["b"])
    res = select_band(y_true, p, best_f1_threshold(y_true, p), target_acc, max_width)
    res["calib_a"] = cal["a"]
    res["calib_b"] = cal["b"]
    return res


def badge(prob, lo: float, hi: float) -> np.ndarray:
    prob = np.asarray(prob, dtype=float)
    return np.where(prob >= hi, "manipulated", np.where(prob < lo, "authentic", "uncertain"))
