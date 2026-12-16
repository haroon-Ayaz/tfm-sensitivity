"""a-hat vs a model with censoring, POD curve and a90/95 (MIL-HDBK-1823A style).

Model: y_i = b0 + b1 ln(a_i) + sigma e_i, with y = ln(response / decision threshold), so a
detection is y > 0. Values below the noise floor are left-censored at y_lo, values at saturation
are right-censored at y_hi. Parameters come from a censored (Tobit) maximum likelihood fit.

POD(a) = Phi((b0 + b1 ln a) / sigma).
a90 solves POD = 0.90. a90/95 is the one-sided 95% upper confidence bound on a90, from the
delta method on ln a90 using the inverse observed-information (numerical Hessian) covariance.
This is the conservative size: with 95% confidence POD >= 90% at a90/95.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

Z90 = float(norm.ppf(0.90))
Z95 = float(norm.ppf(0.95))


def _nll(theta, x, y, lo, hi):
    b0, b1, s = theta
    mu = b0 + b1 * x
    cens_lo = y <= lo
    cens_hi = y >= hi
    mid = ~(cens_lo | cens_hi)
    ll = np.empty_like(y)
    ll[cens_lo] = norm.logcdf((lo[cens_lo] - mu[cens_lo]) / s)
    ll[cens_hi] = norm.logsf((hi[cens_hi] - mu[cens_hi]) / s)
    ll[mid] = norm.logpdf((y[mid] - mu[mid]) / s) - np.log(s)
    return -float(ll.sum())


def _hessian(f, theta, steps):
    k = len(theta)
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k); ej = np.zeros(k)
            ei[i] = steps[i]; ej[j] = steps[j]
            H[i, j] = (f(theta + ei + ej) - f(theta + ei - ej)
                       - f(theta - ei + ej) + f(theta - ei - ej)) / (4 * steps[i] * steps[j])
            H[j, i] = H[i, j]
    return H


def fit_ahat(a, y, lo=None, hi=None) -> dict:
    """Censored fit. a: sizes (m); y: log-margins; lo/hi: per-point censoring levels in y units."""
    a = np.asarray(a, float); y = np.asarray(y, float)
    x = np.log(a)
    lo = np.full_like(y, -np.inf) if lo is None else np.asarray(lo, float)
    hi = np.full_like(y, np.inf) if hi is None else np.asarray(hi, float)
    # finite stand-ins so that the unused branch of the likelihood stays finite
    lo_f = np.maximum(lo, y.min() - 50.0)
    hi_f = np.minimum(hi, y.max() + 50.0)
    free = (y > lo_f) & (y < hi_f)
    if free.sum() < 3:
        raise ValueError("too few uncensored points for an a-hat fit")
    X = np.column_stack([np.ones(free.sum()), x[free]])
    beta, *_ = np.linalg.lstsq(X, y[free], rcond=None)
    s0 = float(np.std(y[free] - X @ beta)) or 1e-3
    f = lambda th: _nll(th, x, y, lo_f, hi_f)
    res = minimize(f, x0=np.array([beta[0], beta[1], s0]), method="L-BFGS-B",
                   bounds=[(None, None), (None, None), (1e-6, None)])
    th = res.x
    steps = np.maximum(np.abs(th) * 1e-4, 1e-6)
    H = _hessian(f, th, steps)
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov = np.full((3, 3), np.nan)
    return {"b0": float(th[0]), "b1": float(th[1]), "sigma": float(th[2]), "cov": cov.tolist(),
            "converged": bool(res.success), "n": int(len(y)),
            "n_low_censored": int((y <= lo_f).sum()), "n_high_censored": int((y >= hi_f).sum())}


def pod_curve(fit: dict, a_grid) -> np.ndarray:
    a_grid = np.asarray(a_grid, float)
    return norm.cdf((fit["b0"] + fit["b1"] * np.log(a_grid)) / fit["sigma"])


def a90_95(fit: dict) -> dict:
    """a90 and its one-sided 95% upper confidence bound a90/95 (m)."""
    b0, b1, s = fit["b0"], fit["b1"], fit["sigma"]
    if not b1 > 0:
        return {"a90": float("nan"), "a90_95": float("nan"), "se_ln_a90": float("nan")}
    g = (Z90 * s - b0) / b1
    J = np.array([-1.0 / b1, -g / b1, Z90 / b1])
    cov = np.asarray(fit["cov"], float)
    var = float(J @ cov @ J)
    se = float(np.sqrt(var)) if var >= 0 else float("nan")
    return {"a90": float(np.exp(g)), "a90_95": float(np.exp(g + Z95 * se)), "se_ln_a90": se}


def empirical_pod(a, y, n_bins: int = 8) -> list[dict]:
    """Hit fraction in quantile bins of size, for plotting alongside the model curve."""
    a = np.asarray(a, float); hit = np.asarray(y, float) > 0
    edges = np.quantile(a, np.linspace(0, 1, n_bins + 1))
    out = []
    for lo_e, hi_e in zip(edges[:-1], edges[1:]):
        m = (a >= lo_e) & (a <= hi_e)
        if m.sum() == 0:
            continue
        out.append({"a_mid": float(np.sqrt(lo_e * hi_e)), "n": int(m.sum()),
                    "pod": float(hit[m].mean())})
    return out


def fit_logistic(a, hit) -> dict:
    """Hit/miss fallback: logit P(hit) = c0 + c1 ln a, ML fit, a90 and a90/95 by the delta method.

    Used when the censored a-hat fit is not identifiable (too few uncensored points, non-positive
    slope, or a singular covariance). Same definitions: a90 solves POD = 0.9; a90/95 is the
    one-sided 95% upper bound on ln a90.
    """
    from scipy.special import expit
    x = np.log(np.asarray(a, float)); h = np.asarray(hit, float)
    def nll(th):
        eta = th[0] + th[1] * x
        return -float(np.sum(h * np.log(expit(eta) + 1e-300) + (1 - h) * np.log(1 - expit(eta) + 1e-300)))
    p = np.clip(h.mean(), 1e-3, 1 - 1e-3)
    res = minimize(nll, x0=np.array([np.log(p / (1 - p)), 0.0]), method="BFGS")
    c0, c1 = res.x
    eta = c0 + c1 * x
    w = expit(eta) * (1 - expit(eta))
    info = np.array([[np.sum(w), np.sum(w * x)], [np.sum(w * x), np.sum(w * x * x)]])
    try:
        cov = np.linalg.inv(info)
    except np.linalg.LinAlgError:
        cov = np.full((2, 2), np.nan)
    if not c1 > 0:
        return {"method": "logistic", "a90": float("nan"), "a90_95": float("nan"), "c0": float(c0),
                "c1": float(c1), "converged": bool(res.success), "n": int(len(h))}
    g = (np.log(9.0) - c0) / c1          # logit(0.9) = ln 9
    J = np.array([-1.0 / c1, -g / c1])
    se = float(np.sqrt(max(J @ cov @ J, 0.0)))
    return {"method": "logistic", "a90": float(np.exp(g)), "a90_95": float(np.exp(g + Z95 * se)),
            "se_ln_a90": se, "c0": float(c0), "c1": float(c1), "converged": bool(res.success),
            "n": int(len(h))}


def analyse(a, y, lo, hi, grid=None) -> dict:
    """Summary for a set of cases. Uses the censored a-hat fit when identifiable, else the logistic
    hit/miss fit. The 'method' key records which one produced a90 and a90/95."""
    a = np.asarray(a, float); y = np.asarray(y, float)
    hit = y > 0
    grid = np.geomspace(np.min(a), np.max(a), 60) if grid is None else grid
    try:
        fit = fit_ahat(a, y, lo, hi)
        summary = a90_95(fit)
        ok = (fit["converged"] and fit["b1"] > 0 and np.all(np.isfinite(np.asarray(fit["cov"]))))
        ok = ok and np.isfinite(summary["a90_95"])
    except ValueError:
        fit, ok = {"n": int(len(y))}, False
    if ok:
        out = {**fit, **summary, "method": "a-hat (censored Tobit)",
               "grid_pod": pod_curve(fit, grid).tolist()}
    else:
        lg = fit_logistic(a, hit)
        out = {**fit, **lg, "method": "logistic hit/miss (fallback)",
               "grid_pod": (1.0 / (1.0 + np.exp(-(lg["c0"] + lg["c1"] * np.log(grid))))).tolist()}
    return {**out, "hit_fraction": float(hit.mean()), "grid_a": [float(v) for v in grid],
            "empirical": empirical_pod(a, y)}
