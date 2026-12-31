"""Variance components for sums of simple structure-specific kernels."""

import numpy as np


def delta(x):
    return np.equal.outer(x, x).astype(float)


def expdist(g, sigma):
    diag = np.diag(g)[:, None]
    d = np.maximum(0.0, diag + diag.T - 2 * g)
    return np.exp(-0.5 * d / (sigma * sigma))


def matrices(grams, n):
    """Retain terms with positive variance on the fitting rows."""
    mats = {k: v * 1.0 for k, v in grams.items() if np.diag(v[:n, :n]).mean() > 1e-10}
    mats["noise"] = np.eye(len(next(iter(grams.values()))))
    return mats


def posterior(grams, y, coef):
    """Refit the linear solve using published hyperparameters."""
    n = len(y)
    mats = matrices(grams, n)
    if set(mats) != set(coef):
        raise ValueError("Kernel basis differs from the calibrated version")
    k = sum(mats[key] * value for key, value in coef.items())
    return k[n:, :n] @ np.linalg.solve(k[:n, :n], y)


def estimate(grams, y, reg):
    """Optional training replay using training-set marginal likelihood only."""
    from scipy.linalg import cho_factor, cho_solve
    from scipy.optimize import minimize

    n = len(y)
    y = y / max(y.std(), 1e-8)
    mats = matrices(grams, n)
    a = np.array(list(mats.values()))
    den = a[:, :n, :n].diagonal(axis1=1, axis2=2).mean(axis=1)
    x = np.ascontiguousarray((a / den[:, None, None])[:, :n, :n].reshape(len(mats), -1))
    center = np.full(len(mats), np.log(0.01 / len(mats)))
    center[-1] = np.log(0.002)
    eye = np.eye(n)

    def loss(theta):
        coeff = np.exp(theta)
        fact = cho_factor((coeff @ x).reshape(n, n), lower=True, check_finite=False)
        alpha = cho_solve(fact, y, check_finite=False)
        objective = np.log(np.diag(fact[0])).sum() + 0.5 * y @ alpha
        dk = cho_solve(fact, eye, check_finite=False) - np.outer(alpha, alpha)
        gradient = 0.5 * coeff * (x @ dk.ravel())
        diff = theta - center
        return objective + 0.5 * reg * diff @ diff, gradient + reg * diff

    result = minimize(
        loss,
        center,
        jac=True,
        method="L-BFGS-B",
        bounds=[(-19, 8)] * len(mats),
        options={"maxiter": 65, "ftol": 1e-9},
    )
    if not np.isfinite(result.fun):
        raise ValueError("Nonfinite objective")
    return dict(zip(mats, (np.exp(result.x) / den).tolist()))
