"""Noise covariance, estimated without using any model of expected returns.

Deviations from the average of a calendar year do not depend on expected returns when those are
constant within the year, so their covariance is unbiased for C whatever the drift is. Every
method that is compared receives this one estimate.
"""

from __future__ import annotations

import numpy as np

from anomdrift.panel import Panel, blocks


def pooled_covariance(panel: Panel) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise within-year covariance and its degrees of freedom."""
    n = panel.n
    total, dof = np.zeros((n, n)), np.zeros((n, n))
    for block in blocks(panel, scatter=True):
        if block.months < 2 or block.present.size == 0:
            continue
        index = np.ix_(block.present, block.present)
        total[index] += block.scatter.T @ block.scatter
        dof[index] += block.months - 1
    with np.errstate(invalid="ignore"):
        cov = total / dof
    return cov, dof


def noise_covariance(panel: Panel, floor: float = 0.02) -> np.ndarray:
    """Shrink pairwise correlations towards one value within and one value across clusters.

    The intensity is the Schaefer-Strimmer plug-in: the summed sampling variance of the
    correlations over their summed squared distance from the target. Pairs that never overlap
    take the target. Eigenvalues are floored so that the result is usable for conditioning.
    """
    cov, dof = pooled_covariance(panel)
    sd = np.sqrt(np.diag(cov))
    if not np.all(np.isfinite(sd)) or np.any(sd <= 0):
        raise ValueError("every anomaly needs at least two months in some year")
    corr = cov / np.outer(sd, sd)
    n = panel.n
    known = (dof >= 24) & ~np.eye(n, dtype=bool)
    same = panel.cluster[:, None] == panel.cluster[None, :]
    target = np.zeros((n, n))
    for group in (same, ~same):
        pick = group & known
        target[group] = np.average(corr[pick], weights=dof[pick]) if pick.any() else 0.0
    spread = np.sum((corr[known] - target[known]) ** 2)
    error = np.sum((1.0 - corr[known] ** 2) ** 2 / dof[known])
    weight = 1.0 if spread <= 0 else float(np.clip(error / spread, 0.0, 1.0))
    out = target.copy()
    out[known] = weight * target[known] + (1.0 - weight) * corr[known]
    np.fill_diagonal(out, 1.0)
    values, vectors = np.linalg.eigh(out)
    if values[0] < floor:
        out = (vectors * np.maximum(values, floor)) @ vectors.T
        scale = np.sqrt(np.diag(out))
        out /= np.outer(scale, scale)
    return out * np.outer(sd, sd)
