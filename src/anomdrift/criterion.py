"""The marginal density of the past as a function of the hyperparameters, with its exact gradient.

Within a calendar year expected returns are constant, so for a given noise covariance the months
of a year enter through one average with one covariance, whatever pattern of months is missing
(docs/theory.md, Section 1). The averages are computed once. Each evaluation is then a filter with
one step per year, and the gradient comes from one backward pass over the same steps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg.blas import dgemm, dsymm, dsymv, dsyrk, dtrsm
from scipy.linalg.lapack import dpotrf, dpotri

from anomdrift.model import LOG_2PI, Hyper, prior_covariance
from anomdrift.panel import Panel

PARAMETERS = ("v_common", "v_cluster", "v_own", "gamma", "haircut_sample", "haircut_published")


@dataclass(frozen=True)
class Year:
    """One year of returns: an average with noise covariance ``cov`` over the series present."""

    year: int
    present: np.ndarray
    stage: np.ndarray
    mean: np.ndarray
    cov: np.ndarray


def compress(panel: Panel, noise: np.ndarray) -> list[Year]:
    """Reduce each year to its precision-weighted average.

    With S_t the series seen in month t, the average has precision J = sum_t w_t C[S_t]^-1,
    padded with zeros, and value J^-1 sum_t w_t C[S_t]^-1 y_t.
    """
    stage = panel.stage()
    out = []
    for year in np.unique(panel.year):
        rows = np.flatnonzero(panel.year == year)
        seen = ~np.isnan(panel.y[rows])
        present = np.flatnonzero(seen.any(axis=0))
        if present.size == 0:
            continue
        weight = panel.weight[rows]
        patterns, member = np.unique(seen, axis=0, return_inverse=True)
        member = member.ravel()
        if len(patterns) == 1:
            cov = noise[np.ix_(present, present)] / weight.sum()
            mean = weight @ panel.y[np.ix_(rows, present)] / weight.sum()
        else:
            place = np.full(panel.n, -1)
            place[present] = np.arange(present.size)
            precision, score = np.zeros((present.size,) * 2), np.zeros(present.size)
            for k, pattern in enumerate(patterns):
                index = np.flatnonzero(pattern)
                if index.size == 0:
                    continue
                months = member == k
                inverse = _inverse(noise[np.ix_(index, index)])
                at = place[index]
                precision[np.ix_(at, at)] += weight[months].sum() * inverse
                score[at] += inverse @ (weight[months] @ panel.y[np.ix_(rows[months], index)])
            cov = _inverse(precision)
            mean = cov @ score
        out.append(Year(int(year), present, stage[rows[0], present], mean, cov))
    return out


class StaticCriterion:
    """The same criterion at gamma = 0, where all years share one vector of expected returns.

    The data then enter through a precision matrix and a vector per pair of stages, summed over
    years, so an evaluation costs a few matrix products and not one filter step per year.
    """

    def __init__(self, years: list[Year], cluster: np.ndarray) -> None:
        n = cluster.size
        self.cluster = cluster
        self.same = cluster[:, None] == cluster[None, :]
        self.precision = np.zeros((3, 3, n, n))
        self.score = np.zeros((3, n))
        self.constant = 0.0
        for block in years:
            chol = np.linalg.cholesky(block.cov)
            inverse = _inverse(block.cov)
            weighted = inverse @ block.mean
            self.constant -= 0.5 * (block.mean @ weighted + block.mean.size * LOG_2PI)
            self.constant -= np.log(np.diag(chol)).sum()
            for j in np.unique(block.stage):
                a = block.stage == j
                self.score[j, block.present[a]] += weighted[a]
                for k in np.unique(block.stage):
                    b = block.stage == k
                    at = np.ix_(block.present[a], block.present[b])
                    self.precision[j, k][at] += inverse[np.ix_(a, b)]

    def value_and_gradient(self, hyper: Hyper) -> tuple[float, dict[str, float]]:
        if hyper.gamma != 0.0:
            raise ValueError("the static criterion needs gamma = 0")
        h, n = hyper.loading, self.cluster.size
        omega = prior_covariance(hyper, self.cluster) + hyper.mu_sd**2
        a = np.einsum("j,k,jkmn->mn", h, h, self.precision, optimize=True)
        b = h @ self.score
        matrix = np.eye(n) + a @ omega
        solved = np.linalg.solve(matrix, np.column_stack([b, a]))
        r, big = solved[:, 0], solved[:, 1:]
        total = self.constant - 0.5 * np.linalg.slogdet(matrix)[1] + 0.5 * b @ (omega @ r)
        d_v = 0.5 * (np.outer(r, r) - big)
        mean = omega @ r
        second = omega - omega @ big @ omega + np.outer(mean, mean)
        d_loading = self.score @ mean
        d_loading -= np.einsum("k,jkmn,nm->j", h, self.precision, second, optimize=True)
        return float(total), {
            "v_common": float(d_v.sum()),
            "v_cluster": float(d_v[self.same].sum()),
            "v_own": float(np.trace(d_v)),
            "haircut_sample": float(-d_loading[1]),
            "haircut_published": float(-d_loading[2]),
        }


def _state_index(present: np.ndarray) -> slice | np.ndarray:
    """Position of the anomalies in the state; a slice, which avoids copies, where they adjoin."""
    if present[-1] - present[0] + 1 == present.size:
        return slice(int(present[0]) + 1, int(present[-1]) + 2)
    return 1 + present


def _inverse(matrix: np.ndarray) -> np.ndarray:
    chol, info = dpotrf(matrix, lower=1)
    if info != 0:
        raise np.linalg.LinAlgError("the matrix is not positive definite")
    out = dpotri(chol, lower=1)[0]
    return np.tril(out) + np.tril(out, -1).T


def _full(lower: np.ndarray) -> np.ndarray:
    """A symmetric matrix from its lower triangle."""
    return np.tril(lower) + np.tril(lower, -1).T


def value(hyper: Hyper, years: list[Year], cluster: np.ndarray) -> float:
    return _forward(hyper, years, cluster)


def value_and_gradient(
    hyper: Hyper, years: list[Year], cluster: np.ndarray
) -> tuple[float, dict[str, float]]:
    """The criterion and its derivatives, the one in gamma from the right when gamma is zero.

    The backward pass is the score of Koopman and Shephard (1992). With r and N the smoothing
    recursions of de Jong (1989), (r r' - N) / 2 is the derivative in the covariance of the
    predicted state and r the derivative in its mean.
    """
    n, gamma = cluster.size, hyper.gamma
    v = np.asfortranarray(prior_covariance(hyper, cluster))
    mean = np.zeros(n + 1)
    cov = np.zeros((n + 1, n + 1), order="F")
    cov[0, 0] = hyper.mu_sd**2
    cov[1:, 1:] = v
    total, tape = 0.0, []
    for k, block in enumerate(years):
        at, m = _state_index(block.present), block.present.size
        h = hyper.loading[block.stage]
        cross = np.asfortranarray(h[:, None] * (cov[0] + cov[at]))  # H P
        chol, info = dpotrf((cross[:, [0]] + cross[:, at]) * h + block.cov, lower=1)
        if info != 0:
            raise np.linalg.LinAlgError("the predictive covariance is not positive definite")
        inverse = dpotri(chol, lower=1)[0]
        error = block.mean - h * (mean[0] + mean[at])
        solved = dsymv(1.0, inverse, error, lower=1)
        gain = dsymm(1.0, inverse, cross, lower=1)  # S^-1 H P
        total -= 0.5 * (error @ solved + m * LOG_2PI) + np.log(np.diag(chol)).sum()
        mean = mean + cross.T @ solved
        cov = dgemm(-1.0, cross, gain, beta=1.0, c=cov, trans_a=1, overwrite_c=k > 0)
        gap = years[k + 1].year - block.year if k + 1 < len(years) else 0
        tape.append((inverse, solved, gain, mean, cov, gap))
        if gap and gamma > 0:
            step, fresh = hyper.transition(gap)
            mean = np.append(mean[0], step * mean[1:])
            scale = np.append(1.0, np.full(n, step))
            cov = step**2 * cov
            cov[0] = tape[-1][4][0] * scale
            cov[:, 0] = cov[0]
            cov[1:, 1:] += fresh * v
        elif gap:
            cov = cov.copy(order="F")

    # With r and N of the state just after a block, going from the last block to the first.
    r, big = np.zeros(n + 1), np.zeros((n + 1, n + 1), order="F")
    d_v, d_gamma, d_loading = np.zeros((n, n), order="F"), 0.0, np.zeros(3)
    for block, (inverse, solved, gain, mean, cov, gap) in zip(years[::-1], tape[::-1], strict=True):
        if gap:
            # Undo the time step: r and N belong to the predicted state of the next block. The
            # derivative in its covariance is (r r' - N) / 2.
            step, fresh = hyper.transition(gap)
            step_slope, fresh_slope = hyper.transition_slope(gap)
            r_own, own = r[1:], cov[1:, 1:]
            carried = r_own @ own @ r_own - np.einsum("ij,ij->", big[1:, 1:], own)
            added = r_own @ v @ r_own - np.einsum("ij,ij->", big[1:, 1:], v)
            edges = r_own @ mean[1:] + (r[0] * r_own - big[0, 1:]) @ cov[0, 1:]
            d_gamma += step_slope * (edges + step * carried) + 0.5 * fresh_slope * added
            if gamma > 0:
                d_v += (0.5 * fresh) * (np.multiply.outer(r_own, r_own) - big[1:, 1:])
                edge = big[0] * step
                edge[0] = big[0, 0]
                r[1:] *= step
                big *= step**2
                big[0], big[:, 0] = edge, edge
        at, m = _state_index(block.present), block.present.size
        h = hyper.loading[block.stage]
        through = dgemm(1.0, gain, big)
        u = solved - gain @ r
        # Derivative in each loading: smoothed disturbance times smoothed state.
        smoothed = mean + cov @ r
        moved = gain[:, 0] + np.diagonal(gain[:, at]) - through @ cov[:, 0]
        moved -= np.einsum("ij,ji->i", through, cov[:, at])
        d_loading += np.bincount(block.stage, u * (smoothed[0] + smoothed[at]) - moved, minlength=3)
        middle = dgemm(1.0, through, gain, beta=1.0, c=_full(inverse), trans_b=1, overwrite_c=1)
        middle *= h[:, None] * h
        across = h[:, None] * through
        r[0] += h @ u
        r[at] += h * u
        edge = across.sum(axis=0)
        inside = middle.sum(axis=0)
        big[0] -= edge
        big[:, 0] -= edge
        big[at] -= across
        big[:, at] -= across.T
        big[0, 0] += inside.sum()
        big[0, at] += inside
        big[at, 0] += inside
        if isinstance(at, slice):
            big[at, at] += middle
        else:
            big[np.ix_(at, at)] += middle
    d_v += 0.5 * (np.outer(r, r) - big)[1:, 1:]
    same = cluster[:, None] == cluster[None, :]
    gradient = {
        "v_common": float(d_v.sum()),
        "v_cluster": float(d_v[same].sum()),
        "v_own": float(np.trace(d_v)),
        "gamma": float(d_gamma),
        "haircut_sample": float(-d_loading[1]),
        "haircut_published": float(-d_loading[2]),
    }
    return total, gradient


def _forward(hyper: Hyper, years: list[Year], cluster: np.ndarray) -> float:
    n = cluster.size
    v = prior_covariance(hyper, cluster)
    mean = np.zeros(n + 1)
    cov = np.zeros((n + 1, n + 1), order="F")
    cov[0, 0] = hyper.mu_sd**2
    cov[1:, 1:] = v
    total, previous = 0.0, None
    for block in years:
        if previous is not None and hyper.gamma > 0:
            step, fresh = hyper.transition(block.year - previous)
            mean[1:] *= step
            cov[0, 1:] *= step
            cov[1:, 0] *= step
            cov[1:, 1:] *= step**2
            cov[1:, 1:] += fresh * v
        previous = block.year
        at = _state_index(block.present)
        h = hyper.loading[block.stage]
        cross = np.asfortranarray(h[:, None] * (cov[0] + cov[at]))
        chol, info = dpotrf((cross[:, [0]] + cross[:, at]) * h + block.cov, lower=1)
        if info != 0:
            raise np.linalg.LinAlgError("the predictive covariance is not positive definite")
        half = dtrsm(1.0, chol, cross, lower=1)
        z = dtrsm(1.0, chol, block.mean - h * (mean[0] + mean[at]), lower=1).ravel()
        total -= 0.5 * (z @ z + z.size * LOG_2PI) + np.log(np.diag(chol)).sum()
        mean = mean + half.T @ z
        cov = _full(cov - dsyrk(1.0, half, trans=1, lower=1))
    return float(total)
