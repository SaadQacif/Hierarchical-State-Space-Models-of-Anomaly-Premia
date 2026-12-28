"""Panels drawn from the model at the dimensions of the real one."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from anomdrift.model import Hyper, prior_covariance
from anomdrift.panel import Panel


@dataclass(frozen=True)
class Design:
    """Everything about the panel that is known without looking at a return."""

    start: np.ndarray
    sample_end: np.ndarray
    published: np.ndarray
    cluster: np.ndarray
    first_year: int
    last_year: int

    @classmethod
    def from_metadata(cls, table, first_year: int = 1963, last_year: int = 2025) -> Design:
        return cls(
            np.maximum(table["sample_start"].to_numpy(), first_year),
            table["sample_end"].to_numpy(),
            table["published"].to_numpy(),
            np.asarray(table["cluster"]),
            first_year,
            last_year,
        )

    @property
    def n(self) -> int:
        return self.start.size


def block_noise(cluster: np.ndarray, within: float, across: float) -> np.ndarray:
    same = cluster[:, None] == cluster[None, :]
    out = np.where(same, within, across).astype(float)
    np.fill_diagonal(out, 1.0)
    return out


def draw(
    design: Design,
    hyper: Hyper,
    mu: float,
    noise: np.ndarray,
    rng: np.random.Generator,
    tail: float | None = None,
    common: bool = True,
) -> tuple[Panel, np.ndarray]:
    """A panel and the yearly expected returns behind it.

    ``tail`` is the degrees of freedom of a multivariate Student noise with covariance ``noise``,
    whose common scale makes whole months calm or turbulent; None gives Gaussian noise. With
    ``common`` false every anomaly has its own scale each month.
    """
    years = np.arange(design.first_year, design.last_year + 1)
    n = design.n
    root_v = _root(prior_covariance(hyper, design.cluster))
    u = np.empty((years.size, n))
    u[0] = root_v @ rng.standard_normal(n)
    for a in range(1, years.size):
        shock = root_v @ rng.standard_normal(n)
        u[a] = hyper.phi * u[a - 1] + np.sqrt(1.0 - hyper.phi**2) * shock
    theta = mu + u
    months = 12 * years.size
    e = rng.standard_normal((months, n)) @ np.linalg.cholesky(noise).T
    if tail is not None:
        if tail <= 2:
            raise ValueError("the noise needs a finite variance")
        e *= np.sqrt((tail - 2.0) / rng.chisquare(tail, (months, 1 if common else n)))
    year = np.repeat(years, 12)
    panel = Panel(np.zeros((months, n)), year, design.sample_end, design.published, design.cluster)
    y = hyper.loading[panel.stage()] * np.repeat(theta, 12, axis=0) + e
    y[year[:, None] < design.start[None, :]] = np.nan
    return Panel(y, year, design.sample_end, design.published, design.cluster), theta


def _root(v: np.ndarray) -> np.ndarray:
    """A square root that also works when some variances are zero."""
    values, vectors = np.linalg.eigh(v)
    return vectors * np.sqrt(np.maximum(values, 0.0))
