"""Data-generating processes for the simulation study, most of which the model does not contain.

Each process starts from the same centre: a common mean of 0.15 monthly Sharpe units, category and
market-wide standard deviations of 0.05, individual ones of 0.07, haircuts of 0.26 and 0.58, and
noise correlated 0.5 within and 0.05 across categories. A process changes one thing at a time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from anomdrift.panel import Panel
from anomdrift.simulate import Design

MU, SD_COMMON, SD_OWN = 0.15, 0.05, 0.07
HAIRCUTS = (0.26, 0.58)
ACROSS, WITHIN = 0.05, 0.5
HURDLE = 1.96


@dataclass(frozen=True)
class Process:
    """What generates a panel. Defaults describe constant expected returns and calm noise."""

    note: str
    half_life: float = np.inf
    drift: bool = False  # whether expected returns move for a reason other than the two haircuts
    mu: float = MU
    sd_common: float = SD_COMMON  # of the market-wide and of the category deviations
    sd_own: float = SD_OWN
    haircuts: tuple[float, float] = HAIRCUTS
    sizes: str = "calm"  # calm, turbulent, persistent or own: how large months are
    own_half_lives: tuple[float, ...] = ()
    breaks: float = 0.0  # share of categories and of anomalies with one break
    regimes: bool = False
    moving_correlation: bool = False
    missing: str = ""  # random or informative
    selected: bool = False
    gradual: bool = False


PROCESSES = {
    "constant": Process("constant expected returns"),
    "drift50": Process("half-life of 50 years", 50.0, True),
    "drift20": Process("half-life of 20 years", 20.0, True),
    "drift7": Process("half-life of 7 years", 7.0, True),
    "breaks": Process("one break for 40 percent of series", breaks=0.4, drift=True),
    "regimes": Process("common premium switches between two levels", regimes=True, drift=True),
    "common_shocks": Process("independent turbulent months", sizes="turbulent"),
    "own_tails": Process("heavy tails by anomaly", sizes="own"),
    "correlation": Process("correlation switches between two levels", moving_correlation=True),
    "volatility": Process("persistent volatility", sizes="persistent"),
    "volatility_drift20": Process(
        "persistent volatility, half-life 20", 20.0, True, sizes="persistent"
    ),
    "missing": Process("months missing at random", missing="random"),
    "missing_informative": Process("worst months unreported", missing="informative"),
    "selection": Process(
        "published because t exceeds 1.96", mu=0.05, haircuts=(0.0, 0.0), selected=True
    ),
    "gradual": Process("decline spread over ten years", haircuts=(0.0, 0.58), gradual=True),
    "weak": Process("little dispersion, half-life 20", 20.0, True, sd_common=0.02, sd_own=0.02),
    "mixed_rates": Process(
        "half never drift, the rest at 20 or 5 years",
        20.0,
        True,
        own_half_lives=(np.inf, np.inf, 20.0, 5.0),
    ),
}


def _path(sd: float, rate: np.ndarray, years: int, rng: np.random.Generator) -> np.ndarray:
    """Stationary first-order paths, one column per rate."""
    phi = np.exp(-rate)
    shock = rng.standard_normal((years, rate.size))
    out = np.empty((years, rate.size))
    out[0] = shock[0]
    for a in range(1, years):
        out[a] = phi * out[a - 1] + np.sqrt(1.0 - phi**2) * shock[a]
    return sd * out


def _break(path: np.ndarray, sd: float, share: float, rng: np.random.Generator) -> np.ndarray:
    """Replace a share of the columns by a fresh draw from a random year on."""
    years, n = path.shape
    when = rng.integers(5, years, n)
    after = np.arange(years)[:, None] >= when
    return np.where(after & (rng.random(n) < share), sd * rng.standard_normal(n), path)


def _switch(length: int, stay: float, rng: np.random.Generator) -> np.ndarray:
    """A symmetric two-state chain, started from its stationary law."""
    flips = rng.random(length) > stay
    flips[0] = rng.random() < 0.5
    return np.cumsum(flips) % 2


def _sizes(kind: str, months: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Standard deviation of each month relative to its long-run value, mean square one."""
    if kind == "calm":
        return np.ones((months, 1))
    if kind in ("turbulent", "own"):
        return np.sqrt(3.0 / rng.chisquare(5, (months, n if kind == "own" else 1)))
    if kind == "persistent":
        return np.exp(_path(0.45, np.array([-np.log(0.95)]), months, rng) - 0.45**2)
    raise ValueError(f"unknown kind of month sizes {kind!r}")


def generate(process: Process, design: Design, rng: np.random.Generator) -> Panel:
    years = np.arange(design.first_year, design.last_year + 1)
    n, months = design.n, 12 * years.size
    year = np.repeat(years, 12)
    names, group = np.unique(design.cluster, return_inverse=True)

    rate = np.log(2.0) / process.half_life
    market = _path(process.sd_common, np.full(1, rate), years.size, rng)
    category = _path(process.sd_common, np.full(names.size, rate), years.size, rng)
    own_rate = np.full(n, rate)
    if process.own_half_lives:
        own_rate = np.log(2.0) / rng.permutation(np.resize(process.own_half_lives, n))
    own = _path(process.sd_own, own_rate, years.size, rng)
    if process.breaks:
        category = _break(category, process.sd_common, process.breaks, rng)
        own = _break(own, process.sd_own, process.breaks, rng)
    level = np.full((years.size, 1), process.mu)
    if process.regimes:
        level = process.mu * (0.5 + _switch(years.size, 0.9, rng)[:, None])

    stage = (year[:, None] > design.sample_end).astype(int) + (year[:, None] > design.published)
    loading = np.array([1.0, 1.0 - process.haircuts[0], 1.0 - process.haircuts[1]])[stage]
    if process.gradual:
        since = np.clip((year[:, None] - design.published) / 10.0, 0.0, 1.0)
        loading = 1.0 - process.haircuts[1] * since

    # Noise with one factor for the market, one for each category and an individual part.
    across = np.full((months, 1), ACROSS)
    if process.moving_correlation:
        across = np.where(_switch(months, 0.95, rng)[:, None] == 1, 0.35, ACROSS)
    shared = np.sqrt(across) * rng.standard_normal((months, 1))
    shared = shared + np.sqrt(WITHIN - across) * rng.standard_normal((months, names.size))[:, group]
    alone = np.sqrt(1.0 - WITHIN) * rng.standard_normal((months, n))
    size = _sizes(process.sizes, months, n, rng)
    listed = year[:, None] >= design.start

    if process.selected:
        inside = listed & (stage == 0)
        count = inside.sum(axis=0)
        base = np.repeat(level + market + category[:, group], 12, axis=0) + size * shared
        pending = np.arange(n)
        for _ in range(100_000):
            y = base[:, pending] + np.repeat(own[:, pending], 12, axis=0)
            y += np.broadcast_to(size, alone.shape)[:, pending] * alone[:, pending]
            mean = np.sum(y * inside[:, pending], axis=0) / count[pending]
            pending = pending[mean * np.sqrt(count[pending]) <= HURDLE]
            if pending.size == 0:
                break
            own[:, pending] = _path(process.sd_own, own_rate[pending], years.size, rng)
            alone[:, pending] = np.sqrt(1.0 - WITHIN) * rng.standard_normal((months, pending.size))
        else:
            raise RuntimeError("some anomalies never passed the hurdle")

    theta = np.repeat(level + market + category[:, group] + own, 12, axis=0)
    noise = size * (shared + alone)
    y = np.where(listed, loading * theta + noise, np.nan)
    if process.missing:
        gappy = rng.random(n) < 0.3
        hidden = rng.random((months, n)) < 0.1
        if process.missing == "informative":
            hidden = noise < np.quantile(noise, 0.05, axis=0)
        y[hidden & gappy] = np.nan
    return Panel(y, year, design.sample_end, design.published, design.cluster)
