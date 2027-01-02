"""What the yearly t test can lose when forecasts react to their own record.

    python scripts/adaptive_size.py

Calculations for Section 9 of docs/theory.md. The first is the sharp worst case of Proposition 15
over every way in which the scale of a year may depend on the years before it, by dynamic
programming, and the same with the scales held within a factor of their start. The second is the
size of the test when yearly means differ from zero and only add up to zero. The third measures
the reaction in the frozen model. It takes the returns up to December 2014 as given, holds the
parameters and the noise of January 2015, and draws the years from 2015 to 2025 from the
predictive law of the static model, so that the static forecast is right and both forecasts keep
learning. Of the holdout only the stored yearly terms are read. All of this was added after the
holdout run. The output is results/adaptive_size.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.stats import norm
from scipy.stats import t as student

from anomdrift.criterion import compress
from anomdrift.data import build, fetch, read_returns
from anomdrift.inference import group_inference
from anomdrift.metadata import signal_doc
from anomdrift.model import Filter, Hyper
from anomdrift.noise import estimate_noise

YEARS, LEVEL = 11, 0.025
RATIOS = (1.1, 1.2, 1.5)
PATHS, BATCH, SEED = 100_000, 5_000, 20270102
# A normal law in 400 points of equal probability, for expectations of functions with kinks.
NODE = norm.ppf((np.arange(400) + 0.5) / 400)
MASS = np.full(400, 1.0 / 400)


def rejects_from(critical: float, years: int = YEARS) -> float:
    """The t statistic exceeds ``critical`` iff S / sqrt(V) exceeds this, see free_game."""
    return critical * np.sqrt(years / (years - 1 + critical**2))


def worst_case(critical: float, ratio: float, years: int = YEARS, points: int = 201) -> float:
    """Largest probability of exceeding ``critical`` over predictable scales in [1 / ratio, ratio].

    The known scales are all one. With S the sum and V the sum of squares of the terms so far, the
    value of the game depends on S / sqrt(V) and V, and is found backwards from the last year.
    """
    limit = rejects_from(critical, years)
    u = np.linspace(-np.sqrt(years), np.sqrt(years), points)
    v = np.linspace(-7.0, np.log(years * ratio**2 * 8.0), points)
    grid_u, grid_v = np.meshgrid(u, v, indexing="ij")
    square = np.exp(grid_v)
    total = grid_u * np.sqrt(square)
    scales = np.unique(np.geomspace(1.0 / ratio, ratio, 5))
    value = np.max([_last_step(total, square, s, limit) for s in scales], axis=0)
    for _ in range(years - 2):
        best = np.zeros_like(value)
        for s in scales:
            new = square[..., None] + (s * NODE) ** 2
            at = (total[..., None] + s * NODE) / np.sqrt(new)
            np.maximum(best, _read(value, u, v, at, new) @ MASS, out=best)
        value = best
    first = np.maximum(NODE**2, np.exp(v[0]))
    return float(_read(value, u, v, np.sign(NODE), first) @ MASS)


def free_game(critical: float, years: int = YEARS, points: int = 801, choices: int = 41):
    """The same without any limit on the scales, where only S / sqrt(V) matters.

    Returns the worst case, the grid of ratios and, for each number of years left, the scale that
    attains it, in units of sqrt(V).
    """
    limit = rejects_from(critical, years)
    u = np.linspace(-np.sqrt(years), np.sqrt(years), points)
    scales = np.append(0.0, np.geomspace(0.02, 200.0, choices))
    policy = []
    value = (u >= limit).astype(float)
    for left in range(1, years):
        every = [value]
        for s in scales[1:]:
            if left == 1:
                every.append(_last_step(u, np.ones(points), s, limit))
            else:
                at = (u[:, None] + s * NODE) / np.sqrt(1.0 + (s * NODE) ** 2)
                every.append(np.interp(at.ravel(), u, value).reshape(at.shape) @ MASS)
        table = np.array(every)
        policy.append(scales[np.argmax(table, axis=0)])
        value = table.max(axis=0)
    return float(0.5 * (np.interp(1.0, u, value) + np.interp(-1.0, u, value))), u, policy


def robust_critical(level: float, years: int = YEARS) -> float:
    """Critical value with a worst case of ``level`` under free predictable scales."""
    return float(brentq(lambda c: free_game(c, years)[0] - level, 2.0, 6.0, xtol=1e-3))


def _last_step(total: np.ndarray, square: np.ndarray, scale: float, limit: float) -> np.ndarray:
    """Probability that one more normal term leads to a rejection."""
    # (S + x)^2 >= c^2 (V + x^2) and S + x > 0, a quadratic in x with lead 1 - c^2 < 0.
    lead = limit**2 - 1.0
    inside = total**2 - lead * (limit**2 * square - total**2)
    root = np.sqrt(np.maximum(inside, 0.0))
    low, high = (total - root) / lead, (total + root) / lead
    low = np.maximum(low, -total)
    chance = norm.cdf(high / scale) - norm.cdf(low / scale)
    return np.where((inside > 0.0) & (high > low), chance, 0.0)


def _read(value, u, v, at, square) -> np.ndarray:
    """Bilinear interpolation of ``value`` at the ratio ``at`` and the logarithm of ``square``."""
    i = np.clip((at - u[0]) / (u[1] - u[0]), 0, u.size - 1.000001)
    j = np.clip((np.log(square) - v[0]) / (v[1] - v[0]), 0, v.size - 1.000001)
    i, j = np.broadcast_arrays(i, j)
    p, q = i.astype(int), j.astype(int)
    f, g = i - p, j - q
    return (
        value[p, q] * (1 - f) * (1 - g)
        + value[p + 1, q] * f * (1 - g)
        + value[p, q + 1] * (1 - f) * g
        + value[p + 1, q + 1] * f * g
    )


def one_model(hyper: Hyper, known, noise, size: int):
    """The state in January 2015 and, for each later year, all matrices of the filter.

    With parameters, noise and the set of anomalies held, they do not depend on returns.
    """
    filt = Filter(hyper, known.cluster, noise.cov)
    history = compress(known, noise.cov)
    for k, past in enumerate(history):
        filt.condition(past.present, past.stage, past.mean, past.total(hyper))
        filt.next_year((history[k + 1].year if k + 1 < len(history) else 2015) - past.year)
    every, stage = np.arange(size), np.full(size, 2)
    start, steps = filt.state.mean.copy(), []
    shock, month = hyper.shock_covariance(noise.cov), noise.typical * noise.cov
    for _ in range(YEARS):
        centre_cov = filt.predict(every, stage)[1]
        spread = centre_cov + shock
        gains, level = [], spread
        for _ in range(12):
            gain = np.linalg.solve(level + month, level).T
            gains.append(gain)
            level = level - gain @ level
        # The gain of the yearly average for the state (mu, u), and the move to January.
        before = filt.state.cov
        h = filt.loading[2]
        cross = h * (before[:, [0]] + before[:, 1:])
        gain = np.linalg.solve(spread + month / 12.0, cross.T).T
        filt.condition(every, stage, np.zeros(size), shock + month / 12.0)
        filt.next_year()
        steps.append((spread, gains, gain))
    decay = hyper.transition(1)[0] if hyper.gamma > 0 else 1.0
    return start, steps, filt.loading[2], decay


def simulate(paths: int) -> dict:
    """Yearly terms of the slope when the static model is true from 2015 on."""
    panel = build(read_returns(fetch(), 2014), signal_doc(), 2014).panel
    stored = json.loads(Path("results/holdout.json").read_text())["hyperparameters"]["2015"]
    known = panel.known_at(2015)
    noise = estimate_noise(known)
    known = known.weighted(noise.weight)
    n = known.n
    models = {k: one_model(Hyper(**stored[k]), known, noise, n) for k in ("static", "drifting")}
    month_root = np.linalg.cholesky(noise.typical * noise.cov)
    precision = np.linalg.inv(noise.cov)
    rng = np.random.default_rng(SEED)
    found = {k: [] for k in ("registered", "january", "scale", "square")}
    for _ in range(paths // BATCH):
        state = {k: np.tile(m[0], (BATCH, 1)) for k, m in models.items()}
        terms = {k: np.empty((BATCH, YEARS)) for k in found}
        for g in range(YEARS):
            centre = {k: m[2] * (state[k][:, [0]] + state[k][:, 1:]) for k, m in models.items()}
            first = dict(centre)
            spread = models["static"][1][g][0]
            level = first["static"] + rng.standard_normal((BATCH, n)) @ np.linalg.cholesky(spread).T
            total, cross, square = np.zeros((BATCH, n)), np.zeros(BATCH), np.zeros(BATCH)
            for t in range(12):
                y = level + rng.standard_normal((BATCH, n)) @ month_root.T
                move = (centre["drifting"] - centre["static"]) @ precision
                cross += np.sum(move * (y - centre["static"]), axis=1)
                square += np.sum(move * (centre["drifting"] - centre["static"]), axis=1)
                total += y
                for k, m in models.items():
                    centre[k] = centre[k] + (y - centre[k]) @ m[1][g][1][t].T
            average = total / 12.0
            move = (first["drifting"] - first["static"]) @ precision
            terms["registered"][:, g] = cross / 12.0
            terms["square"][:, g] = square / 12.0
            terms["january"][:, g] = np.sum(move * (average - first["static"]), axis=1)
            ahead = spread + noise.typical * noise.cov / 12.0
            terms["scale"][:, g] = np.sqrt(np.sum((move @ ahead) * move, axis=1))
            for k, m in models.items():
                state[k] = state[k] + (average - first[k]) @ m[1][g][2].T
                state[k][:, 1:] *= m[3]
        for k, v in terms.items():
            found[k].append(v)
    return {k: np.vstack(v) for k, v in found.items()}


def t_statistic(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1) / x.std(axis=1, ddof=1) * np.sqrt(x.shape[1])


def rate(hit: np.ndarray) -> dict:
    p = float(hit.mean())
    return {"rate": p, "error": float(np.sqrt(p * (1.0 - p) / hit.size))}


def centred_years(scale: np.ndarray, critical: float, starts: int = 12) -> dict:
    """Largest size of the test over yearly means that are not zero but add up to zero.

    The terms are normal with the given scales. The search runs over the means with common random
    numbers, and a fresh sample judges the best ones.
    """
    rng = np.random.default_rng(SEED)
    scale = scale / scale.max()
    z = rng.standard_normal((20_000, scale.size)) * scale

    def loss(free: np.ndarray, draws: np.ndarray = z) -> float:
        mean = free - free.mean()
        return -float(np.mean(t_statistic(draws + mean) > critical))

    best, lowest = np.zeros(scale.size), loss(np.zeros(scale.size))
    for _ in range(starts):
        at = rng.standard_normal(scale.size) * scale * rng.choice([0.1, 0.3, 1.0])
        found = minimize(loss, at, method="Powell", options={"maxiter": 3})
        if found.fun < lowest:
            best, lowest = found.x - found.x.mean(), float(found.fun)
    fresh = rng.standard_normal((400_000, scale.size)) * scale
    return {"size": -loss(best, fresh), "at zero": -loss(0.0 * best, fresh), "mean": list(best)}


def kept(a: np.ndarray, b: np.ndarray, critical: float) -> list[list[float]]:
    """Slopes at which the t statistic of a - slope * b lies within the critical value."""
    level = 1.0 - 2.0 * float(student.sf(critical, a.size - 1))
    found = group_inference(a, b, np.arange(a.size), level)
    return [list(pair) for pair in found.confidence.intervals]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=int, default=PATHS)
    args = parser.parse_args()
    parts = json.loads(Path("results/revision_parts.json").read_text())["holdout"]["months"]
    january = json.loads(Path("results/january_terms.json").read_text())
    terms = {
        "registered": [np.array(parts[k]).reshape(YEARS, 12).mean(axis=1) for k in "ab"],
        "january": [np.array(january[k]) for k in "ab"],
    }
    limits = {"nominal": float(student.isf(LEVEL, YEARS - 1))}
    limits |= {k: float(t_statistic(a[None])[0]) for k, (a, _) in terms.items()}
    robust = robust_critical(LEVEL)
    out: dict = {"statistic": limits, "robust critical value": robust}
    out["p"] = {k: float(student.sf(c, YEARS - 1)) for k, c in limits.items()}
    out["worst case"] = {"any": {k: free_game(c)[0] for k, c in limits.items()}}
    out["robust set"] = {k: kept(a, b, robust) for k, (a, b) in terms.items()}
    print(json.dumps(out, indent=1), flush=True)
    for ratio in RATIOS:
        out["worst case"][str(ratio)] = {k: worst_case(c, ratio) for k, c in limits.items()}
    scale = np.sqrt(terms["registered"][1])
    uneven = np.append(np.full(YEARS - 1, 1.0), 3.0)
    out["means that add up to zero"] = {
        name: {k: centred_years(s, limits[k]) for k in ("nominal", "registered")}
        for name, s in (("equal", 0 * scale + 1), ("holdout", scale), ("one of three", uneven))
    }
    print(json.dumps({k: out[k] for k in list(out)[3:]}, indent=1), flush=True)
    drawn = simulate(args.paths)
    ratio = drawn["scale"] / np.median(drawn["scale"], axis=0)
    out["simulated"] = {
        "paths": args.paths,
        "slope": float(drawn["registered"].sum() / drawn["square"].sum()),
        "sd of log scale": list(np.std(np.log(ratio), axis=0)),
        "range of scale": list(np.quantile(ratio[:, -1], [0.001, 0.999])),
        "correlation": [
            float(np.corrcoef(x, y)[0, 1])
            for x, y in zip(drawn["registered"].T, drawn["january"].T, strict=True)
        ],
    }
    for name in ("registered", "january"):
        value = t_statistic(drawn[name])
        out["simulated"][name] = {k: rate(value > limits[k]) for k in ("nominal", name)}
    Path("results/adaptive_size.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["simulated"], indent=1))


if __name__ == "__main__":
    main()
