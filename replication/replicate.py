"""The holdout from the raw files by a second program that shares no code with the first.

    python replication/replicate.py

The program reads the two published files, scales the returns, applies the rule for when an
anomaly may be forecast, estimates the noise with its specific share and the weights of months,
and forms every forecast from 2015 to 2025. It has no filter. Each January forecast conditions one
Gaussian vector of all yearly averages on the past, with the covariance written out. It imports
numpy, pandas and scipy and nothing from src/anomdrift.

The hyperparameters are the one input taken from results/holdout.json, because a search with
dense matrices would take days. They are checked instead. The dense likelihood has to give the
stored likelihood ratio of every January, and for 2015 no parameter of either model may be moved
by two percent without lowering it.

The record of all comparisons is results/replication.json.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import t as student

YEARS = range(2015, 2026)
CANDIDATES = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)


def metadata() -> pd.DataFrame:
    doc = pd.read_csv("data/SignalDoc.csv")
    doc = doc.loc[doc["Cat.Signal"].eq("Predictor")].sort_values("Acronym").reset_index(drop=True)
    group = doc["Cat.Economic"].where(
        doc["Cat.Economic"].ne("other"), "other " + doc.index.astype(str)
    )
    return pd.DataFrame(
        {
            "name": doc["Acronym"],
            "group": group,
            "end": doc["SampleEndYear"].astype(int),
            "published": doc["Year"].astype(int),
        }
    )


def scaled_returns(names) -> pd.DataFrame:
    """Return over the volatility known a month earlier, by month and anomaly, from 1963."""
    raw = pd.read_parquet(
        "data/PredictorPortsFull.parquet", columns=["signalname", "port", "date", "ret"]
    )
    raw = raw[raw["port"].eq("LS") & raw["ret"].notna()]
    raw = raw.assign(month=pd.to_datetime(raw["date"]).dt.to_period("M")).sort_values("month")
    columns = {}
    for name, rows in raw.groupby("signalname"):
        r = rows["ret"].to_numpy(dtype=float)
        # The variance before month k has weight 0.97^(k-24) on the mean square of the first 24
        # months and 0.03 * 0.97^j on the square of the month j + 1 months back.
        later = r[24:]
        age = np.subtract.outer(np.arange(later.size), np.arange(later.size))
        decay = np.where(age > 0, 0.03 * 0.97 ** np.maximum(age - 1, 0), 0.0)
        variance = 0.97 ** np.arange(later.size) * np.mean(r[:24] ** 2) + decay @ later**2
        columns[name] = pd.Series(later / np.sqrt(variance), index=rows["month"].to_numpy()[24:])
    months = pd.period_range("1963-01", "2025-12", freq="M")
    return pd.DataFrame({name: columns[name].reindex(months) for name in names})


class Noise:
    """Student noise with one size per month, estimated from deviations around yearly averages."""

    def __init__(self, y: np.ndarray, year: np.ndarray, group: np.ndarray):
        self.y, self.year = y, year
        self.same = group[:, None] == group[None, :]
        weight, share, settled = np.ones(len(year)), 0.1, False
        while True:
            total, dof = self.moments(weight)
            cov = self.shrink(total / dof, dof, self.same, share)
            size, count, _ = self.sizes(weight, cov, np.arange(y.shape[1]))
            tail = self.tail_index(size, count)
            new = np.where(count > 0, (tail + count) / (tail + size), 1.0)
            new /= new.mean()
            change = np.abs(np.log(new / weight)).max()
            weight = new
            if change >= 0.01:
                continue
            if settled:
                break
            best, settled = self.choose(weight, tail), True
            if best == share:
                break
            share = best
        self.cov, self.weight, self.tail, self.share = cov, weight, tail, share

    def moments(self, weight: np.ndarray, years=None) -> tuple[np.ndarray, np.ndarray]:
        """Summed cross products within years and their degrees of freedom, pair by pair."""
        n = self.y.shape[1]
        total, dof = np.zeros((n, n)), np.zeros((n, n))
        for a in np.unique(self.year) if years is None else years:
            rows = self.year == a
            y, w = self.y[rows], weight[rows]
            seen = np.isfinite(y)
            z = np.where(seen, y, 0.0)
            if seen.all():
                gap = z - w @ z / w.sum()
                total += (gap * w[:, None]).T @ gap
                dof += len(w) - 1
                continue
            s = seen.astype(float)
            number = s.T @ s
            mass = np.einsum("t,ti,tj->ij", w, s, s, optimize=True)
            left = np.einsum("t,ti,tj->ij", w, z, s, optimize=True)
            product = np.einsum("t,ti,tj->ij", w, z, z, optimize=True)
            use = number >= 2
            total[use] += product[use] - left[use] * left.T[use] / mass[use]
            dof[use] += number[use] - 1
        return total, dof

    @staticmethod
    def shrink(cov, dof, same, share) -> np.ndarray:
        sd = np.sqrt(np.diag(cov))
        corr = cov / sd[:, None] / sd
        off = ~np.eye(len(sd), dtype=bool)
        good = off & (dof >= 24)
        target = np.where(same, _average(corr, dof, good & same), _average(corr, dof, good & ~same))
        miss = ((1 - corr[good] ** 2) ** 2 / dof[good]).sum()
        intensity = min(1.0, miss / ((corr[good] - target[good]) ** 2).sum())
        out = np.where(good, corr + intensity * (target - corr), target)
        np.fill_diagonal(out, 1.0)
        value, vector = np.linalg.eigh(out)
        if value.min() < 0.02:
            out = vector @ np.diag(np.clip(value, 0.02, None)) @ vector.T
            out = out / np.sqrt(np.outer(np.diag(out), np.diag(out)))
        out = (1 - share) * out
        np.fill_diagonal(out, 1.0)
        return out * np.outer(sd, sd)

    def sizes(self, weight, cov, columns, years=None):
        """e' C^-1 e of each month, the number of series behind it and log det C."""
        size, count = np.zeros(len(weight)), np.zeros(len(weight))
        volume, known = np.zeros(len(weight)), {}
        for a in np.unique(self.year) if years is None else years:
            rows = np.flatnonzero(self.year == a)
            y, w = self.y[np.ix_(rows, columns)], weight[rows]
            seen = np.isfinite(y)
            enough = seen.sum(axis=0) >= 2
            mass = w @ seen
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = w @ np.where(seen, y, 0.0) / mass
            for k, row in enumerate(rows):
                at = np.flatnonzero(seen[k] & enough)
                if at.size == 0:
                    continue
                key = at.tobytes()
                if key not in known:
                    block = cov[np.ix_(at, at)]
                    known[key] = np.linalg.inv(block), np.linalg.slogdet(block)[1]
                inverse, log_det = known[key]
                e = (y[k, at] - mean[at]) / np.sqrt(1 - w[k] / mass[at])
                size[row], count[row], volume[row] = e @ inverse @ e, at.size, log_det
        return size, count, volume

    @staticmethod
    def density(size, count, tail):
        return (
            gammaln((tail + count) / 2)
            - gammaln(tail / 2)
            - count * math.log(tail) / 2
            - (tail + count) / 2 * np.log1p(size / tail)
        )

    def tail_index(self, size, count) -> float:
        s, c = size[count > 0], count[count > 0]
        found = minimize_scalar(
            lambda u: -self.density(s, c, math.exp(u)).sum(),
            bounds=(math.log(2.1), math.log(1e4)),
            method="bounded",
        )
        return math.exp(found.x)

    def choose(self, weight, tail) -> float:
        """The specific share under which the years left out, in five sets, are most likely."""
        folds = np.array_split(np.unique(self.year), 5)
        parts = [self.moments(weight, fold) for fold in folds]
        score = np.zeros(len(CANDIDATES))
        for k, fold in enumerate(folds):
            total = sum(p[0] for i, p in enumerate(parts) if i != k)
            dof = sum(p[1] for i, p in enumerate(parts) if i != k)
            keep = np.flatnonzero(np.diag(dof) >= 24)
            if keep.size == 0:
                continue
            at = np.ix_(keep, keep)
            with np.errstate(invalid="ignore", divide="ignore"):
                cov = total[at] / dof[at]
            rows = np.isin(self.year, fold)
            for i, share in enumerate(CANDIDATES):
                fitted = self.shrink(cov, dof[at], self.same[at], share)
                size, count, volume = self.sizes(weight, fitted, keep, fold)
                value = self.density(size[rows], count[rows], tail) - volume[rows] / 2
                score[i] += value.sum()
        return CANDIDATES[int(score.argmax())]


def _average(corr, dof, pick) -> float:
    return float((corr[pick] * dof[pick]).sum() / dof[pick].sum()) if pick.any() else 0.0


class Dense:
    """All yearly averages of the past as one Gaussian vector."""

    def __init__(self, y, year, end, published, group, noise: Noise):
        self.noise, self.n = noise, y.shape[1]
        self.same = group[:, None] == group[None, :]
        owner, when, mean, blocks, monthly = [], [], [], [], []
        for a in np.unique(year):
            rows = year == a
            part, w = y[rows], noise.weight[rows]
            seen = np.isfinite(part)
            at = np.flatnonzero(seen.any(axis=0))
            if at.size == 0:
                continue
            precision, score = np.zeros((self.n, self.n)), np.zeros(self.n)
            inverses = {}
            for k in range(len(w)):
                here = np.flatnonzero(seen[k])
                if here.size == 0:
                    continue
                key = here.tobytes()
                if key not in inverses:
                    inverses[key] = np.linalg.inv(noise.cov[np.ix_(here, here)])
                precision[np.ix_(here, here)] += w[k] * inverses[key]
                score[here] += w[k] * inverses[key] @ part[k, here]
            cov = np.linalg.inv(precision[np.ix_(at, at)])
            owner.append(at)
            when.append(np.full(at.size, a))
            mean.append(cov @ score[at])
            blocks.append(cov)
            monthly.append(noise.cov[np.ix_(at, at)] / 12)
        self.owner, self.when = np.concatenate(owner), np.concatenate(when)
        self.mean, self.blocks, self.monthly = np.concatenate(mean), blocks, monthly
        self.late = (self.when > end[self.owner]).astype(int)
        self.late += self.when > published[self.owner]

    def parts(self, h: dict, year: int):
        """Covariance of the averages, and with expected returns of ``year`` after publication."""
        loading = np.array([1.0, 1 - h["haircut_sample"], 1 - h["haircut_published"]])
        v = h["v_common"] + h["v_cluster"] * self.same + h["v_own"] * np.eye(self.n)
        own = loading[self.late]
        fade = np.exp(-h["gamma"] * np.abs(np.subtract.outer(self.when, self.when)))
        cov = (fade * v[np.ix_(self.owner, self.owner)] + h["mu_sd"] ** 2) * np.outer(own, own)
        start = 0
        for block, month in zip(self.blocks, self.monthly, strict=True):
            stop = start + len(block)
            cov[start:stop, start:stop] += block + h["shock"] * month
            start = stop
        ahead = np.exp(-h["gamma"] * (year - self.when)) * v[:, self.owner] + h["mu_sd"] ** 2
        return cov, loading[2] * own * ahead, loading[2] ** 2 * (v + h["mu_sd"] ** 2)

    def likelihood(self, h: dict) -> float:
        factor = cho_factor(self.parts(h, 0)[0], lower=True, overwrite_a=True, check_finite=False)
        fit = cho_solve(factor, self.mean, check_finite=False)
        return -np.log(np.diag(factor[0])).sum() - self.mean @ fit / 2

    def forecast(self, h: dict, year: int):
        """Likelihood, and mean and covariance of h * theta + shock in ``year``."""
        cov, cross, prior = self.parts(h, year)
        factor = cho_factor(cov, lower=True, overwrite_a=True, check_finite=False)
        fit = cho_solve(factor, self.mean, check_finite=False)
        value = -np.log(np.diag(factor[0])).sum() - self.mean @ fit / 2
        spread = prior - cross @ cho_solve(factor, cross.T, check_finite=False)
        return value, cross @ fit, spread + h["shock"] / 12 * self.noise.cov


def main() -> None:
    began = time.time()
    doc = metadata()
    wide = scaled_returns(doc["name"])
    y, year = wide.to_numpy(), wide.index.year.to_numpy()
    end, published = doc["end"].to_numpy(), doc["published"].to_numpy()
    group = doc["group"].to_numpy()
    stored = json.loads(Path("results/holdout.json").read_text())
    paths = json.loads(Path("results/paths.json").read_text())
    terms, errors, ratios, shares, number = [], {"static": [], "drift": []}, {}, {}, {}
    optimum = {}
    for a in YEARS:
        past = year < a
        pick = (published < a) & (np.isfinite(y[past]).sum(axis=0) >= 60)
        number[a] = int(pick.sum())
        known = y[np.ix_(past, pick)]
        noise = Noise(known, year[past], group[pick])
        dense = Dense(known, year[past], end[pick], published[pick], group[pick], noise)
        fits = stored["hyperparameters"][str(a)]
        fits = {"static": fits["static"], "drift": fits["drifting"]}
        found = {name: dense.forecast(h, a) for name, h in fits.items()}
        ratios[a] = 2 * (found["drift"][0] - found["static"][0])
        shares[a] = noise.share
        if a == YEARS[0]:
            optimum = {name: local_optimum(dense, h) for name, h in fits.items()}
        months = y[np.ix_(year == a, pick)]
        ever = np.isfinite(months).any(axis=0)
        outcome = np.nanmean(months[:, ever], axis=0)
        state = {name: (mean.copy(), spread) for name, (_, mean, spread) in found.items()}
        for name, (mean, _) in state.items():
            errors[name].append(float(np.mean((outcome - mean[ever]) ** 2)))
        history = np.nanmean(known, axis=0)
        for month in months:
            at = np.flatnonzero(np.isfinite(month))
            inverse = np.linalg.inv(noise.cov[np.ix_(at, at)])
            move = state["drift"][0][at] - state["static"][0][at]
            miss = month[at] - state["static"][0][at]
            terms.append((a, move @ inverse @ miss, move @ inverse @ move))
            gap = month[at] - history[at]
            weight = (noise.tail + at.size) / (noise.tail + gap @ inverse @ gap)
            for name, (mean, spread) in state.items():
                total = spread[np.ix_(at, at)] + noise.cov[np.ix_(at, at)] / weight
                gain = spread[:, at] @ np.linalg.inv(total)
                state[name] = mean + gain @ (month[at] - mean[at]), spread - gain @ spread[at]
        print(
            a, number[a], noise.share, round(ratios[a], 4), round(time.time() - began), flush=True
        )

    table = pd.DataFrame(terms, columns=["year", "a", "b"])
    scores = pd.read_csv("results/holdout_scores.csv").query("model == 'drift'")
    first = (scores["cross"] * scores["count"]).to_numpy()
    second = (scores["square"] * scores["count"]).to_numpy()
    by_year = table.groupby("year").mean()
    slope = by_year["a"].sum() / by_year["b"].sum()
    statistic = math.sqrt(len(by_year)) * by_year["a"].mean() / by_year["a"].std()
    record = {
        "anomalies": number,
        "specific_share": shares,
        "specific_share_agrees": all(shares[a] == paths[str(a)]["own_share"] for a in YEARS),
        "likelihood_ratio": ratios,
        "largest_gap": {
            "likelihood_ratio": max(
                abs(ratios[a] - paths[str(a)]["likelihood_ratio"]) for a in YEARS
            ),
            "monthly_a": float(np.abs(table["a"] - first).max()),
            "monthly_b": float(np.abs(table["b"] - second).max()),
            "yearly_error": max(
                float(np.abs(np.array(errors[k]) - stored["errors_by_year"][k]).max())
                for k in errors
            ),
        },
        "slope": slope,
        "stored_slope": stored["primary"]["slope"],
        "p_above_zero": float(student.sf(statistic, len(by_year) - 1)),
        "stored_p_above_zero": stored["primary"]["p_above_zero"],
        "yearly_error": {k: float(np.mean(v)) for k, v in errors.items()},
        "stored_yearly_error": {k: stored["yearly_error"][k] for k in errors},
        "optimum_2015": optimum,
    }
    record["agrees"] = bool(
        record["specific_share_agrees"]
        and all(gap < 1e-4 for gap in record["largest_gap"].values())
        and abs(slope - record["stored_slope"]) < 1e-6
        and all(v["no_gain_in_any_direction"] for v in optimum.values())
    )
    Path("results/replication.json").write_text(json.dumps(record, indent=1, default=float) + "\n")
    print(json.dumps(record, indent=1, default=float))
    if not record["agrees"]:
        raise SystemExit("the two programs differ")


def local_optimum(dense: Dense, h: dict) -> dict:
    """Change of the likelihood when one parameter moves by two percent in either direction."""
    here, change = dense.likelihood(h), {}
    moves = {
        "variance of categories": ("v_cluster", "v_common"),
        "variance of anomalies": ("v_own",),
        "rate of drift": ("gamma",),
        "haircut after the sample": ("haircut_sample",),
        "haircut after publication": ("haircut_published",),
        "yearly shock": ("shock",),
    }
    for label, names in moves.items():
        if h[names[0]] == 0.0:
            continue
        for factor in (0.98, 1.02):
            moved = h | {name: h[name] * factor for name in names}
            change[f"{label} x {factor}"] = dense.likelihood(moved) - here
    return {
        "largest_change": float(max(change.values())),
        "no_gain_in_any_direction": bool(all(c < 0.0 for c in change.values())),
    }


if __name__ == "__main__":
    main()
