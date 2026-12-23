"""Weight laws and output conventions shared by the two scans."""

import csv

import numpy as np
from scipy.integrate import quad
from scipy.stats import beta, gamma, lognorm, norm


MEAN, CUTOFF = 2 / 7, 0.02
RECOVERY, QUORUM = 0.3, 0.25
STEPS, WINDOW, INITIAL = 150, 30, 8
FAMILIES = ("Beta", "Gamma", "Lognormal", "Normal")


def law(name, p):
    """Distribution before clipping, parameterized by the mean p."""
    if name == "Beta":
        return beta(7 * p, 7 * (1 - p))
    if name == "Gamma":
        return gamma(2, scale=p / 2)
    if name == "Lognormal":
        return lognorm(0.6, scale=p * np.exp(-0.6**2 / 2))
    if name == "Normal":
        return norm(p, 0.15)
    raise ValueError(name)


def moment(dist, order):
    """Tail integration includes the probability mass clipped to 1."""
    return quad(lambda x: order * x ** (order - 1) * dist.sf(x), 0, 1)[0]


def draw(rng, name, p, size):
    if name == "Beta":
        return rng.beta(7 * p, 7 * (1 - p), size=size)
    if name == "Gamma":
        weights = rng.gamma(2, p / 2, size=size)
    elif name == "Lognormal":
        weights = rng.lognormal(np.log(p) - 0.6**2 / 2, 0.6, size=size)
    elif name == "Normal":
        weights = rng.normal(p, 0.15, size=size)
    else:
        raise ValueError(name)
    return np.clip(weights, 0, 1)


def describe(name, p, grid, runs, reference):
    mean, variance = p, 0.0
    if name != "Constant":
        dist = law(name, p)
        mean = moment(dist, 1)
        variance = moment(dist, 2) - mean**2
    return dict(family=name, reference=reference, parameter=p, weight_mean=mean,
                weight_variance=variance, grid_min=grid[0], grid_max=grid[-1],
                grid_step=(grid[-1] - grid[0]) / (len(grid) - 1), grid_points=len(grid),
                runs_per_rate=runs, cutoff=CUTOFF)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
