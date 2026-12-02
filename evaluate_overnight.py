# evaluate_overnight.py: compare the overnight fits. Run after run_overnight.py, or paste into a notebook.
#  1. held-out score: mean log predictive density per profile on the unseen floats (higher is better, week 8)
#  2. tail check: model / observed percentiles per depth, generated as in step 4

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp

PROJ = Path(".")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
clean = pd.read_csv(PROJ / "cleaned_data.csv")
y_all = np.log(clean["F_5_12"].values * 12.011)
standardize = lambda a: (a - a.mean()) / a.std()
T = standardize(np.log(clean["sst_day"].values + 2))
C = standardize(np.log(clean["chl_day"].values))
Z = standardize(np.log(clean["depth"].values))
x_all = np.column_stack([np.ones(len(y_all)), T, C, Z, T * C, T * Z, C * Z])
is_test = np.load(PROJ / "fits/overnight_test_mask.npy")
depth = clean["depth"].values


def log_density(name, d, i, y, mu, sigma):
    """ln p(y) for posterior draw i. Parametrizations match the Stan files."""
    if name == "normal":
        return stats.norm.logpdf(y, mu, sigma)
    if name == "studentt":
        return stats.t.logpdf(y, d["nu"][i], mu, sigma)
    if name == "skewnormal":
        return stats.skewnorm.logpdf(y, d["alpha"][i], mu, sigma)
    return stats.jf_skew_t.logpdf(y, d["a"][i], d["b"][i], mu, sigma)


def draw(name, d, mu, sigma, rng):
    """One simulated ln F per row, with posterior mean parameters (as in step 4)."""
    if name == "normal":
        return stats.norm.rvs(mu, sigma, random_state=rng)
    if name == "studentt":
        return stats.t.rvs(d["nu"].mean(), mu, sigma, random_state=rng)
    if name == "skewnormal":
        return stats.skewnorm.rvs(d["alpha"].mean(), mu, sigma, random_state=rng)
    return stats.jf_skew_t.rvs(d["a"].mean(), d["b"].mean(), mu, sigma, random_state=rng)


# 1. Held-out floats: average over 200 posterior draws per test profile, then mean over profiles
x_test, y_test = x_all[is_test], y_all[is_test]
scores = {}
for name in ["normal", "studentt", "skewnormal", "skewt"]:
    f = PROJ / f"fits/draws_alldepth_{name}_train.npz"
    if not f.exists():
        continue
    d = np.load(f)
    use = np.linspace(0, len(d["beta"]) - 1, 200).astype(int)
    lp = np.array([log_density(name, d, i, y_test, x_test @ d["beta"][i], np.exp(x_test @ d["gamma"][i])) for i in use])
    pointwise = logsumexp(lp, axis=0) - np.log(len(use))
    scores[name] = {"mean log density per profile": pointwise.mean(),
                    "SE": pointwise.std() / np.sqrt(len(pointwise)),
                    "total over test set": pointwise.sum()}
scores = pd.DataFrame(scores).T
if len(scores):
    scores["difference to best (total)"] = scores["total over test set"] - scores["total over test set"].max()
print("Held-out floats:\n", scores.round(3), "\n")

# 2. Tails, all rows
pct = [0.1, 1, 50, 99, 99.9]
rows = []
for name in ["normal", "studentt", "skewnormal", "skewt"]:
    f = PROJ / (f"fits/draws_alldepth_{name}_all.npz" if name != "normal" else "fits/draws_pooled.npz")
    if not f.exists():
        continue
    d = np.load(f)
    mu, sigma = x_all @ d["beta"].mean(axis=0), np.exp(x_all @ d["gamma"].mean(axis=0))
    y_model = draw(name, d, mu, sigma, np.random.default_rng(4))
    for z in [100, 200, 500, 900]:
        m = depth == z
        ratio = np.exp(np.percentile(y_model[m], pct) - np.percentile(y_all[m], pct))
        rows.append({"model": name, "depth": z, **{f"P{p}": r for p, r in zip(pct, ratio)}})
print("Model / observed percentiles (1 = perfect):\n", pd.DataFrame(rows).set_index(["depth", "model"]).sort_index().round(2))
