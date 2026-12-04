# per10m_fit.py: fit Normal, Student-t, skew-normal and skew-t to ln F at every 10 m from 100 to 950 m.
#
# Run from the repository folder:
#     caffeinate -i nohup python per10m_fit.py > per10m.log 2>&1 &
#
# Closing the laptop pauses the run; it continues when you open it again.
# If the run is stopped completely, start the same command again: the data step and every
# finished fit are saved in fits/per10m/ and skipped; only fits that were running start over.
#
# Each depth: all profiles, flux F_5_12 averaged within +-5 m, predictors SST, Chl-a, SST x Chl-a
# (as step 3), 4 chains x (1000 warm-up + 1000 sampling) with the warm-up saved for trace plots.
# Figures: run per10m_plots.py at any time; it uses whatever fits are finished.

import json
import logging
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("CMDSTAN", str(Path(sys.prefix) / "bin" / "cmdstan"))
import cmdstanpy
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp

PROJ = Path(".")
OUT = PROJ / "fits/per10m"
PARQUET = PROJ / "cleaned_data_alldepths.parquet"
DATA = OUT / "data_bins10.parquet"

DEPTHS = list(range(100, 951, 10))
N_WORKERS = 4          # depths fitted at the same time, each with 4 chains: 16 cores
WARMUP, SAMPLES = 1000, 1000
MODELS = {   # name: (Stan file, shape parameters)
    "normal": ("model/perdepth_lognormal_v3_1103.stan", []),
    "studentt": ("model/perdepth_studentt_v1.stan", ["nu"]),
    "skewnormal": ("model/perdepth_skewnormal_v1.stan", ["alpha"]),
    "skewt": ("model/perdepth_skewt_v1.stan", ["a", "b"]),
}
PCT = [0.1, 1, 5, 25, 50, 75, 95, 99, 99.9]


def say(*args):
    print(time.strftime("%d.%m %H:%M"), *args, flush=True)


# ---- data: one row per profile and 10 m depth ----------------------------------------------------
def make_data():
    """Stream through the parquet file in batches and average sPOC and lPOC within +-5 m."""
    import pyarrow.parquet as pq
    needed = ["cycle_uid", "pres", "zoo_excluded", "spoc_mmol_m3", "lpoc_mmol_m3", "sst_day", "chl_day"]
    parts = []
    for i, batch in enumerate(pq.ParquetFile(PARQUET).iter_batches(batch_size=4_000_000, columns=needed)):
        d = batch.to_pandas()
        d["depth"] = np.round(d["pres"] / 10) * 10
        d = d[(d["depth"] >= 100) & (d["depth"] <= 950)]
        d["lpoc_zoo0"] = d["lpoc_mmol_m3"].where(d["zoo_excluded"] == 0)   # lPOC only where zoo_excluded = 0
        parts.append(d.groupby(["cycle_uid", "depth"]).agg(
            spoc_sum=("spoc_mmol_m3", "sum"), spoc_n=("spoc_mmol_m3", "count"),
            lpoc_sum=("lpoc_zoo0", "sum"), lpoc_n=("lpoc_zoo0", "count"),
            sst=("sst_day", "first"), chl=("chl_day", "first")))
        say(f"data: batch {i + 1} read")
    # a profile can be split over two batches: add up the sums and counts again
    d = pd.concat(parts).groupby(level=[0, 1]).agg(
        spoc_sum=("spoc_sum", "sum"), spoc_n=("spoc_n", "sum"), lpoc_sum=("lpoc_sum", "sum"),
        lpoc_n=("lpoc_n", "sum"), sst=("sst", "first"), chl=("chl", "first")).reset_index()
    d["F"] = 5 * d["spoc_sum"] / d["spoc_n"] + 12 * d["lpoc_sum"] / d["lpoc_n"]   # F_5_12, mmol C m-2 d-1
    d = d[(d["F"] > 0) & (d["chl"] > 0) & d["sst"].notna()]
    d[["cycle_uid", "depth", "F", "sst", "chl"]].to_parquet(DATA, index=False)

    # check against cleaned_data.csv (+-10 dbar windows) at 100, 200, 500 and 900 m
    old = pd.read_csv(PROJ / "cleaned_data.csv")
    both = d.merge(old, on=["cycle_uid", "depth"])
    say(f"data: {len(d)} rows, {d['cycle_uid'].nunique()} profiles; check against cleaned_data.csv "
        f"({len(both)} rows): median flux ratio new/old = {(both['F'] / both['F_5_12']).median():.2f}")


def depth_data(depth):
    d = pd.read_parquet(DATA, filters=[("depth", "==", depth)])
    t = np.log(d["sst"].values + 2)
    c = np.log(d["chl"].values)
    t, c = (t - t.mean()) / t.std(), (c - c.mean()) / c.std()
    x = np.column_stack([np.ones(len(d)), t, c, t * c])   # intercept, T, C, T x C (as step 3)
    y = np.log(d["F"].values)                              # ln F, mmol C m-2 d-1 (as step 3)
    return x, y


# ---- densities and random draws, same parametrizations as the Stan files ------------------------
def log_density(name, y, mu, sigma, s):
    if name == "normal":
        return stats.norm.logpdf(y, mu, sigma)
    if name == "studentt":
        return stats.t.logpdf(y, s["nu"], mu, sigma)
    if name == "skewnormal":
        return stats.skewnorm.logpdf(y, s["alpha"], mu, sigma)
    return stats.jf_skew_t.logpdf(y, s["a"], s["b"], mu, sigma)


def random_draws(name, mu, sigma, s, rng):
    if name == "normal":
        return stats.norm.rvs(mu, sigma, random_state=rng)
    if name == "studentt":
        return stats.t.rvs(s["nu"], mu, sigma, random_state=rng)
    if name == "skewnormal":
        return stats.skewnorm.rvs(s["alpha"], mu, sigma, random_state=rng)
    return stats.jf_skew_t.rvs(s["a"], s["b"], mu, sigma, random_state=rng)


# ---- one depth: the four models in turn -------------------------------------------------------
def fit_depth(depth):
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
    x, y = depth_data(depth)
    rng = np.random.default_rng(depth)
    for name, (stan_file, shape) in MODELS.items():
        out = OUT / f"{depth}m_{name}.npz"
        if out.exists():
            continue
        try:
            start = time.time()
            # starting values: the Normal fit at this depth (or the mean and spread of ln F), plus jitter
            normal_file = OUT / f"{depth}m_normal.npz"
            if normal_file.exists():
                n = np.load(normal_file)
                b0, g0 = n["post_beta"].mean(axis=0), n["post_gamma"].mean(axis=0)
            else:
                b0, g0 = np.r_[y.mean(), 0, 0, 0], np.r_[np.log(y.std()), 0, 0, 0]
            first_shape = {"nu": 5.0, "alpha": 1.0, "a": 3.0, "b": 3.0}
            inits = []
            for chain in range(4):
                init = {"beta": b0 + 0.02 * rng.standard_normal(4), "gamma": g0 + 0.02 * rng.standard_normal(4)}
                for v in shape:
                    init[v] = first_shape[v] * (1 + 0.1 * rng.standard_normal())
                inits.append(init)

            model = cmdstanpy.CmdStanModel(stan_file=stan_file)
            fit = model.sample(data=dict(N=len(y), p=4, y=y, x=x), inits=inits, chains=4, parallel_chains=4,
                               seed=depth, iter_warmup=WARMUP, iter_sampling=SAMPLES, save_warmup=True,
                               adapt_delta=0.9, show_progress=False)

            # all iterations incl. warm-up, per chain: (iterations, chains, columns)
            names = list(fit.column_names)
            keep = ["lp__", "divergent__", "treedepth__", "stepsize__"] + \
                   [c for c in names if c.startswith(("beta[", "gamma["))] + shape
            chains = fit.draws(inc_warmup=True)[:, :, [names.index(c) for c in keep]].astype(np.float32)

            # pooled post-warm-up draws
            post = {v: fit.stan_variable(v) for v in ["beta", "gamma"] + shape}
            summary = fit.summary()
            summary = summary[summary.index.str.startswith(("beta", "gamma", "nu", "alpha", "a", "b", "lp__"))]
            summary = summary[~summary.index.str.startswith("accept")]
            summary.to_csv(OUT / f"{depth}m_{name}_summary.csv")

            # WAIC from 200 posterior draws
            use = np.linspace(0, len(post["beta"]) - 1, 200).astype(int)
            lp = np.array([log_density(name, y, x @ post["beta"][i], np.exp(x @ post["gamma"][i]),
                                       {v: post[v][i] for v in shape}) for i in use])
            lppd = logsumexp(lp, axis=0) - np.log(len(use))
            p_waic = lp.var(axis=0, ddof=1)
            elpd = lppd - p_waic
            del lp

            # posterior predictive: 100 simulated data sets -> model / observed percentiles
            # and the model's flux distribution (average density over 3000 random profiles) on a grid
            grid = np.linspace(np.percentile(y, 0.01) - 1, np.percentile(y, 99.99) + 1, 200)
            rows = rng.choice(len(y), size=min(3000, len(y)), replace=False)
            use = np.linspace(0, len(post["beta"]) - 1, 100).astype(int)
            ratios, densities = [], []
            obs_pct = np.percentile(y, PCT)
            for i in use:
                mu, sigma = x @ post["beta"][i], np.exp(x @ post["gamma"][i])
                s = {v: post[v][i] for v in shape}
                y_rep = random_draws(name, mu, sigma, s, rng)
                ratios.append(np.exp(np.percentile(y_rep, PCT) - obs_pct))
                densities.append(np.exp(log_density(name, grid[:, None], mu[rows][None, :], sigma[rows][None, :], s)).mean(axis=1))

            np.savez(out, chains=chains, chain_columns=np.array(keep), warmup=WARMUP,
                     **{f"post_{v}": post[v] for v in post},
                     elpd_pointwise=elpd.astype(np.float32), waic=elpd.sum(), p_waic=p_waic.sum(),
                     waic_se=np.sqrt(len(elpd)) * elpd.std(), n_rows=len(y),
                     pct=np.array(PCT), pct_ratios=np.array(ratios), grid=grid, densities=np.array(densities))

            divergent = int(chains[WARMUP:, :, keep.index("divergent__")].sum())
            say(f"{depth} m, {name}: {(time.time() - start) / 60:.1f} min | {len(y)} rows | "
                f"max R-hat {summary['R_hat'].max():.3f} | min ESS {summary['ESS_bulk'].min():.0f} | "
                f"divergent {divergent} | WAIC {elpd.sum():.0f}")
        except Exception as error:
            say(f"{depth} m, {name}: FAILED: {error}")
    return depth


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if not DATA.exists():
        say("data: building data_bins10.parquet from", PARQUET)
        make_data()
    for stan_file, _ in MODELS.values():   # compile once, before the workers start
        cmdstanpy.CmdStanModel(stan_file=stan_file)

    todo = [z for z in DEPTHS if not all((OUT / f"{z}m_{m}.npz").exists() for m in MODELS)]
    say(f"{len(DEPTHS) - len(todo)} depths done, {len(todo)} to do, {N_WORKERS} at a time")
    with Pool(N_WORKERS) as pool:
        for depth in pool.imap_unordered(fit_depth, todo):
            done = sum(all((OUT / f"{z}m_{m}.npz").exists() for m in MODELS) for z in DEPTHS)
            say(f"--- {depth} m finished; {done} of {len(DEPTHS)} depths complete")
    say("all done. Figures: python per10m_plots.py")
