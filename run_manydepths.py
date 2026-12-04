# run_manydepths.py: Normal and skew-t for the many-depths data (cleaned_data_alldepths.parquet).
#
# Run from the repository folder:
#     caffeinate -i nohup python run_manydepths.py > manydepths.log 2>&1 &
#
# You can close the laptop at any time: the run pauses and continues when you open it again.
# If the run is stopped completely (restart, crash, pkill), start the same command again: every
# finished step is saved in fits/ and skipped, only the step that was running starts over.
#
# Steps:  0 data   -> fits/many_data.npz
#         1 Normal, all rows          -> fits/draws_many_normal_all.npz
#         2 skew-t, all rows          -> fits/draws_many_skewt_all.npz
#         3 Normal, without held-out floats -> fits/draws_many_normal_train.npz
#         4 skew-t, without held-out floats -> fits/draws_many_skewt_train.npz
#         5 comparison                -> manydepths_results.csv and the end of this log

import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CMDSTAN", str(Path(sys.prefix) / "bin" / "cmdstan"))
import cmdstanpy
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp

cmdstanpy.utils.get_logger().setLevel(logging.ERROR)
PROJ = Path(".")
(PROJ / "fits").mkdir(exist_ok=True)

# ---- settings -------------------------------------------------------------------------------
PARQUET = PROJ / "cleaned_data_alldepths.parquet"
N_PROFILES = 3000     # random profiles, all their depths are kept
DEPTH_STEP = 10       # one value every 10 m: the mean of the flux within +-5 m of 100, 110, ..., 950 m
ITER = 500            # warm-up and sampling iterations per chain; enough with good starting values
# ---------------------------------------------------------------------------------------------


def say(*args):
    print(time.strftime("%H:%M"), *args, flush=True)


def pick(columns, candidates, what):
    for c in candidates:
        if c in columns:
            return c
    raise SystemExit(f"Could not find the {what} column. Columns in the file: {columns}\n"
                     f"Add its name to the list for {what} in pick(...) and start again.")


# ---- step 0: data ---------------------------------------------------------------------------
data_file = PROJ / "fits/many_data.npz"
if not data_file.exists():
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SystemExit("pyarrow is missing. Run:  conda install -c conda-forge pyarrow  and start again.")

    columns = pq.read_schema(PARQUET).names
    say("columns in the parquet file:", columns)
    c_id = pick(columns, ["cycle_uid", "profile", "profile_id", "cycle"], "profile id")
    c_depth = pick(columns, ["depth", "depth_m", "pres", "pres_used", "pressure"], "depth")
    c_flux = pick(columns, ["F_5_12", "F", "flux", "poc_flux", "total_poc_flux_mmol_m2_d"], "flux")
    c_sst = pick(columns, ["sst_day", "sst"], "SST")
    c_chl = pick(columns, ["chl_day", "chl", "chla"], "Chl-a")
    say(f"using: id={c_id}, depth={c_depth}, flux={c_flux}, sst={c_sst}, chl={c_chl}")

    ids = pq.read_table(PARQUET, columns=[c_id]).column(c_id).unique().to_pylist()
    rng = np.random.default_rng(0)
    chosen = list(rng.choice(ids, size=min(N_PROFILES, len(ids)), replace=False))
    say(f"{len(ids)} profiles in the file, {len(chosen)} chosen at random")

    d = pd.read_parquet(PARQUET, columns=[c_id, c_depth, c_flux, c_sst, c_chl], filters=[(c_id, "in", chosen)])
    d.columns = ["cycle_uid", "depth", "F", "sst", "chl"]
    say(f"{len(d)} rows read; depth from {d['depth'].min()} to {d['depth'].max()}")

    d = d[(d["chl"] > 0) & d["sst"].notna() & d["F"].notna()]
    # average the flux within +-DEPTH_STEP/2 of each target depth (as the +-10 dbar windows of cleaned_data.csv)
    d["depth_round"] = np.round(d["depth"] / DEPTH_STEP) * DEPTH_STEP
    d = d.groupby(["cycle_uid", "depth_round"], as_index=False).agg(F=("F", "mean"), sst=("sst", "first"), chl=("chl", "first"))
    d = d[(d["F"] > 0) & (d["depth_round"] >= 100)]
    say(f"{len(d)} rows after averaging over {DEPTH_STEP} m and removing empty values, "
        f"{d['depth_round'].nunique()} depths, {d['cycle_uid'].nunique()} profiles")

    # Check against the four-depth data used so far (same profiles, same depths)
    old = pd.read_csv(PROJ / "cleaned_data.csv")
    both = d.merge(old, left_on=["cycle_uid", "depth_round"], right_on=["cycle_uid", "depth"], suffixes=("", "_old"))
    if len(both):
        ratio = (both["F"] / both["F_5_12"]).median()
        say(f"check: {len(both)} rows also in cleaned_data.csv, median flux ratio new/old = {ratio:.2f} (1 = same definition)")

    standardize = lambda a: (a - a.mean()) / a.std()
    T = standardize(np.log(d["sst"].values + 2))
    C = standardize(np.log(d["chl"].values))
    Z = standardize(np.log(d["depth_round"].values))
    x = np.column_stack([np.ones(len(d)), T, C, Z, T * C, T * Z, C * Z])
    y = np.log(d["F"].values * 12.011)   # mg C m-2 d-1, as in step 4
    floats = d["cycle_uid"].astype(str).str.split("_").str[0].values
    test_floats = rng.choice(np.unique(floats), size=max(1, len(np.unique(floats)) // 10), replace=False)
    np.savez(data_file, x=x, y=y, depth=d["depth_round"].values, floats=floats, is_test=np.isin(floats, test_floats))
    say("step 0 done: data saved")

data = np.load(data_file, allow_pickle=True)
x_all, y_all, depth, floats, is_test = data["x"], data["y"], data["depth"], data["floats"], data["is_test"]
say(f"data: {len(y_all)} rows, {is_test.sum()} held out")

# ---- steps 1-4: fits ------------------------------------------------------------------------
MODELS = {"normal": ("model/perdepth_lognormal_v3_1103.stan", []),
          "skewt": ("model/alldepth_skewt_v1.stan", ["a", "b"])}
RUNS = [("normal", "all"), ("skewt", "all"), ("normal", "train"), ("skewt", "train")]
rng = np.random.default_rng(1)


def inits_for(name, subset):
    """Starting values per chain: from the finished fit of the same model, else from the Normal, plus jitter."""
    same = PROJ / f"fits/draws_many_{name}_all.npz"
    normal = PROJ / "fits/draws_many_normal_all.npz"
    if subset == "train" and same.exists():
        start = np.load(same)
    elif normal.exists():
        start = np.load(normal)
    else:   # first fit: the mean and spread of ln F
        p = x_all.shape[1]
        start = {"beta": np.r_[y_all.mean(), np.zeros(p - 1)][None, :], "gamma": np.r_[np.log(y_all.std()), np.zeros(p - 1)][None, :]}
    out = []
    for chain in range(4):
        init = {"beta": start["beta"].mean(axis=0) + 0.01 * rng.standard_normal(x_all.shape[1]),
                "gamma": start["gamma"].mean(axis=0) + 0.01 * rng.standard_normal(x_all.shape[1])}
        if name == "skewt":
            a = start["a"].mean() if "a" in start else 3.0
            b = start["b"].mean() if "b" in start else 3.0
            init["a"], init["b"] = a + 0.1 * rng.standard_normal(), b + 0.1 * rng.standard_normal()
        out.append(init)
    return out


compiled = {}
for name, subset in RUNS:
    out = PROJ / f"fits/draws_many_{name}_{subset}.npz"
    if out.exists():
        say("already done:", out.name)
        continue
    try:
        stan_file, extra = MODELS[name]
        if name not in compiled:
            compiled[name] = cmdstanpy.CmdStanModel(stan_file=stan_file)
        rows = np.ones(len(y_all), bool) if subset == "all" else ~is_test
        x, y = x_all[rows], y_all[rows]
        say(f"start {name}, {subset}: {len(y)} rows")
        start = time.time()
        fit = compiled[name].sample(data=dict(N=len(y), p=x.shape[1], y=y, x=x), inits=inits_for(name, subset),
                                    chains=4, parallel_chains=4, seed=6, iter_warmup=ITER, iter_sampling=ITER,
                                    adapt_delta=0.9, show_progress=False)
        np.savez(out, **{v: fit.stan_variable(v) for v in ["beta", "gamma"] + extra})
        s = fit.summary()
        s = s[s.index.str.startswith(tuple(["beta", "gamma"] + extra))]
        s.to_csv(PROJ / f"fits/summary_many_{name}_{subset}.csv")
        divergent = int(fit.method_variables()["divergent__"].sum())
        say(f"{name}, {subset}: {(time.time() - start) / 60:.0f} min | max R-hat {s['R_hat'].max():.3f} | "
            f"min ESS {s['ESS_bulk'].min():.0f} | divergent {divergent}"
            + (f" | a {s.loc['a', 'Mean']:.2f}, b {s.loc['b', 'Mean']:.2f}" if name == "skewt" else ""))
    except Exception as error:
        say(f"{name}, {subset}: FAILED: {error}")

# ---- step 5: comparison ---------------------------------------------------------------------


def log_density(name, d, i, y, mu, sigma):
    if name == "normal":
        return stats.norm.logpdf(y, mu, sigma)
    return stats.jf_skew_t.logpdf(y, d["a"][i], d["b"][i], mu, sigma)


def simulate(name, d, mu, sigma, rng):
    if name == "normal":
        return stats.norm.rvs(mu, sigma, random_state=rng)
    return stats.jf_skew_t.rvs(d["a"].mean(), d["b"].mean(), mu, sigma, random_state=rng)


results = []
held = {}
for name in MODELS:
    f = PROJ / f"fits/draws_many_{name}_train.npz"
    if f.exists():
        d = np.load(f)
        use = np.linspace(0, len(d["beta"]) - 1, 200).astype(int)
        xt, yt = x_all[is_test], y_all[is_test]
        lp = np.array([log_density(name, d, i, yt, xt @ d["beta"][i], np.exp(xt @ d["gamma"][i])) for i in use])
        held[name] = logsumexp(lp, axis=0) - np.log(len(use))
if len(held) == 2:
    per_float = pd.Series(held["skewt"] - held["normal"]).groupby(floats[is_test]).sum()
    say(f"held-out floats: skew-t minus Normal = {per_float.sum():.0f} +- {np.sqrt(len(per_float)) * per_float.std():.0f} "
        f"(better on {(per_float > 0).sum()} of {len(per_float)} floats)")

PCT = [0.1, 1, 50, 99, 99.9]
LAYERS = [(100, 200), (200, 500), (500, 1000)]
for name in MODELS:
    f = PROJ / f"fits/draws_many_{name}_all.npz"
    if not f.exists():
        continue
    d = np.load(f)
    mu, sigma = x_all @ d["beta"].mean(axis=0), np.exp(x_all @ d["gamma"].mean(axis=0))
    y_model = simulate(name, d, mu, sigma, np.random.default_rng(4))
    for lo, hi in LAYERS:
        m = (depth >= lo) & (depth < hi)
        ratio = np.exp(np.percentile(y_model[m], PCT) - np.percentile(y_all[m], PCT))
        results.append({"model": name, "layer": f"{lo}-{hi} m", "rows": m.sum(), **{f"P{p}": r for p, r in zip(PCT, ratio)}})
if results:
    table = pd.DataFrame(results).set_index(["layer", "model"]).sort_index()
    table.to_csv(PROJ / "manydepths_results.csv")
    say("model / observed percentiles (1 = perfect):\n" + table.round(2).to_string())
say("all done")
