# rerun_with_inits.py: refit the fits that got stuck last night, now with good starting values.
# Run from the repository folder:  python rerun_with_inits.py
# Last night the skew-normal (both fits) and one chain of the held-out skew-t never left their random
# starting points. Here every chain starts near the converged Student-t or skew-t fit, plus a small
# random jitter, so the 4 chains still start apart and R-hat stays meaningful.

import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CMDSTAN", str(Path(sys.prefix) / "bin" / "cmdstan"))
import cmdstanpy
import numpy as np
import pandas as pd

cmdstanpy.utils.get_logger().setLevel(logging.ERROR)
PROJ = Path(".")

# Same data and predictors as run_overnight.py (and step 4)
clean = pd.read_csv(PROJ / "cleaned_data.csv")
y_all = np.log(clean["F_5_12"].values * 12.011)
standardize = lambda a: (a - a.mean()) / a.std()
T = standardize(np.log(clean["sst_day"].values + 2))
C = standardize(np.log(clean["chl_day"].values))
Z = standardize(np.log(clean["depth"].values))
x_all = np.column_stack([np.ones(len(y_all)), T, C, Z, T * C, T * Z, C * Z])
is_test = np.load(PROJ / "fits/overnight_test_mask.npy")   # the same held-out floats as last night
print(f"{len(y_all)} rows, {is_test.sum()} held out", flush=True)

# Starting values from the fits that converged
t_fit = np.load(PROJ / "fits/draws_alldepth_studentt_all.npz")
skt_fit = np.load(PROJ / "fits/draws_alldepth_skewt_all.npz")
rng = np.random.default_rng(1)


def jitter(v):
    return v + 0.01 * rng.standard_normal(np.shape(v))


def inits_for(name):
    """One dict of starting values per chain."""
    out = []
    for chain in range(4):
        if name == "skewt":
            out.append({"beta": jitter(skt_fit["beta"].mean(axis=0)), "gamma": jitter(skt_fit["gamma"].mean(axis=0)),
                        "a": skt_fit["a"].mean() + 0.1 * rng.standard_normal(),
                        "b": skt_fit["b"].mean() + 0.1 * rng.standard_normal()})
        else:   # skew-normal: start at the Student-t trend and spread, with a mild right skew
            out.append({"beta": jitter(t_fit["beta"].mean(axis=0)), "gamma": jitter(t_fit["gamma"].mean(axis=0)),
                        "alpha": 1 + 0.1 * rng.standard_normal()})
    return out


MODELS = {"skewnormal": ("model/perdepth_skewnormal_v1.stan", ["alpha"]),
          "skewt": ("model/alldepth_skewt_v1.stan", ["a", "b"])}
RUNS = [("skewt", "train"), ("skewnormal", "all"), ("skewnormal", "train")]   # most important first

compiled = {}
for name, subset in RUNS:
    out = PROJ / f"fits/draws_alldepth_{name}_{subset}.npz"   # overwrites last night's failed skew-normal draws
    try:
        stan_file, extra = MODELS[name]
        if name not in compiled:
            compiled[name] = cmdstanpy.CmdStanModel(stan_file=stan_file)
        rows = np.ones(len(y_all), bool) if subset == "all" else ~is_test
        x, y = x_all[rows], y_all[rows]
        start = time.time()
        fit = compiled[name].sample(data=dict(N=len(y), p=x.shape[1], y=y, x=x), inits=inits_for(name),
                                    chains=4, parallel_chains=4, seed=5, iter_warmup=1000, iter_sampling=1000,
                                    adapt_delta=0.9, show_progress=False)
        np.savez(out, **{v: fit.stan_variable(v) for v in ["beta", "gamma"] + extra})
        s = fit.summary()
        s = s[s.index.str.startswith(tuple(["beta", "gamma"] + extra))]
        s.to_csv(PROJ / f"fits/summary_alldepth_{name}_{subset}.csv")
        divergent = int(fit.method_variables()["divergent__"].sum())
        print(f"{name}, {subset}: {(time.time() - start) / 60:.0f} min | max R-hat {s['R_hat'].max():.3f} | "
              f"min ESS {s['ESS_bulk'].min():.0f} | divergent {divergent}", flush=True)
    except Exception as error:
        print(f"{name}, {subset}: FAILED: {error}", flush=True)
print("all done  ->  python evaluate_overnight.py", flush=True)
