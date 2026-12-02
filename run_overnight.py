# run_overnight.py: fit all likelihoods to the all-depth data, one after the other.
# Run from the repository folder:  python run_overnight.py
# Each fit is saved as soon as it finishes, so a crash or a stop in the morning loses only the running fit.

import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CMDSTAN", str(Path(sys.prefix) / "bin" / "cmdstan"))   # same as in your notebook
import cmdstanpy
import numpy as np
import pandas as pd

cmdstanpy.utils.get_logger().setLevel(logging.ERROR)
PROJ = Path(".")
(PROJ / "fits").mkdir(exist_ok=True)

# Data and predictors exactly as in step4_pooled_fit.ipynb (y in mg C, so the Normal fit matches step 4)
clean = pd.read_csv(PROJ / "cleaned_data.csv")
y_all = np.log(clean["F_5_12"].values * 12.011)
standardize = lambda a: (a - a.mean()) / a.std()
T = standardize(np.log(clean["sst_day"].values + 2))
C = standardize(np.log(clean["chl_day"].values))
Z = standardize(np.log(clean["depth"].values))
x_all = np.column_stack([np.ones(len(y_all)), T, C, Z, T * C, T * Z, C * Z])

# Hold out 10% of the floats (whole floats, so the test profiles are really unseen)
floats = clean["cycle_uid"].str.split("_").str[0].values
rng = np.random.default_rng(0)
test_floats = rng.choice(np.unique(floats), size=len(np.unique(floats)) // 10, replace=False)
is_test = np.isin(floats, test_floats)
np.save(PROJ / "fits/overnight_test_mask.npy", is_test)
print(f"{len(y_all)} rows, {is_test.sum()} in {len(test_floats)} held-out floats")

# name: (Stan file, extra parameters). Adjust the file names if yours differ.
MODELS = {
    "normal": ("model/perdepth_lognormal_v3_1103.stan", []),
    "studentt": ("model/perdepth_studentt_v1.stan", ["nu"]),
    "skewnormal": ("model/perdepth_skewnormal_v1.stan", ["alpha"]),
    "skewt": ("model/alldepth_skewt_v1.stan", ["a", "b"]),
}

# Most important first. "all" = all rows (compare with step 4), "train" = without the held-out floats.
RUNS = [("studentt", "all"), ("skewnormal", "all"), ("skewt", "all"),
        ("normal", "train"), ("studentt", "train"), ("skewnormal", "train"), ("skewt", "train")]

compiled = {}
for name, subset in RUNS:
    out = PROJ / f"fits/draws_alldepth_{name}_{subset}.npz"
    if out.exists():
        print("already done:", out)
        continue
    try:
        stan_file, extra = MODELS[name]
        if name not in compiled:
            compiled[name] = cmdstanpy.CmdStanModel(stan_file=stan_file)
        rows = np.ones(len(y_all), bool) if subset == "all" else ~is_test
        x, y = x_all[rows], y_all[rows]
        start = time.time()
        fit = compiled[name].sample(data=dict(N=len(y), p=x.shape[1], y=y, x=x), chains=4, parallel_chains=4,
                                    seed=4, iter_warmup=1000, iter_sampling=1000, adapt_delta=0.9, show_progress=False)
        np.savez(out, **{v: fit.stan_variable(v) for v in ["beta", "gamma"] + extra})

        s = fit.summary()
        s = s[s.index.str.startswith(tuple(["beta", "gamma"] + extra))]
        s.to_csv(PROJ / f"fits/summary_alldepth_{name}_{subset}.csv")
        divergent = int(fit.method_variables()["divergent__"].sum())
        print(f"{name}, {subset}: {(time.time() - start) / 60:.0f} min | max R-hat {s['R_hat'].max():.3f} | "
              f"min ESS {s['ESS_bulk'].min():.0f} | divergent {divergent}", flush=True)
    except Exception as error:   # one failed model must not stop the rest of the night
        print(f"{name}, {subset}: FAILED: {error}", flush=True)
print("all done")
# morning: python evaluate_overnight.py
