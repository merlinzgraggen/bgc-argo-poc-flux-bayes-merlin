# per10m_plots.py: all figures and tables for the per-10 m fits (per10m_fit.py).
# Run from the repository folder at any time:  python per10m_plots.py
# Uses whatever fits are finished. Per-fit figures that already exist are skipped (delete them to redo);
# the summary figures and tables are always remade.
#
# figures/per10m/trace/<depth>m_<model>.png    all chains, warm-up included, line where sampling starts
# figures/per10m/corner/<depth>m_<model>.png   posterior corner plot, prior influence on the diagonal
# figures/per10m/hist/<depth>m.png             observed ln F and the four models with 68% / 95% bands
# figures/per10m/summary_*.png                 everything against depth
# per10m_results.csv                           one row per depth and model

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

PROJ = Path(".")
OUT = PROJ / "fits/per10m"
FIG = PROJ / "figures/per10m"
for sub in ["trace", "corner", "hist"]:
    (FIG / sub).mkdir(parents=True, exist_ok=True)

MODELS = ["normal", "studentt", "skewnormal", "skewt"]
LABEL = {"normal": "Normal", "studentt": "Student-t", "skewnormal": "Skew-normal", "skewt": "Skew-t"}
COLOR = {"normal": "#888780", "studentt": "#2a78d6", "skewnormal": "#eb6834", "skewt": "#1baf7a"}
CHAIN_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
TERMS = ["intercept", "T", "C", "T x C"]


def prior_pdf(param, v):
    """The priors of the Stan files (truncations only rescale, so they do not change the shape)."""
    if param.startswith("beta"):
        return stats.norm.pdf(v, 0, 5)
    if param.startswith("gamma"):
        return stats.norm.pdf(v, 0, 2)
    if param == "alpha":
        return stats.norm.pdf(v, 0, 5)
    return stats.gamma.pdf(v, 2, scale=10)   # nu, a, b ~ Gamma(2, rate 0.1)


def nice(param):
    if param.startswith(("beta[", "gamma[")):
        k = int(param.split("[")[1][:-1]) - 1
        return ("β " if param.startswith("beta") else "γ ") + TERMS[k]
    return {"nu": "ν", "alpha": "α", "a": "a (left tail)", "b": "b (right tail)", "lp__": "log posterior"}.get(param, param)


fits = {}
for f in sorted(OUT.glob("*m_*.npz")):
    depth, name = f.stem.split("m_")
    fits[(int(depth), name)] = f
depths = sorted({d for d, _ in fits})
print(f"{len(fits)} fits found, {len(depths)} depths")

# ---- per fit: trace plots and corner plots -----------------------------------------------------
for (depth, name), f in sorted(fits.items()):
    trace_png = FIG / f"trace/{depth}m_{name}.png"
    corner_png = FIG / f"corner/{depth}m_{name}.png"
    if trace_png.exists() and corner_png.exists():
        continue
    d = np.load(f)
    cols = list(d["chain_columns"])
    chains, warmup = d["chains"], int(d["warmup"])
    params = [c for c in cols if c not in ("divergent__", "treedepth__", "stepsize__")]
    summary = pd.read_csv(OUT / f"{depth}m_{name}_summary.csv", index_col=0)

    if not trace_png.exists():
        fig, ax = plt.subplots(len(params), 1, figsize=(11, 1.6 * len(params)), sharex=True, constrained_layout=True)
        div = chains[:, :, cols.index("divergent__")] > 0
        for j, p in enumerate(params):
            v = chains[:, :, cols.index(p)]
            for c in range(v.shape[1]):
                ax[j].plot(v[:, c], color=CHAIN_COLORS[c], lw=0.5, alpha=0.8)
            ax[j].axvline(warmup, color="black", ls="--", lw=1)
            lo, hi = np.percentile(v[warmup:], [0.5, 99.5])
            pad = (hi - lo) * 0.5 + 1e-9
            ax[j].set_ylim(lo - pad, hi + pad)   # zoom on the sampling phase; warm-up start may lie outside
            rhat = summary.loc[p, "R_hat"] if p in summary.index else np.nan
            ax[j].set_ylabel(nice(p), fontsize=9)
            ax[j].text(1.0, 1.0, f"R-hat {rhat:.3f}", transform=ax[j].transAxes, ha="right", va="bottom", fontsize=8)
            if div[warmup:].any() and j == 0:
                it, ch = np.nonzero(div)
                ax[j].plot(it, np.full(len(it), lo - pad * 0.8), "|", color="red", ms=8, label="divergent")
        ax[0].set_title(f"{depth} m, {LABEL[name]}: 4 chains, warm-up (left of dashed line) and sampling", fontsize=10)
        ax[-1].set_xlabel("iteration")
        fig.savefig(trace_png, dpi=110)
        plt.close(fig)

    if not corner_png.exists():
        post = np.column_stack([chains[warmup:, :, cols.index(p)].ravel() for p in params if p != "lp__"])
        names = [p for p in params if p != "lp__"]
        k = len(names)
        fig, ax = plt.subplots(k, k, figsize=(1.7 * k, 1.7 * k), constrained_layout=True)
        for i in range(k):
            for j in range(k):
                a = ax[i, j]
                if j > i:
                    a.axis("off")
                    continue
                if i == j:
                    v = post[:, i]
                    a.hist(v, bins=40, color="#2a78d6", alpha=0.7)
                    m, s = v.mean(), v.std()
                    for q in [m - s, m, m + s]:
                        a.axvline(q, color="black", lw=0.8, ls="-" if q == m else ":")
                    # how much the prior changes across the posterior range: 1.00 = flat = no influence
                    lo, hi = np.percentile(v, [0.5, 99.5])
                    pr = prior_pdf(names[i], np.linspace(lo, hi, 50))
                    a.set_title(f"{nice(names[i])}\n{m:.3g} ± {s:.2g}\nprior max/min {pr.max() / pr.min():.3f}", fontsize=7)
                    a.set_yticks([])
                else:
                    a.hist2d(post[:, j], post[:, i], bins=30, cmap="Blues")
                if i == k - 1:
                    a.set_xlabel(nice(names[j]), fontsize=7)
                else:
                    a.set_xticklabels([])
                if j == 0 and i > 0:
                    a.set_ylabel(nice(names[i]), fontsize=7)
                elif j > 0:
                    a.set_yticklabels([])
                a.tick_params(labelsize=6)
        fig.suptitle(f"{depth} m, {LABEL[name]}: posterior (4 chains x {chains.shape[0] - warmup} draws); "
                     f"lines: mean ± 1 SD", fontsize=10)
        fig.savefig(corner_png, dpi=110)
        plt.close(fig)
    print("per-fit figures:", depth, name)

# ---- per depth: observed ln F and the four models with posterior bands -------------------------
data_file = OUT / "data_bins10.parquet"
if data_file.exists():
    data = pd.read_parquet(data_file, columns=["depth", "F"])
    for depth in depths:
        png = FIG / f"hist/{depth}m.png"
        if png.exists() or not all((depth, m) in fits for m in MODELS):
            continue
        y = np.log(data.loc[data["depth"] == depth, "F"].values)
        fig, ax = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
        width = 0.1
        bins = np.arange(y.min() - 1, y.max() + 1, width)
        for a, scale in zip(ax, ["linear", "log"]):
            a.hist(y, bins=bins, color="black", alpha=0.3, label=f"observed ({len(y)} profiles)")
            for name in MODELS:
                d = np.load(fits[(depth, name)])
                counts = d["densities"] * len(y) * width   # expected counts per bin, one row per posterior draw
                lo95, lo68, med, hi68, hi95 = np.percentile(counts, [2.5, 16, 50, 84, 97.5], axis=0)
                a.fill_between(d["grid"], lo95, hi95, color=COLOR[name], alpha=0.12, lw=0)
                a.fill_between(d["grid"], lo68, hi68, color=COLOR[name], alpha=0.3, lw=0)
                a.plot(d["grid"], med, color=COLOR[name], lw=1.5, ls="--" if name == "normal" else "-", label=LABEL[name])
            a.set(yscale=scale, xlabel="ln F (mmol C m$^{-2}$ d$^{-1}$)", ylabel="count per 0.1 in ln F")
            if scale == "log":
                a.set_ylim(0.5, 3 * np.histogram(y, bins=bins)[0].max())
        ax[0].legend(frameon=False, fontsize=8)
        fig.suptitle(f"{depth} m: lines = posterior median, bands = 68% and 95% posterior intervals", fontsize=10)
        fig.savefig(png, dpi=110)
        plt.close(fig)
    print("histograms done")

# ---- table: one row per depth and model ---------------------------------------------------------
rows = []
for (depth, name), f in sorted(fits.items()):
    d = np.load(f)
    s = pd.read_csv(OUT / f"{depth}m_{name}_summary.csv", index_col=0)
    s = s[s.index != "lp__"]
    row = {"depth": depth, "model": name, "rows": int(d["n_rows"]),
           "max_rhat": s["R_hat"].max(), "min_ess_bulk": s["ESS_bulk"].min(), "min_ess_tail": s["ESS_tail"].min(),
           "divergent": int(d["chains"][int(d["warmup"]):, :, list(d["chain_columns"]).index("divergent__")].sum()),
           "waic": float(d["waic"]), "p_waic": float(d["p_waic"]), "waic_se": float(d["waic_se"])}
    for v in ["nu", "alpha", "a", "b"]:
        if f"post_{v}" in d:
            row[v] = d[f"post_{v}"].mean()
            row[f"{v}_sd"] = d[f"post_{v}"].std()
    row["sigma0"] = np.exp(d["post_gamma"][:, 0]).mean()   # scale at average SST and Chl-a
    for p, r in zip(d["pct"], np.median(d["pct_ratios"], axis=0)):
        row[f"P{p:g}_ratio"] = r
    rows.append(row)
table = pd.DataFrame(rows)
if len(table):
    normal_waic = table[table["model"] == "normal"].set_index("depth")["waic"]
    table["dwaic_vs_normal"] = table["waic"] - table["depth"].map(normal_waic)
    table.to_csv(PROJ / "per10m_results.csv", index=False)
    bad = table[(table["max_rhat"] > 1.01) | (table["divergent"] > 0) | (table["min_ess_bulk"] < 400)]
    print(f"per10m_results.csv: {len(table)} fits; {len(bad)} with R-hat > 1.01, divergences or ESS < 400")
    if len(bad):
        print(bad[["depth", "model", "max_rhat", "min_ess_bulk", "divergent"]].to_string(index=False))


# ---- summary figures against depth --------------------------------------------------------------
def band(name, getter):
    """Posterior median, 68% and 95% intervals of a quantity at every depth fitted with this model."""
    zs, q = [], []
    for depth in depths:
        if (depth, name) in fits:
            zs.append(depth)
            q.append(np.percentile(getter(np.load(fits[(depth, name)])), [2.5, 16, 50, 84, 97.5]))
    return np.array(zs), np.array(q)


def draw_band(a, z, q, color, label, dashed=False):
    if len(z) == 0:
        return
    a.fill_betweenx(z, q[:, 0], q[:, 4], color=color, alpha=0.12, lw=0)
    a.fill_betweenx(z, q[:, 1], q[:, 3], color=color, alpha=0.3, lw=0)
    a.plot(q[:, 2], z, color=color, lw=1.5, ls="--" if dashed else "-", label=label)


if len(table):
    # 1. shape parameters and scale against depth
    panels = [("ν (Student-t)", "studentt", lambda d: d["post_nu"]),
              ("α (skew-normal)", "skewnormal", lambda d: d["post_alpha"]),
              ("a: left tail (skew-t)", "skewt", lambda d: d["post_a"]),
              ("b: right tail (skew-t)", "skewt", lambda d: d["post_b"])]
    fig, ax = plt.subplots(1, 6, figsize=(17, 6), sharey=True, constrained_layout=True)
    for a, (title, name, get) in zip(ax[:4], panels):
        z, q = band(name, get)
        draw_band(a, z, q, COLOR[name], LABEL[name])
        a.set(title=title)
    for name in MODELS:
        z, q = band(name, lambda d: d["post_beta"][:, 0])
        draw_band(ax[4], z, q, COLOR[name], LABEL[name], dashed=name == "normal")
        z, q = band(name, lambda d: np.exp(d["post_gamma"][:, 0]))
        draw_band(ax[5], z, q, COLOR[name], LABEL[name], dashed=name == "normal")
    ax[4].set(title="β intercept (location)")
    ax[5].set(title="σ = exp(γ intercept) (scale)")
    ax[5].legend(frameon=False, fontsize=8)
    ax[0].set_ylabel("depth (m)")
    ax[0].invert_yaxis()
    fig.suptitle("Posterior median (line), 68% and 95% intervals (bands) at every 10 m", fontsize=11)
    fig.savefig(FIG / "summary_parameters.png", dpi=150)
    plt.close(fig)

    # 2. regression coefficients against depth
    fig, ax = plt.subplots(2, 4, figsize=(16, 9), sharey=True, constrained_layout=True)
    for k in range(4):
        for name in MODELS:
            z, q = band(name, lambda d: d["post_beta"][:, k])
            draw_band(ax[0, k], z, q, COLOR[name], LABEL[name], dashed=name == "normal")
            z, q = band(name, lambda d: d["post_gamma"][:, k])
            draw_band(ax[1, k], z, q, COLOR[name], LABEL[name], dashed=name == "normal")
        ax[0, k].set_title(f"β {TERMS[k]} (μ)")
        ax[1, k].set_title(f"γ {TERMS[k]} (ln σ)")
        for a in ax[:, k]:
            a.axvline(0, color="black", lw=0.5) if k > 0 else None
    ax[0, 0].invert_yaxis()
    ax[0, 0].set_ylabel("depth (m)")
    ax[1, 0].set_ylabel("depth (m)")
    ax[0, 3].legend(frameon=False, fontsize=8)
    fig.savefig(FIG / "summary_coefficients.png", dpi=150)
    plt.close(fig)

    # 3. WAIC difference to the Normal against depth
    fig, ax = plt.subplots(figsize=(6, 7), constrained_layout=True)
    for name in MODELS[1:]:
        t = table[table["model"] == name].sort_values("depth")
        se = []
        for depth in t["depth"]:
            if (depth, "normal") in fits:
                diff = np.load(fits[(depth, name)])["elpd_pointwise"] - np.load(fits[(depth, "normal")])["elpd_pointwise"]
                se.append(np.sqrt(len(diff)) * diff.std())
            else:
                se.append(np.nan)
        ax.errorbar(t["dwaic_vs_normal"], t["depth"], xerr=se, color=COLOR[name], marker="o", ms=3, lw=1, label=LABEL[name])
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="ΔWAIC to the Normal (higher = better)", ylabel="depth (m)", xscale="symlog")
    ax.invert_yaxis()
    ax.legend(frameon=False)
    fig.savefig(FIG / "summary_waic.png", dpi=150)
    plt.close(fig)

    # 4. tails: model / observed percentiles against depth, with 68% and 95% bands
    fig, ax = plt.subplots(1, 4, figsize=(15, 6), sharey=True, constrained_layout=True)
    for a, p in zip(ax, [0.1, 1, 99, 99.9]):
        for name in MODELS:
            def ratio(d, p=p):
                return d["pct_ratios"][:, list(d["pct"]).index(p)]
            z, q = band(name, ratio)
            draw_band(a, z, q, COLOR[name], LABEL[name], dashed=name == "normal")
        a.axvspan(0.7, 1.3, color="black", alpha=0.06)
        a.axvline(1, color="black", lw=0.8)
        a.set(title=f"P{p:g}: model / observed", xscale="log")
        a.set_xticks([0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3], ["0.2", "0.3", "0.5", "0.7", "1", "1.5", "2", "3"])
        a.minorticks_off()
    ax[0].invert_yaxis()
    ax[0].set_ylabel("depth (m)")
    ax[-1].legend(frameon=False, fontsize=8)
    fig.savefig(FIG / "summary_tails.png", dpi=150)
    plt.close(fig)

    # 5. convergence against depth
    fig, ax = plt.subplots(1, 3, figsize=(13, 6), sharey=True, constrained_layout=True)
    for name in MODELS:
        t = table[table["model"] == name].sort_values("depth")
        ax[0].plot(t["max_rhat"], t["depth"], "o-", ms=3, color=COLOR[name], label=LABEL[name])
        ax[1].plot(t["min_ess_bulk"], t["depth"], "o-", ms=3, color=COLOR[name])
        ax[2].plot(t["divergent"], t["depth"], "o-", ms=3, color=COLOR[name])
    ax[0].axvline(1.01, color="red", lw=0.8)
    ax[1].axvline(400, color="red", lw=0.8)
    ax[0].set(title="max R-hat (≤ 1.01)", ylabel="depth (m)")
    ax[1].set(title="min bulk ESS (≥ 400)", xscale="log")
    ax[2].set(title="divergent transitions (0)")
    ax[0].invert_yaxis()
    ax[0].legend(frameon=False, fontsize=8)
    fig.savefig(FIG / "summary_convergence.png", dpi=150)
    plt.close(fig)

    # 6. priors against posteriors on the full prior range: how much did the data move the shape parameters?
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8), constrained_layout=True)
    for a, (param, name, lo, hi) in zip(ax, [("nu", "studentt", 1, 80), ("alpha", "skewnormal", -15, 15),
                                             ("a", "skewt", 0.5, 80), ("b", "skewt", 0.5, 80)]):
        v = np.linspace(lo, hi, 600)
        a.plot(v, prior_pdf(param, v), color="black", lw=1.5, label="prior")
        for depth in depths:
            if (depth, name) in fits:
                q = np.percentile(np.load(fits[(depth, name)])[f"post_{param}"], [2.5, 97.5])
                a.axvspan(q[0], q[1], color=COLOR[name], alpha=0.25, lw=0)
        a.set(title=f"{nice(param)} ({LABEL[name]})", xlabel=nice(param), yticks=[])
    ax[0].plot([], [], color="#888780", lw=6, alpha=0.4, label="95% posterior, one band per depth")
    ax[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Prior (line) against the posterior at every depth (bands): the posteriors are far narrower than the priors",
                 fontsize=10)
    fig.savefig(FIG / "summary_priors.png", dpi=150)
    plt.close(fig)
    print("summary figures done:", sorted(p.name for p in FIG.glob("summary_*.png")))
