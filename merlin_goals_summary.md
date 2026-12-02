# POC flux project: Merlin's part, goals summary

Repo: https://github.com/LifeIsStrange-Part/bgc-argo-poc-flux-bayes (work in own fork, branch `merlin-likelihoods`)

## The problem
- The model is `ln F ~ Normal(mu, sigma)`, with mu and ln sigma linear in T = ln(SST + 2), C = ln(Chl-a) and T·C. It is fitted per depth (step 3) and for all depths together (step 4).
- F is the sinking POC flux (mmol C m⁻² d⁻¹), estimated from float backscatter with assumed sinking speeds. One count in the histograms is one float profile.
- The distribution fits up to about P95, but the upper tail does not: **P99 is 22–29% too low and P99.9 is 51–72% too low.**
- SST and Chl-a explain only 1–9% of the variance of ln F. The model reproduces the distribution, not individual values.

## My task, reframed
The group's task text said "another prior (exponential, heavy tail)". After discussion:
1. **Change the likelihood, not the prior.** The log-normal is the likelihood. The priors (Normal(0, 5) on beta, Normal(0, 2) on gamma) barely matter with 75k points per depth.
2. **Not exponential.** Its tail is *lighter* than the log-normal's and it peaks at 0. It fits far worse than the Normal at every depth.
3. **Do it for both models.** The single-depth and all-depth fits share one Stan file, so this costs no extra code.

**Goal:** compare the likelihoods Normal (current), Student-t, skew-normal and the combined skew-t for ln F, in the all-depth model (group plan, Dec 2026), and add a short prior-sensitivity check.

## Results, all-depth model (overnight run, 1–2 Dec 2026)

Data and predictors as in step 4: 296,122 rows, T, C, Z and their cross terms, y = ln F in mg C. Stan NUTS, 4 chains, 1000 + 1000 iterations. Scripts: `run_overnight.py`, `rerun_with_inits.py`, `evaluate_overnight.py`.

**Convergence**

| Fit | Time | max R-hat | min ESS | Divergent |
|---|---|---|---|---|
| Student-t, all rows | 17 min | 1.004 | 1036 | 0 |
| Skew-t, all rows | 47 min | 1.005 | 890 | 0 |
| Normal, 90% of floats | 4 min | 1.002 | 2632 | 0 |
| Student-t, 90% of floats | 9 min | 1.003 | 1162 | 0 |
| Skew-normal, both | failed: chains never left their random starting points (R-hat nan, 1296 / 2294 divergent) | | | |
| Skew-t, 90% of floats | one chain stuck at its starting point for 6 h, stopped | | | |

Rerun of the failed fits with starting values from the converged fits: `rerun_with_inits.py` (results to be added).

**Model comparison** (higher is better)

| Model | elpd_WAIC, all rows | p_WAIC | Held-out floats (30k profiles), total log density |
|---|---|---|---|
| Normal | −161,605 | 42.9 | −14,251 |
| Student-t | −140,692 (+20,913 ± 518) | 15.4 | −12,851 (+1,400) |
| Skew-t | −138,435 (+2,257 ± 67 over t) | 17.2 | pending |

- Ranking: skew-t > Student-t ≫ Normal. The SEs are too small because depths of one profile and profiles of one float are not independent, but the steps are 30–40 SE.
- The Normal's p_WAIC (42.9) is far above its 15 parameters: the likelihood cannot explain the outliers (week 8 warning sign).

**Fitted shapes**
- Student-t: ν = 4.43 ± 0.04.
- Skew-t (Jones–Faddy): a = 2.87, b = 2.10. **b controls the right tail** (falls like |t|^−(2b+1) = |t|^−5.2), a the left (|t|^−6.7): the right tail is heavier, as expected from export events. (The comments in `alldepth_skewt_v1.stan` have a and b swapped; the fit is unaffected.)
- β barely changes between likelihoods: the likelihood changes the tails, not the trend with SST, Chl-a and depth.

**Tails per depth** (model / observed, 1 = perfect)

| Depth | Model | P0.1 | P1 | P99 | P99.9 |
|---|---|---|---|---|---|
| 100 | Normal | 0.69 | 0.79 | 0.66 | 0.39 |
| | Student-t | 0.23 | 0.60 | 0.78 | 0.87 |
| | Skew-t | 0.52 | 0.79 | 0.94 | 1.27 |
| 200 | Normal | 0.94 | 0.91 | 0.92 | 0.43 |
| | Student-t | 0.44 | 0.75 | 1.02 | 0.88 |
| | Skew-t | 0.76 | 0.94 | 1.25 | 1.42 |
| 500 | Normal | 1.25 | 1.04 | 0.84 | 0.36 |
| | Student-t | 0.70 | 0.94 | 0.87 | 0.62 |
| | Skew-t | 1.06 | 1.14 | 1.01 | 0.99 |
| 900 | Normal | 1.70 | 0.93 | 0.66 | 0.26 |
| | Student-t | 0.93 | 0.87 | 0.67 | 0.40 |
| | Skew-t | 1.66 | 1.05 | 0.78 | 0.58 |

- P99.9 goes from 0.26–0.43 (Normal) to 0.58–1.42 (skew-t), near-perfect at 500 m.
- The symmetric Student-t puts too much in the left tail (P0.1 down to 0.23); the skew-t fixes most of that.
- Remaining misfit: the skew-t overshoots at 100–200 m and undershoots at 900 m, so tail heaviness changes with depth. Next step: one tail parameter (or a, b) per depth. Part of the P50 misfit (0.89–1.14) comes from ln(depth) not hitting each depth's mean, as already noted for step 4.

**Sampler choice:** NUTS only. Nested sampling (dynesty) would mainly give the evidence, which with our deliberately vague priors mostly measures prior width (week 8), would only confirm log-likelihood differences of thousands, and would take days on 296k points without gradients. Optional demo: dynesty on a 2,000-profile subsample with two prior widths.

## Slide content for part 2.2 (my part)
1. **Problem:** the log-normal fits the bulk (P1–P95 within ±30%) but P99.9 is 57–74% too low at every depth. Raw-data histogram on a log axis shows the long right tail.
2. **Physical idea:** ln F as a sum of many multiplicative factors gives a Normal. If the spread differs between regimes (calm gyres vs blooms, eddies), the mixture of Normals is a Student-t. Export events only add flux, so the excess is on the right: skew.
3. **Candidates:** Normal (μ, σ only), Student-t (+ν), skew-normal (+α), skew-t (+a, b: one per tail). Figure: densities on a linear and a log y-axis.
4. **Practical MCMC:** 296k rows, NUTS, 17–47 min per fit. Two fits got stuck at random starting values; R-hat = nan and thousands of divergences caught it; starting values from converged fits fixed it.
5. **Result:** WAIC and held-out floats: skew-t > Student-t ≫ Normal. Tail table: P99.9 from 0.26–0.43 to 0.58–1.42.
6. **What remains:** tail heaviness changes with depth; profile effect (Yucan) and per-depth tail parameters next; the model still describes how often extremes occur, not which profile gets one.

## Evidence from a quick fit without predictors

| Depth | Skew of ln F | Excess kurtosis | Best Student-t ν | Student-t log-likelihood gain over Normal |
|---|---|---|---|---|
| 100 m | 0.84 | 3.5 | 5.0 | ≈ 3,000 |
| 200 m | 1.15 | 7.3 | 4.3 | ≈ 5,400 |
| 500 m | 1.22 | 6.5 | 3.5 | ≈ 7,200 |
| 900 m | 0.95 | 8.3 | 3.4 | ≈ 8,300 |

## Candidate likelihoods
- **Student-t (ν):** a bell curve with heavier tails. Small ν means more extreme values; ν → ∞ gives the Normal. It is symmetric. σ is a scale, not the SD (SD = σ·√(ν/(ν−2))). Prior: ν ~ gamma(2, 0.1).
- **Skew-normal (α):** a tilted Normal. α > 0 lengthens the right tail, and α = 0 gives the Normal. It fixes asymmetry but not extremes. ξ is not the median, so take medians from predictive draws.
- **Later, if needed:** skew-t (both properties), one ν per depth, a mixture of two Normals for "normal days + export events", generalized Pareto above P95.

## Course methods to use
| Week | Use |
|---|---|
| 3 | Change of variables: add the Jacobian −ln F when comparing a model on F with one on ln F. Cauchy is the t with ν = 1. |
| 4 | Prior predictive check. The whole task is the "misspecified likelihood" exercise on real data. |
| 7 | R-hat, ESS, divergences; posterior predictive p-values for P99, P99.9 and the max |
| 8 | LOO-CV and WAIC (arviz), held-out floats; Savage–Dickey Bayes factor for the skew-normal (α = 0 is the Normal) with 2–3 prior widths, which is the prior-sensitivity check; pair plots (projection effects) |
| 9 | Optional: Jeffreys-type prior for ν |
| 10 | Model-recovery test: simulate from known models and check that the comparison picks the right one |

## On adding parameters
- In-sample fit always improves, so compare with LOO, WAIC or held-out floats.
- Report ΔELPD ± SE *and* the practical effect: does P99.9 actually move?
- Check p_loo against the real parameter count, and check the Pareto-k warnings.
- Bayes factors depend on prior width, so report that dependence.
- Check identifiability with pair plots (ν vs σ, α vs ξ).
- Model hierarchy: Normal → + ν or + α → one ν per depth → ν depending on SST/Chl-a. Stop when the gain is no longer worth the complexity.

## Plan
- [x] **A.** Prior predictive check of the current model (`step5_likelihoods.ipynb`)
- [ ] **B.** Student-t fit per depth: convergence, ν posterior, β compared with step 3, pair plot of ν vs γ₀
- [ ] **C.** Same quality table as step 3 (K-S, P1–P95, P99 and P99.9 ratios, within ±30%, r²) plus tail plots with a log y-axis; also check the lower tail (P1, P0.1)
- [ ] **D.** Skew-normal, same procedure
- [ ] **E.** Prior sensitivity, including Savage–Dickey for α
- [ ] **F.** Posterior predictive p-values for P99.9
- [ ] **G.** LOO/WAIC on thinned draws, plus held-out floats
- [x] **H.** Same models on the all-depth data (overnight run, see Results)

**Result of task A (100 m):** with the step 3 priors, only 28.6% of prior-predictive fluxes fall inside the observed range. 20.4% are above 10⁴ and 19.5% are below 10⁻⁴. Prior-predictive ln F spans about ±1900, against 1.2–3.6 observed (P1–P99). The main cause is Normal(0, 2) on ln σ. It is harmless for the posterior with this much data, but it motivates task E.

## Boundaries with the group
- Data, predictors and depths stay as in step 3. Create new files only.
  - Mara: averaging windows, small vs large POC.
  - Indrani: all profile depths.
  - Yucan: profile effect.
- **Yucan:** a profile effect with a fixed spread τ adds a Normal to a Normal, so on its own it does not create heavy tails at one depth; it captures the correlation between depths (0.23–0.59 between depth anomalies of one profile). With τ varying between profiles (as in the proposal, τ = h(SST, Chl-a, EKE)) it uses the same mechanism as the Student-t. Final comparison: profile effect + skew-t vs skew-t alone, and whether the tail parameters move toward the Normal once the profile effect is in.
- The meeting plan gives Merlin and Yucan the same line; proposed split: Merlin the likelihoods and the comparison, Yucan the profile effect on top of the best likelihood.
- The Stan files take any `x`, so the others' data feed straight in later.
