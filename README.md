# Gel Point & Aspect Ratio Analysis — CNC Rheology

Bayesian determination of the gel point concentration and aspect ratio of
Cellulose Nanocrystal (CNC) suspensions from oscillatory shear rheology data.

---

## Background

For rod-like particles such as CNC, both the dilute and semi-dilute concentration
regimes follow power laws in specific viscosity Nsp vs concentration c:

```text
Nsp ~ c^n
```

In log-log space these are straight lines with different slopes. The **gel point**
is the concentration at which the suspension transitions from dilute to semi-dilute
behaviour — i.e. where the two power laws cross. From the gel point, the particle
**aspect ratio** is estimated via the effective medium theory (EMT) relation:

```text
AR = 3.19 × (GP / 100)^(-0.58)
```

where GP is the gel point in wt% and the factor of 100 converts to volume fraction.

---

## Methods

Three Bayesian analysis approaches are implemented, each fitting in **log-log space**:

### 1. Original Method (`original_method.py`)

Reproduces the Cainglet approach in a Bayesian framework.

- Manually splits the data into high-concentration (semi-dilute, first 4 points)
  and low-concentration (dilute, last 4 points) regimes.
- Fits a Bayesian linear regression (`log Nsp = intercept + slope × log c`) to each
  regime independently with measurement-error propagation (`σ_log ≈ σ_Nsp / Nsp`).
- Gel point = intersection of the two posterior predictive lines (sampled
  analytically from the posterior).
- Physical bounds filter: only intersections within the prior AR range
  (GP ∈ [1.28, 4.22] wt%) are retained.

**Parameters per regime:** intercept, slope, σ_model (6 total across both fits)

### 2. Changepoint Method (`stickbreak_method.py`)

Fits a **single unified broken-stick model** to all 8 concentration points.

```text
log Nsp = β₀ + β₁·log(c) + β₂·max(log(c) − τ, 0) + ε
```

The changepoint τ (in log space) is a latent variable with a
`Uniform(log GP_MIN, log GP_MAX)` prior. The gel point is `exp(τ)`.
This model captures the transition continuously without a hard split.

**Parameters:** τ, β₀, β₁, β₂, σ_model (5 total)

### 3. Spline-Split Method (`pspline_method.py`)

Mirrors the MATLAB approach (Maynard 2023) but with Bayesian uncertainty.

1. Fit an exact cubic spline to `log(Nsp)` vs `log(c)`.
2. Find the peak of the analytical 2nd derivative → **automatic split point**
   (where the curvature is changing fastest — the transition region centre).
3. Fit Bayesian power laws to each regime (same model as original method).
4. Gel point = intersection of the two power laws.

Additionally reports the **d² FWHM transition region** — the concentration range
where the 2nd derivative exceeds half its maximum — which represents the gel point
as a region rather than a single value (~2.2–2.7 wt% for this dataset).

**Parameters per regime:** same as original method; split is data-driven.

---

## Results

### Aspect Ratio vs Shear Rate

All three methods give consistent AR estimates across the full shear rate range
(1.8–107 s⁻¹), indicating the gel point is shear-rate independent as expected for
a structural (equilibrium) property.

![AR vs Shear Rate](results/ar_vs_shear_rate.png)

| Method                    | AR mean     | AR 90% CI |
| ------------------------- | ----------- | --------- |
| Original (fixed split)    | ~33.5–34.0  | ~27–40    |
| Changepoint (stickbreak)  | ~33.5–34.2  | ~27–40    |
| Spline-split              | ~31.5–32.9  | ~26–39    |

The spline-split method gives a slightly higher gel point (~1.85 wt%) and therefore
a slightly lower AR (~32) compared to the other two (~1.70 wt% → AR ~34). All
estimates are well within the physical range for CNC (AR = 20–40).

### Individual Fits — Original Method

Each shear rate is fit with two independent power laws (blue = dilute,
red = semi-dilute). The green star marks the posterior mean gel point; the green
dashed lines show the 90% credible interval.

![Original Method Fits](results/original_method/individual_fits.png)

### Individual Fits — Changepoint Method

A single broken-stick model captures the transition continuously. The posterior
on τ (changepoint) directly gives the gel point distribution.

![Changepoint Fits](results/stickbreak_method/individual_fits.png)

### Gel Point as a Transition Region — Spline Method

The cubic spline 2nd derivative identifies the transition zone. The **gold band**
(d² FWHM ≈ 2.2–2.7 wt%) shows the concentration range where the curvature is most
active. The **green band** shows the 90% CI of the power-law intersection gel point.

![Spline Transition Region](results/pspline_method/gel_point_region.png)

---

## Model Comparison

LnZ (log marginal likelihood) is computed per shear rate via **MorphZ bridge
sampling**. For the original method, `LnZ_joint = LnZ_first + LnZ_last` since the
two sub-models are independent (fit to disjoint data). The Bayes factor is:

```text
BF = exp(LnZ_changepoint − LnZ_original)
```

- BF > 3: moderate evidence for changepoint model
- BF > 10: strong evidence

Results are saved to `lnz_summary.csv` in each method's output directory.

---

## File Structure

```text
data/
  CNC_tidy.csv              — raw Nsp measurements (concentration, shear_rate, Nsp)
  CNC_concentrations.csv    — true concentrations

original_method.py          — Bayesian fixed-split power-law intersection
stickbreak_method.py        — Bayesian unified changepoint (broken-stick)
pspline_method.py           — Spline-split Bayesian power-law intersection
model_comparison.py         — Head-to-head LOO + Bayes factor comparison (M1 vs M2)
inference_utils.py          — Shared ArviZ (netCDF) + MorphZ (LnZ) helpers
utils.py                    — Shared plotting and CSV utilities

results/
  ar_vs_shear_rate.png      — AR comparison across all methods (top-level summary)
  original_method/
    individual_fits.png
    gel_point_summary.csv   — GP mean/median/std/CI + AR per shear rate
    lnz_summary.csv         — LnZ_first, LnZ_last, LnZ_joint per shear rate
    idata_first_sr*.nc      — ArviZ InferenceData (dilute regime)
    idata_last_sr*.nc       — ArviZ InferenceData (semi-dilute regime)
  stickbreak_method/
    individual_fits.png
    gel_point_summary.csv
    lnz_summary.csv
    idata_sr*.nc
  pspline_method/
    individual_fits.png
    gel_point_region.png    — transition zone visualisation
    gel_point_summary.csv
```

---

## Notes

- All regression is in **log-log space** (natural log). Power laws appear as straight
  lines; posterior predictive bands are computed in log space then exponentiated, so
  they remain straight in log-log plots.
- Measurement uncertainty is propagated via the delta method:
  `σ_log(Nsp) ≈ σ_Nsp / Nsp`.
- The AR formula uses `(GP/100)^(-0.58)` — the `/100` converts GP from wt% to volume
  fraction and is essential. Omitting it gives AR ~15× too low.
- MCMC: NUTS sampler, 1000 warmup + 2000 samples, 1 chain per model fit.
