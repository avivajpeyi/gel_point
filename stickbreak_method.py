"""
Bayesian changepoint (broken-stick) method for gel point estimation.
Fits a single piecewise-linear model in log-log space with the knot
location (gel point) as an explicit inferred parameter.

Companion to original_method.py — outputs are structured identically
so results CSVs can be directly compared.

Physical prior: AR for CNCs lies between 20-40, so GP in 1.28-4.22 wt%.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, Predictive
from numpyro.infer.util import log_likelihood
from jax import random
import jax.numpy as jnp
from functools import partial
import utils
import inference_utils

# ============================================================
# 0) Config
# ============================================================

NSP_DATA  = 'data/CNC_tidy.csv'
CONC_DATA = 'data/CNC_concentrations.csv'
OUTDIR    = 'results/stickbreak_method'
ORIG_CSV  = 'results/original_method/gel_point_summary.csv'

GP_MIN = 1.28   # wt%  (AR = 40)
GP_MAX = 4.22   # wt%  (AR = 20)

NUM_WARMUP  = 1000
NUM_SAMPLES = 2000
NUM_CHAINS  = 1
RNG_SEED    = 42

os.makedirs(OUTDIR, exist_ok=True)

# ============================================================
# 1) Load and prepare data  (mirrors original_method.py)
# ============================================================

df_nsp  = pd.read_csv(NSP_DATA)
df_conc = pd.read_csv(CONC_DATA)

concentrations = np.sort(df_conc['true_concentration'].values)[::-1]
print(f"All concentrations: {concentrations}")

# Aggregate Nsp by concentration and shear_rate (mean + run-to-run std)
agg_stats = (df_nsp
          .groupby(['concentration', 'shear_rate'])['Nsp']
          .agg(['mean', 'std'])
          .reset_index())
agg_stats = agg_stats.rename(columns={'mean': 'Nsp', 'std': 'Nsp_std'})
# Replace NaN std (single run) with 0
agg_stats['Nsp_std'] = agg_stats['Nsp_std'].fillna(0.0)
df_agg = agg_stats

shear_rates = np.sort(df_agg['shear_rate'].unique())
print(f"Shear rates: {shear_rates}")

# ============================================================
# 2) Numpyro model
# ============================================================

def changepoint_model(log_c, log_eta=None, log_eta_std=None):
    """
    Broken-stick regression in log-log space with measurement error.

    log(eta_sp) = beta0 + beta1*log(C) + beta2*max(log(C)-tau, 0) + eps

    where eps includes both model error and measurement error:
    sigma_total = sqrt(sigma_model^2 + (log_eta_std)^2)

    Parameters
    ----------
    log_c       : jnp array, shape (N,)   — log-transformed concentrations
    log_eta     : jnp array, shape (N,) or None — log-transformed Nsp (observed)
    log_eta_std : jnp array, shape (N,) or None — log-space std from run-to-run measurement error
    """
    # --- Priors ---
    # Knot location: uniform over physically plausible GP range
    tau   = numpyro.sample('tau',   dist.Uniform(jnp.log(GP_MIN),
                                                  jnp.log(GP_MAX)))

    # Intercept and dilute-regime slope
    beta0 = numpyro.sample('beta0', dist.Normal(0., 5.))
    beta1 = numpyro.sample('beta1', dist.Normal(1., 2.))

    # Slope *change* at the knot — positive: semi-dilute must be steeper
    beta2 = numpyro.sample('beta2', dist.HalfNormal(3.))

    # Residual SD in log-log space (model error)
    sigma_model = numpyro.sample('sigma_model', dist.HalfNormal(1.))

    # --- Mean function ---
    hinge = jnp.maximum(log_c - tau, 0.)
    mu    = beta0 + beta1 * log_c + beta2 * hinge

    # Total observation uncertainty: model error + measurement error in quadrature
    if log_eta_std is not None:
        sigma_total = jnp.sqrt(sigma_model**2 + log_eta_std**2)
    else:
        sigma_total = sigma_model

    # Derived quantity — gel point on original concentration scale
    numpyro.deterministic('gel_point', jnp.exp(tau))

    # --- Likelihood ---
    with numpyro.plate('data', len(log_c)):
        numpyro.sample('obs', dist.Normal(mu, sigma_total), obs=log_eta)


def run_inference(rng_key, log_c, log_eta, log_eta_std=None):
    kernel = NUTS(changepoint_model)
    mcmc   = MCMC(kernel,
                  num_warmup=NUM_WARMUP,
                  num_samples=NUM_SAMPLES,
                  num_chains=NUM_CHAINS,
                  progress_bar=False)
    mcmc.run(rng_key, log_c=log_c, log_eta=log_eta, log_eta_std=log_eta_std)
    return mcmc

# ============================================================
# 3) Fit model for each shear rate
# ============================================================

rng_key = random.PRNGKey(RNG_SEED)
results = {}

for shear_rate in shear_rates:
    print(f"\n{'='*60}")
    print(f"Shear rate: {shear_rate:.4f} s⁻¹")
    print(f"{'='*60}")

    df_sr = df_agg[df_agg['shear_rate'] == shear_rate].copy()

    # Keep only concentrations present in both datasets
    df_sr = df_sr[df_sr['concentration'].isin(concentrations)].sort_values('concentration')

    # Drop any zero or negative Nsp values before log-transform
    df_sr = df_sr[(df_sr['Nsp'] > 0) & (df_sr['concentration'] > 0)]

    log_c   = jnp.array(np.log(df_sr['concentration'].values))
    log_eta = jnp.array(np.log(df_sr['Nsp'].values))
    
    # Transform measurement error to log-space: std(log(x)) ≈ std(x) / x
    log_eta_std = jnp.array(df_sr['Nsp_std'].values / df_sr['Nsp'].values)

    print(f"  Data points used: {len(log_c)}")

    rng_key, subkey = random.split(rng_key)
    mcmc = run_inference(subkey, log_c, log_eta, log_eta_std=log_eta_std)
    samples = mcmc.get_samples()

    # --- Posterior summaries ---
    gp_samples = samples['gel_point']          # already on wt% scale
    gp_mean    = float(jnp.mean(gp_samples))
    gp_median  = float(jnp.median(gp_samples))
    gp_std     = float(jnp.std(gp_samples))
    gp_q05     = float(jnp.quantile(gp_samples, 0.05))
    gp_q95     = float(jnp.quantile(gp_samples, 0.95))

    print(f"  Gel point — mean: {gp_mean:.4f}  median: {gp_median:.4f}"
          f"  std: {gp_std:.4f}  90% CI: [{gp_q05:.4f}, {gp_q95:.4f}]")

    # Compute Aspect Ratio from gel point: A = 3.19 * GP^(-0.58)
    ar_samples = 3.19 * jnp.power(gp_samples, -0.58)
    ar_mean    = float(jnp.mean(ar_samples))
    ar_median  = float(jnp.median(ar_samples))
    ar_std     = float(jnp.std(ar_samples))
    ar_q05     = float(jnp.quantile(ar_samples, 0.05))
    ar_q95     = float(jnp.quantile(ar_samples, 0.95))
    
    print(f"  Aspect Ratio (A = 3.19 * GP^(-0.58)) — mean: {ar_mean:.4f}  median: {ar_median:.4f}"
          f"  std: {ar_std:.4f}  90% CI: [{ar_q05:.4f}, {ar_q95:.4f}]")

    results[shear_rate] = {
        # raw data (log scale)
        'log_c':   log_c,
        'log_eta': log_eta,
        # raw data (original scale, for plotting)
        'c':   jnp.exp(log_c),
        'eta': jnp.exp(log_eta),
        # posterior samples
        'samples':    samples,
        'gp_samples': gp_samples,
        # gel point summaries
        'gel_mean':   gp_mean,
        'gel_median': gp_median,
        'gel_std':    gp_std,
        'gel_ci':     (gp_q05, gp_q95),
        # aspect ratio
        'ar_samples': ar_samples,
        'ar_mean':    ar_mean,
        'ar_median':  ar_median,
        'ar_std':     ar_std,
        'ar_ci':      (ar_q05, ar_q95),
    }

    # ── ArviZ InferenceData → netCDF ──────────────────────────────────────────
    model_kwargs = dict(log_c=log_c, log_eta=log_eta, log_eta_std=log_eta_std)
    s_latent     = {k: v for k, v in samples.items() if k != 'gel_point'}
    ll           = log_likelihood(changepoint_model, s_latent, **model_kwargs)
    nc_path      = f'{OUTDIR}/idata_sr{shear_rate:.4f}.nc'
    inference_utils.save_idata(mcmc, ll, nc_path)
    print(f"  Saved: {nc_path}")

    # ── MorphZ LnZ ────────────────────────────────────────────────────────────
    S_PARAMS = ['tau', 'beta0', 'beta1', 'beta2', 'sigma_model']
    lnz_mean, lnz_all = inference_utils.run_morphz(
        changepoint_model,
        {k: samples[k] for k in S_PARAMS},
        S_PARAMS,
        model_kwargs,
        out_path=f'{OUTDIR}/morphz_sr{shear_rate:.4f}',
    )
    results[shear_rate]['lnz']     = lnz_mean
    results[shear_rate]['lnz_all'] = lnz_all
    print(f"  LnZ: {lnz_mean:.3f}  ({[f'{v:.3f}' for v in lnz_all]})")

# ============================================================
# 4a) Plot 1 — Gel point vs shear rate  (summary)
# ============================================================

gel_means    = [results[sr]['gel_mean']      for sr in shear_rates]
gel_ci_low   = [results[sr]['gel_ci'][0]     for sr in shear_rates]
gel_ci_high  = [results[sr]['gel_ci'][1]     for sr in shear_rates]
gel_stds     = [results[sr]['gel_std']        for sr in shear_rates]

# Load original method results for overlay (if available)
orig_exists = os.path.exists(ORIG_CSV)
additional_data = None
if orig_exists:
    df_orig = pd.read_csv(ORIG_CSV)
    additional_data = {
        'means': df_orig['gel_point_mean'].values,
        'ci_low': df_orig['gel_point_ci_low'].values,
        'ci_high': df_orig['gel_point_ci_high'].values,
        'color': 'tomato',
        'label': 'Original'
    }

utils.plot_gel_point_vs_shear_rate(
    shear_rates, gel_means, gel_ci_low, gel_ci_high,
    title='Gel Point vs Shear Rate — Changepoint vs Original Method',
    outpath=f'{OUTDIR}/gel_point_vs_shear_rate.png',
    color='steelblue',
    label='Changepoint',
    additional_data=additional_data,
    gp_min=GP_MIN,
    gp_max=GP_MAX
)
print(f"\nSaved: {OUTDIR}/gel_point_vs_shear_rate.png")

# ============================================================
# 4b) Plot 2 — Individual fits per shear rate
# ============================================================

fig, axes = plt.subplots(2, 4, figsize=(22, 11))
axes = axes.ravel()

# Fine grid in log-c space for smooth posterior predictive curves
log_c_grid = jnp.linspace(
    float(jnp.log(jnp.array(concentrations).min())) - 0.1,
    float(jnp.log(jnp.array(concentrations).max())) + 0.1,
    300
)
c_grid = jnp.exp(log_c_grid)

for idx, shear_rate in enumerate(shear_rates):
    ax  = axes[idx]
    res = results[shear_rate]
    s   = res['samples']

    # --- Posterior predictive in log-log space ---
    # Shape: (num_samples, len(grid))
    hinge_grid = jnp.maximum(log_c_grid[None, :] - s['tau'][:, None], 0.)
    mu_grid    = (s['beta0'][:, None]
                  + s['beta1'][:, None] * log_c_grid[None, :]
                  + s['beta2'][:, None] * hinge_grid)

    # Back to original scale
    # Compute statistics in log space, then exponentiate — keeps lines straight in log-log
    eta_mean = jnp.exp(jnp.mean(mu_grid, axis=0))
    eta_q05  = jnp.exp(jnp.quantile(mu_grid, 0.05, axis=0))
    eta_q95  = jnp.exp(jnp.quantile(mu_grid, 0.95, axis=0))

    # --- Plot on log-log axes ---
    ax.scatter(res['c'], res['eta'], s=70, zorder=5,
               color='black', label='Data (avg over runs)')

    ax.plot(c_grid, eta_mean, color='steelblue', linewidth=2.5,
            label='Posterior mean')
    ax.fill_between(c_grid, eta_q05, eta_q95,
                    alpha=0.25, color='steelblue', label='90% CI')

    # --- Gel point band ---
    gp_mean = res['gel_mean']
    gp_lo, gp_hi = res['gel_ci']
    ax.axvspan(gp_lo, gp_hi, alpha=0.2, color='green', label='GP 90% CI')
    ax.axvline(gp_mean, color='green', linestyle='--', linewidth=2,
               label=f'GP mean: {gp_mean:.2f} wt%')

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(1e-3, 1e1)
    ax.set_ylim(1e-1, 1e3)
    ax.set_xlabel('Concentration (wt%)', fontsize=10)
    ax.set_ylabel('η_sp', fontsize=10)
    ax.set_title(f'Shear Rate: {shear_rate:.2f} s⁻¹', fontsize=11)
    ax.legend(fontsize=7, loc='upper left')
    ax.grid(True, alpha=0.3, which='both')

plt.suptitle('Changepoint Method — Broken-Stick Fits in Log-Log Space',
             fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(f'{OUTDIR}/individual_fits.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {OUTDIR}/individual_fits.png")

# ============================================================
# 4c) Plot 3 — Posterior histograms of gel point
# ============================================================

utils.plot_gel_point_distributions(
    shear_rates, results,
    outpath=f'{OUTDIR}/gel_point_distributions.png',
    title='Posterior Distributions of Gel Point — Changepoint Method',
    gp_min=GP_MIN,
    gp_max=GP_MAX,
    color='steelblue'
)
print(f"Saved: {OUTDIR}/gel_point_distributions.png")

# ============================================================
# 4d) Plot 4 — Posterior of slope change (beta2) per shear rate
#     This is unique to the changepoint model — tells you how
#     confidently the data supports a regime change at the GP
# ============================================================

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.ravel()

for idx, shear_rate in enumerate(shear_rates):
    ax  = axes[idx]
    res = results[shear_rate]
    b2  = res['samples']['beta2']

    ax.hist(b2, bins=60, density=True,
            color='coral', edgecolor='white', alpha=0.75)
    ax.axvline(float(jnp.mean(b2)), color='darkred', linewidth=2,
               label=f'Mean: {float(jnp.mean(b2)):.2f}')
    ax.axvline(0., color='black', linewidth=1.5, linestyle='--',
               label='No change (β₂=0)')

    ax.set_xlabel('β₂ (slope change at GP)', fontsize=10)
    ax.set_ylabel('Posterior Density', fontsize=10)
    ax.set_title(f'Shear Rate: {shear_rate:.2f} s⁻¹', fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.suptitle('Posterior of Slope Change (β₂) — Evidence for Regime Transition',
             fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(f'{OUTDIR}/slope_change_posteriors.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {OUTDIR}/slope_change_posteriors.png")

# ============================================================
# 5) Save summary CSV  (identical columns to original_method.py)
# ============================================================

utils.save_summary_csv(f'{OUTDIR}/gel_point_summary.csv', shear_rates, results)
print(f"Saved: {OUTDIR}/gel_point_summary.csv")

pd.DataFrame({
    'shear_rate': shear_rates,
    'lnz':        [results[sr]['lnz']     for sr in shear_rates],
    'lnz_all':    [str(results[sr]['lnz_all']) for sr in shear_rates],
}).to_csv(f'{OUTDIR}/lnz_summary.csv', index=False)
print(f"Saved: {OUTDIR}/lnz_summary.csv")

# ============================================================
# 6) Method comparison table
#    Loads both CSVs and prints a side-by-side summary,
#    including posterior width (std) as the key diagnostic
# ============================================================

if orig_exists:
    df_cp   = pd.read_csv(f'{OUTDIR}/gel_point_summary.csv')
    df_orig = pd.read_csv(ORIG_CSV)

    print("\n" + "="*80)
    print("METHOD COMPARISON — Gel Point Estimates")
    print("="*80)
    print(f"{'Shear Rate':>12} | "
          f"{'CP Mean':>9} {'CP Std':>8} {'CP 90%CI':>16} | "
          f"{'Orig Mean':>10} {'Orig Std':>9} {'Orig 90%CI':>16} | "
          f"{'Δ Mean':>8}")
    print("-"*80)

    for i, sr in enumerate(shear_rates):
        cp_row   = df_cp[df_cp['shear_rate'] == sr].iloc[0]
        orig_row = df_orig[df_orig['shear_rate'] == sr].iloc[0]

        cp_ci   = f"[{cp_row['gel_point_ci_low']:.3f}, {cp_row['gel_point_ci_high']:.3f}]"
        orig_ci = f"[{orig_row['gel_point_ci_low']:.3f}, {orig_row['gel_point_ci_high']:.3f}]"
        delta   = cp_row['gel_point_mean'] - orig_row['gel_point_mean']

        print(f"{sr:>12.4f} | "
              f"{cp_row['gel_point_mean']:>9.4f} "
              f"{cp_row['gel_point_std']:>8.4f} "
              f"{cp_ci:>16} | "
              f"{orig_row['gel_point_mean']:>10.4f} "
              f"{orig_row['gel_point_std']:>9.4f} "
              f"{orig_ci:>16} | "
              f"{delta:>+8.4f}")

    # Tightness summary
    cp_stds   = df_cp['gel_point_std'].values
    orig_stds = df_orig['gel_point_std'].values
    tighter   = np.mean(cp_stds < orig_stds) * 100

    print("-"*80)
    print(f"\nChangepoint posterior tighter than original at "
          f"{tighter:.0f}% of shear rates.")
    print(f"Mean posterior std — Changepoint: {np.mean(cp_stds):.4f} wt%  |  "
          f"Original: {np.mean(orig_stds):.4f} wt%")
else:
    print("\nOriginal method CSV not found — skipping comparison table.")
    print(f"Run original_method.py first, then re-run this script.")

print("\n" + "="*60)
print("Analysis complete!")
print("="*60)