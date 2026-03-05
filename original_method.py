"""
In the original method, Cainglet determined the 'gel point' by running linear regression on the first 4 concentrations, and the last 4 concentrations, and finding the intersection point.
In this script, we re-create this method in a Bayesian way using numpyro.

Both concentration regimes follow power laws (Nsp ~ c^n), so regression is performed
in log-log space: log(Nsp) = intercept + slope * log(c).  The intersection of the two
log-log lines gives log(c_gel), which we exponentiate to obtain the gel point in wt%.

Physical Prior: The aspect ratio (AR) for these materials lies between 20-40, and therefore
the gel point (GP) concentration lies between 1.28 – 4.22 wt%. We use this prior to filter
out unphysical intersection points that can occur when the two regression lines are nearly parallel.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from numpyro.infer.util import log_likelihood
from jax import random
import jax.numpy as jnp
import os
import utils
import inference_utils

NSP_DATA  = 'data/CNC_tidy.csv'
CONC_DATA = 'data/CNC_concentrations.csv'
OUTDIR    = "results/original_method"
os.makedirs(OUTDIR, exist_ok=True)

GP_MIN = 1.28  # wt%
GP_MAX = 4.22  # wt%

# ============================================================
# 1) Load and prepare data
# ============================================================

df_nsp  = pd.read_csv(NSP_DATA)
df_conc = pd.read_csv(CONC_DATA)

concentrations = np.sort(df_conc['true_concentration'].values)[::-1]  # descending
print(f"All concentrations: {concentrations}")

first_4_conc = concentrations[:4]
last_4_conc  = concentrations[-4:]
print(f"\nFirst 4 concentrations (high): {first_4_conc}")
print(f"Last 4 concentrations (low): {last_4_conc}")

# Aggregate Nsp data by concentration and shear rate (average across runs + run-to-run std)
agg_stats = df_nsp.groupby(['concentration', 'shear_rate'])['Nsp'].agg(['mean', 'std']).reset_index()
agg_stats = agg_stats.rename(columns={'mean': 'Nsp', 'std': 'Nsp_std'})
agg_stats['Nsp_std'] = agg_stats['Nsp_std'].fillna(0.0)
df_agg = agg_stats

shear_rates = np.sort(df_agg['shear_rate'].unique())
print(f"\nShear rates: {shear_rates}")

# ============================================================
# 2) Bayesian power-law regression model (linear in log-log space)
# ============================================================

def linear_model(x, y=None, y_std=None):
    """
    Bayesian linear regression in log-log space with measurement error.

    Fits:  log(Nsp) = intercept + slope * log(c) + eps
    i.e.,  Nsp = exp(intercept) * c^slope  (power law)

    Parameters
    ----------
    x     : log-transformed concentration, shape (N,)
    y     : log-transformed Nsp, shape (N,) or None
    y_std : log-space measurement std (≈ Nsp_std / Nsp), shape (N,) or None
    """
    intercept   = numpyro.sample('intercept',   dist.Normal(0., 5.))
    slope       = numpyro.sample('slope',       dist.Normal(1., 2.))
    sigma_model = numpyro.sample('sigma_model', dist.HalfNormal(1.))

    mu = intercept + slope * x

    if y_std is not None:
        sigma_total = jnp.sqrt(sigma_model**2 + y_std**2)
    else:
        sigma_total = sigma_model

    with numpyro.plate('data', len(x)):
        numpyro.sample('obs', dist.Normal(mu, sigma_total), obs=y)


def run_inference(model, rng_key, x, y, y_std=None, num_warmup=1000, num_samples=2000):
    kernel = NUTS(model)
    mcmc   = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples, num_chains=1)
    mcmc.run(rng_key, x=x, y=y, y_std=y_std)
    return mcmc


def find_intersection(samples_1, samples_2):
    """
    Intersection of two log-log lines.

    Line i:  log(Nsp) = intercept_i + slope_i * log(c)
    Setting equal:  log(c*) = (intercept_2 - intercept_1) / (slope_1 - slope_2)

    Returns log(c*) for each posterior sample.  Exponentiate to get wt%.
    """
    slope_diff  = samples_1['slope'] - samples_2['slope']
    log_c_intersect = jnp.where(
        jnp.abs(slope_diff) > 1e-10,
        (samples_2['intercept'] - samples_1['intercept']) / slope_diff,
        jnp.nan,
    )
    return log_c_intersect


# ============================================================
# 3) Fit models for each shear rate and compute gel points
# ============================================================

rng_key = random.PRNGKey(0)
results = {}

for shear_rate in shear_rates:
    print(f"\n{'='*60}")
    print(f"Processing shear rate: {shear_rate}")
    print(f"{'='*60}")

    df_shear = df_agg[df_agg['shear_rate'] == shear_rate]

    # First 4 concentrations (high) — log-transform x and y
    df_first = df_shear[df_shear['concentration'].isin(first_4_conc)].sort_values('concentration')
    df_first = df_first[(df_first['Nsp'] > 0) & (df_first['concentration'] > 0)]
    x_first     = jnp.array(np.log(df_first['concentration'].values))
    y_first     = jnp.array(np.log(df_first['Nsp'].values))
    y_std_first = jnp.array(df_first['Nsp_std'].values / df_first['Nsp'].values)  # delta method

    # Last 4 concentrations (low) — log-transform x and y
    df_last = df_shear[df_shear['concentration'].isin(last_4_conc)].sort_values('concentration')
    df_last = df_last[(df_last['Nsp'] > 0) & (df_last['concentration'] > 0)]
    x_last     = jnp.array(np.log(df_last['concentration'].values))
    y_last     = jnp.array(np.log(df_last['Nsp'].values))
    y_std_last = jnp.array(df_last['Nsp_std'].values / df_last['Nsp'].values)

    print(f"High conc data points: {len(x_first)}, Low conc data points: {len(x_last)}")

    rng_key, subkey = random.split(rng_key)
    mcmc_first   = run_inference(linear_model, subkey, x_first, y_first, y_std=y_std_first)
    samples_first = mcmc_first.get_samples()

    rng_key, subkey = random.split(rng_key)
    mcmc_last   = run_inference(linear_model, subkey, x_last, y_last, y_std=y_std_last)
    samples_last = mcmc_last.get_samples()

    # Intersection in log space → convert to wt%
    log_c_gel = find_intersection(samples_first, samples_last)
    log_c_gel = log_c_gel[~jnp.isnan(log_c_gel)]
    c_gel     = jnp.exp(log_c_gel)

    # Apply physical bounds on wt% scale
    x_gel_valid = c_gel[(c_gel >= GP_MIN) & (c_gel <= GP_MAX)]

    gel_mean   = float(jnp.mean(x_gel_valid))
    gel_median = float(jnp.median(x_gel_valid))
    gel_std    = float(jnp.std(x_gel_valid))
    gel_q05    = float(jnp.quantile(x_gel_valid, 0.05))
    gel_q95    = float(jnp.quantile(x_gel_valid, 0.95))

    print(f"\nGel point (concentration):")
    print(f"  Mean:   {gel_mean:.4f} wt%")
    print(f"  Median: {gel_median:.4f} wt%")
    print(f"  Std:    {gel_std:.4f} wt%")
    print(f"  90% CI: [{gel_q05:.4f}, {gel_q95:.4f}] wt%")

    # Compute Aspect Ratio from gel point: A = 3.19 * GP^(-0.58)
    ar_samples = 3.19 * jnp.power(x_gel_valid, -0.58)
    ar_mean    = float(jnp.mean(ar_samples))
    ar_median  = float(jnp.median(ar_samples))
    ar_std     = float(jnp.std(ar_samples))
    ar_q05     = float(jnp.quantile(ar_samples, 0.05))
    ar_q95     = float(jnp.quantile(ar_samples, 0.95))
    
    print(f"\nAspect Ratio (A = 3.19 * GP^(-0.58)):")
    print(f"  Mean:   {ar_mean:.4f}")
    print(f"  Median: {ar_median:.4f}")
    print(f"  Std:    {ar_std:.4f}")
    print(f"  90% CI: [{ar_q05:.4f}, {ar_q95:.4f}]")

    results[shear_rate] = {
        # Original-scale data (for plotting)
        'x_first': jnp.exp(x_first),
        'y_first': jnp.exp(y_first),
        'x_last':  jnp.exp(x_last),
        'y_last':  jnp.exp(y_last),
        # Log-scale data (for prediction curves)
        'log_x_first': x_first,
        'log_x_last':  x_last,
        'samples_first': samples_first,
        'samples_last':  samples_last,
        # Gel point (wt%)
        'x_gel':    x_gel_valid,   # samples in wt%
        'gp_samples': x_gel_valid,
        'gel_mean':   gel_mean,
        'gel_median': gel_median,
        'gel_std':    gel_std,
        'gel_ci':     (gel_q05, gel_q95),
        # Aspect Ratio
        'ar_samples': ar_samples,
        'ar_mean':    ar_mean,
        'ar_median':  ar_median,
        'ar_std':     ar_std,
        'ar_ci':      (ar_q05, ar_q95),
    }

    # ── ArviZ InferenceData → netCDF (one file per sub-model) ────────────────
    O_PARAMS = ['intercept', 'slope', 'sigma_model']
    kw_first = dict(x=x_first, y=y_first, y_std=y_std_first)
    kw_last  = dict(x=x_last,  y=y_last,  y_std=y_std_last)

    ll_first = log_likelihood(linear_model, samples_first, **kw_first)
    ll_last  = log_likelihood(linear_model, samples_last,  **kw_last)

    nc_first = f'{OUTDIR}/idata_first_sr{shear_rate:.4f}.nc'
    nc_last  = f'{OUTDIR}/idata_last_sr{shear_rate:.4f}.nc'
    inference_utils.save_idata(mcmc_first, ll_first, nc_first)
    inference_utils.save_idata(mcmc_last,  ll_last,  nc_last)
    print(f"  Saved: {nc_first}")
    print(f"  Saved: {nc_last}")

    # ── MorphZ LnZ (joint = LnZ_first + LnZ_last, independent sub-models) ───
    lnz_first, _ = inference_utils.run_morphz(
        linear_model, samples_first, O_PARAMS, kw_first,
        out_path=f'{OUTDIR}/morphz_first_sr{shear_rate:.4f}',
    )
    lnz_last, _ = inference_utils.run_morphz(
        linear_model, samples_last, O_PARAMS, kw_last,
        out_path=f'{OUTDIR}/morphz_last_sr{shear_rate:.4f}',
    )
    lnz_joint = lnz_first + lnz_last   # independent models → sum in log space
    results[shear_rate]['lnz_first'] = lnz_first
    results[shear_rate]['lnz_last']  = lnz_last
    results[shear_rate]['lnz']       = lnz_joint
    print(f"  LnZ first: {lnz_first:.3f}  last: {lnz_last:.3f}  joint: {lnz_joint:.3f}")

# ============================================================
# 4) Plot results
# ============================================================

# Summary plot of gel points vs shear rate
gel_means   = [results[sr]['gel_mean']    for sr in shear_rates]
gel_ci_low  = [results[sr]['gel_ci'][0]   for sr in shear_rates]
gel_ci_high = [results[sr]['gel_ci'][1]   for sr in shear_rates]

utils.plot_gel_point_vs_shear_rate(
    shear_rates, gel_means, gel_ci_low, gel_ci_high,
    title='Gel Point vs Shear Rate\n(Original Method: Intersection of Two Power Laws in Log-Log Space)',
    outpath=f'{OUTDIR}/gel_point_vs_shear_rate.png',
    gp_min=GP_MIN, gp_max=GP_MAX,
)
print(f"\nSaved: {OUTDIR}/gel_point_vs_shear_rate.png")

# Individual fits (log-log axes)
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.ravel()

log_c_grid = jnp.linspace(
    float(jnp.log(jnp.array(concentrations).min())) - 0.1,
    float(jnp.log(jnp.array(concentrations).max())) + 0.1,
    300,
)
c_grid = jnp.exp(log_c_grid)

for idx, shear_rate in enumerate(shear_rates):
    ax  = axes[idx]
    res = results[shear_rate]
    sf  = res['samples_first']
    sl  = res['samples_last']

    # Posterior predictive in original scale
    # Compute statistics in log space, then exponentiate — keeps lines straight in log-log
    log_y_first = sf['intercept'][:, None] + sf['slope'][:, None] * log_c_grid[None, :]
    log_y_last  = sl['intercept'][:, None] + sl['slope'][:, None] * log_c_grid[None, :]

    y_first_mean   = jnp.exp(jnp.mean(log_y_first, axis=0))
    y_first_ci_low = jnp.exp(jnp.quantile(log_y_first, 0.05, axis=0))
    y_first_ci_hi  = jnp.exp(jnp.quantile(log_y_first, 0.95, axis=0))

    y_last_mean   = jnp.exp(jnp.mean(log_y_last, axis=0))
    y_last_ci_low = jnp.exp(jnp.quantile(log_y_last, 0.05, axis=0))
    y_last_ci_hi  = jnp.exp(jnp.quantile(log_y_last, 0.95, axis=0))

    ax.scatter(res['x_first'], res['y_first'], s=80, alpha=0.8,
               color='blue', zorder=5, label='High conc (first 4)')
    ax.scatter(res['x_last'],  res['y_last'],  s=80, alpha=0.8,
               color='red',  zorder=5, label='Low conc (last 4)')

    ax.fill_between(c_grid, y_first_ci_low, y_first_ci_hi, alpha=0.2, color='blue')
    ax.fill_between(c_grid, y_last_ci_low,  y_last_ci_hi,  alpha=0.2, color='red')
    ax.plot(c_grid, y_first_mean, 'b-', linewidth=2.5, label='High conc model')
    ax.plot(c_grid, y_last_mean,  'r-', linewidth=2.5, label='Low conc model')

    # Gel point
    gel_ci_lo, gel_ci_hi = res['gel_ci']
    log_gel_y = float(jnp.mean(sf['intercept'])) + float(jnp.mean(sf['slope'])) * np.log(res['gel_mean'])
    gel_y = np.exp(log_gel_y)

    ax.axvspan(gel_ci_lo, gel_ci_hi, alpha=0.2, color='green', label='Gel point 90% CI')
    ax.axvline(res['gel_mean'], color='green', linestyle='--', linewidth=2, alpha=0.8)
    ax.scatter([res['gel_mean']], [gel_y], s=200, marker='*',
               color='green', edgecolors='black', linewidth=1.5,
               label=f'GP: {res["gel_mean"]:.2f} wt%', zorder=10)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(1e-3, 1e1)
    ax.set_ylim(1e-1, 1e3)
    ax.set_xlabel('Concentration (wt%)', fontsize=10)
    ax.set_ylabel('Nsp', fontsize=10)
    ax.set_title(f'Shear Rate: {shear_rate:.2f} s⁻¹', fontsize=11)
    ax.legend(fontsize=7, loc='upper left')
    ax.grid(True, alpha=0.3, which='both')

plt.suptitle('Original Method: Power-Law Regression (Log-Log Space)\n'
             'Gel Point = Intersection of High- and Low-Concentration Power Laws',
             fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig(f'{OUTDIR}/individual_fits.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {OUTDIR}/individual_fits.png")

# Gel point distribution plot
utils.plot_gel_point_distributions(
    shear_rates, results,
    outpath=f'{OUTDIR}/gel_point_distributions.png',
    title='Posterior Distribution of Gel Points (Original Method, Log-Log)',
    gp_min=GP_MIN, gp_max=GP_MAX,
    color='green',
)
print(f"Saved: {OUTDIR}/gel_point_distributions.png")

# ============================================================
# 5) Save summary results to CSV
# ============================================================

utils.save_summary_csv(f'{OUTDIR}/gel_point_summary.csv', shear_rates, results)
print(f"Saved: {OUTDIR}/gel_point_summary.csv")

pd.DataFrame({
    'shear_rate': shear_rates,
    'lnz_first':  [results[sr]['lnz_first'] for sr in shear_rates],
    'lnz_last':   [results[sr]['lnz_last']  for sr in shear_rates],
    'lnz_joint':  [results[sr]['lnz']       for sr in shear_rates],
}).to_csv(f'{OUTDIR}/lnz_summary.csv', index=False)
print(f"Saved: {OUTDIR}/lnz_summary.csv")

print("\n" + "="*60)
print("Analysis complete!")
print("="*60)
