"""
Spline-split Bayesian power-law method.

Mirrors the MATLAB approach (Maynard 2023):
  1. Fit an exact cubic spline to log(Nsp) vs log(c)
  2. Peak of the 2nd derivative → automatic dilute/semi-dilute split
  3. Bayesian power-law (linear in log-log) fit to each regime
  4. Gel point = intersection of the two fitted lines

This is original_method.py with a data-driven split instead of
the hardcoded first-4/last-4 partition.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from numpyro.infer.util import log_likelihood
from jax import random
import jax.numpy as jnp
from scipy.interpolate import CubicSpline
import utils
import inference_utils

NSP_DATA  = 'data/CNC_tidy.csv'
CONC_DATA = 'data/CNC_concentrations.csv'
OUTDIR    = 'results/pspline_method'
ORIG_CSV  = 'results/original_method/gel_point_summary.csv'
CP_CSV    = 'results/stickbreak_method/gel_point_summary.csv'

GP_MIN = 1.28   # wt%
GP_MAX = 4.22   # wt%

NUM_WARMUP  = 1000
NUM_SAMPLES = 2000
NUM_CHAINS  = 1
RNG_SEED    = 42
N_GRID      = 500

os.makedirs(OUTDIR, exist_ok=True)

# ── Data ──────────────────────────────────────────────────────────────────────

df_nsp  = pd.read_csv(NSP_DATA)
df_conc = pd.read_csv(CONC_DATA)

agg_stats = (df_nsp
             .groupby(['concentration', 'shear_rate'])['Nsp']
             .agg(['mean', 'std'])
             .reset_index()
             .rename(columns={'mean': 'Nsp', 'std': 'Nsp_std'}))
agg_stats['Nsp_std'] = agg_stats['Nsp_std'].fillna(0.0)

shear_rates = np.sort(agg_stats['shear_rate'].unique())

# ── Spline split ──────────────────────────────────────────────────────────────

def find_spline_split(log_c, log_eta, n_grid=N_GRID):
    """
    Fit an exact cubic spline through (log_c, log_eta) and return
    the log-concentration at which the 2nd derivative is maximum.

    Returns
    -------
    split_log_c : float
    x_grid      : (n_grid,) fine log-c grid
    y_spline    : (n_grid,) spline values on grid
    d2          : (n_grid,) 2nd derivative on grid
    """
    cs          = CubicSpline(log_c, log_eta)
    x_grid      = np.linspace(log_c.min(), log_c.max(), n_grid)
    y_spline    = cs(x_grid)
    d2          = cs(x_grid, 2)
    split_log_c = x_grid[np.argmax(d2)]
    return split_log_c, x_grid, y_spline, d2


def bootstrap_d2_gel_point(log_c, log_eta, log_eta_std, n_boot=2000, n_grid=N_GRID):
    """
    Bootstrap uncertainty on the d2-peak gel point.

    For each bootstrap draw, perturb log_eta by its measurement noise,
    refit the cubic spline, and record where d2 peaks.  This propagates
    measurement uncertainty through the spline into the gel point estimate,
    mirroring what the MATLAB code does (boundary = d2 peak) but with a
    posterior distribution instead of a point estimate.

    Returns
    -------
    gp_samples : (n_boot,) gel point concentrations in wt%
    """
    x_grid = np.linspace(log_c.min(), log_c.max(), n_grid)
    gp_samples = np.empty(n_boot)
    for i in range(n_boot):
        log_eta_boot = log_eta + np.random.randn(len(log_eta)) * log_eta_std
        cs = CubicSpline(log_c, log_eta_boot)
        d2 = cs(x_grid, 2)
        gp_samples[i] = np.exp(x_grid[np.argmax(d2)])
    return gp_samples


# ── Bayesian model (same as original_method.py) ───────────────────────────────

def linear_model(x, y=None, y_std=None):
    """Bayesian linear regression in log-log space with measurement error."""
    intercept   = numpyro.sample('intercept',   dist.Normal(0., 5.))
    slope       = numpyro.sample('slope',       dist.Normal(1., 2.))
    sigma_model = numpyro.sample('sigma_model', dist.HalfNormal(1.))

    mu = intercept + slope * x
    sigma_total = (jnp.sqrt(sigma_model**2 + y_std**2)
                   if y_std is not None else sigma_model)

    with numpyro.plate('data', len(x)):
        numpyro.sample('obs', dist.Normal(mu, sigma_total), obs=y)


def run_inference(rng_key, x, y, y_std=None):
    kernel = NUTS(linear_model)
    mcmc   = MCMC(kernel, num_warmup=NUM_WARMUP, num_samples=NUM_SAMPLES,
                  num_chains=NUM_CHAINS, progress_bar=False)
    mcmc.run(rng_key, x=x, y=y, y_std=y_std)
    return mcmc


def find_intersection(s1, s2):
    """Intersection of two log-log lines → log(c*)."""
    slope_diff = s1['slope'] - s2['slope']
    return jnp.where(
        jnp.abs(slope_diff) > 1e-10,
        (s2['intercept'] - s1['intercept']) / slope_diff,
        jnp.nan,
    )


# ── Main loop ─────────────────────────────────────────────────────────────────

rng_key = random.PRNGKey(RNG_SEED)
results = {}

for shear_rate in shear_rates:
    print(f"\n{'='*60}")
    print(f"Shear rate: {shear_rate:.4f} s⁻¹")

    df_sr = (agg_stats[agg_stats['shear_rate'] == shear_rate]
             .query('concentration > 0 and Nsp > 0')
             .sort_values('concentration'))

    log_c       = np.log(df_sr['concentration'].values)
    log_eta     = np.log(df_sr['Nsp'].values)
    log_eta_std = np.clip(df_sr['Nsp_std'].values / df_sr['Nsp'].values, 0.01, None)

    # ── 1. Spline → split point + bootstrap d2 gel point ──────────────────
    split_log_c, x_grid, y_spline, d2 = find_spline_split(log_c, log_eta)
    split_c = float(np.exp(split_log_c))
    print(f"  Spline split: {split_c:.3f} wt%  "
          f"(d2 peak at log(c) = {split_log_c:.3f})")

    # Bootstrap: perturb Nsp within measurement noise, re-find d2 peak
    d2_gp_samples = bootstrap_d2_gel_point(log_c, log_eta, log_eta_std)
    d2_gp_valid   = d2_gp_samples[(d2_gp_samples >= GP_MIN) & (d2_gp_samples <= GP_MAX)]
    d2_gel_mean   = float(np.mean(d2_gp_valid))   if len(d2_gp_valid) > 0 else np.nan
    d2_gel_std    = float(np.std(d2_gp_valid))    if len(d2_gp_valid) > 0 else np.nan
    d2_gel_ci     = (float(np.quantile(d2_gp_valid, 0.05)),
                     float(np.quantile(d2_gp_valid, 0.95))) if len(d2_gp_valid) > 0 else (np.nan, np.nan)
    print(f"  d2 gel point: {d2_gel_mean:.3f} ± {d2_gel_std:.3f} wt%  "
          f"90%CI=[{d2_gel_ci[0]:.3f}, {d2_gel_ci[1]:.3f}]")

    # ── 2. Partition data ──────────────────────────────────────────────────
    dil_mask = log_c <= split_log_c
    sem_mask = log_c >  split_log_c

    if dil_mask.sum() < 2 or sem_mask.sum() < 2:
        print("  WARNING: fewer than 2 points in one regime — skipping")
        continue

    print(f"  Dilute: {dil_mask.sum()} pts, Semi-dilute: {sem_mask.sum()} pts")

    x_dil = jnp.array(log_c[dil_mask]);    y_dil = jnp.array(log_eta[dil_mask])
    s_dil = jnp.array(log_eta_std[dil_mask])
    x_sem = jnp.array(log_c[sem_mask]);    y_sem = jnp.array(log_eta[sem_mask])
    s_sem = jnp.array(log_eta_std[sem_mask])

    # ── 3. Bayesian power-law fits ─────────────────────────────────────────
    rng_key, k1, k2 = random.split(rng_key, 3)
    mcmc_dil = run_inference(k1, x_dil, y_dil, y_std=s_dil)
    mcmc_sem = run_inference(k2, x_sem, y_sem, y_std=s_sem)
    samp_dil = mcmc_dil.get_samples()
    samp_sem = mcmc_sem.get_samples()

    # ── 4. Gel point = intersection ────────────────────────────────────────
    log_c_gel   = find_intersection(samp_dil, samp_sem)
    c_gel       = jnp.exp(log_c_gel[~jnp.isnan(log_c_gel)])
    c_gel_valid = c_gel[(c_gel >= GP_MIN) & (c_gel <= GP_MAX)]

    if len(c_gel_valid) == 0:
        print("  WARNING: no intersection in physical range")
        continue

    gel_mean   = float(jnp.mean(c_gel_valid))
    gel_median = float(jnp.median(c_gel_valid))
    gel_std    = float(jnp.std(c_gel_valid))
    gel_ci     = (float(jnp.quantile(c_gel_valid, 0.05)),
                  float(jnp.quantile(c_gel_valid, 0.95)))

    ar_samples = 3.19 * jnp.power(c_gel_valid, -0.58)
    ar_mean    = float(jnp.mean(ar_samples))
    ar_median  = float(jnp.median(ar_samples))
    ar_std     = float(jnp.std(ar_samples))
    ar_ci      = (float(jnp.quantile(ar_samples, 0.05)),
                  float(jnp.quantile(ar_samples, 0.95)))

    print(f"  Gel point:    {gel_mean:.3f} ± {gel_std:.3f} wt%  "
          f"90%CI=[{gel_ci[0]:.3f}, {gel_ci[1]:.3f}]")
    print(f"  Aspect ratio: {ar_mean:.1f} ± {ar_std:.1f}  "
          f"90%CI=[{ar_ci[0]:.1f}, {ar_ci[1]:.1f}]")

    results[shear_rate] = {
        'log_c': log_c, 'log_eta': log_eta,
        'c_data': np.exp(log_c), 'eta_data': np.exp(log_eta),
        'log_eta_std': log_eta_std,
        'split_c': split_c, 'split_log_c': split_log_c,
        'x_grid': x_grid, 'y_spline': y_spline, 'd2': d2,
        'dil_mask': dil_mask, 'sem_mask': sem_mask,
        'samp_dil': samp_dil, 'samp_sem': samp_sem,
        # Gel point: intersection of two power laws (primary)
        'gp_samples': np.array(c_gel_valid),
        'gel_mean': gel_mean, 'gel_median': gel_median,
        'gel_std': gel_std, 'gel_ci': gel_ci,
        # Gel point: d2 peak of spline (bootstrap) — like MATLAB's boundary_log
        'd2_gp_samples': d2_gp_valid,
        'd2_gel_mean': d2_gel_mean, 'd2_gel_std': d2_gel_std, 'd2_gel_ci': d2_gel_ci,
        'ar_samples': np.array(ar_samples),
        'ar_mean': ar_mean, 'ar_median': ar_median,
        'ar_std': ar_std, 'ar_ci': ar_ci,
    }

# ── Plots ─────────────────────────────────────────────────────────────────────

valid_srs = list(results.keys())

# Plot 1: Individual fits with split and gel point
fig, axes = plt.subplots(2, 4, figsize=(24, 12))
axes = axes.ravel()

for idx, shear_rate in enumerate(valid_srs):
    ax  = axes[idx]
    res = results[shear_rate]
    sd, ss = res['samp_dil'], res['samp_sem']

    for mask_g, samp, color, label in [
        (res['x_grid'] <= res['split_log_c'], sd, 'steelblue', 'Dilute'),
        (res['x_grid'] >  res['split_log_c'], ss, 'tomato',    'Semi-dilute'),
    ]:
        xg = jnp.array(res['x_grid'][mask_g])
        if len(xg) == 0:
            continue
        mu      = samp['intercept'][:, None] + samp['slope'][:, None] * xg[None, :]
        mn      = jnp.exp(jnp.mean(mu, axis=0))
        ci_lo   = jnp.exp(jnp.quantile(mu, 0.05, axis=0))
        ci_hi   = jnp.exp(jnp.quantile(mu, 0.95, axis=0))
        ax.plot(np.exp(xg), mn, color=color, linewidth=2.5)
        ax.fill_between(np.exp(xg), ci_lo, ci_hi, alpha=0.2, color=color, label=label)

    ax.scatter(res['c_data'][res['dil_mask']], res['eta_data'][res['dil_mask']],
               s=80, color='steelblue', zorder=5)
    ax.scatter(res['c_data'][res['sem_mask']], res['eta_data'][res['sem_mask']],
               s=80, color='tomato', zorder=5)
    ax.axvline(res['split_c'],    color='gray',  linestyle=':',  linewidth=1.5,
               label=f"Split: {res['split_c']:.2f}")
    ax.axvline(res['gel_mean'],   color='green', linestyle='--', linewidth=2,
               label=f"GP: {res['gel_mean']:.2f}")
    ax.axvspan(res['gel_ci'][0],  res['gel_ci'][1], alpha=0.15, color='green')
    ax.axvspan(GP_MIN, GP_MAX,    alpha=0.08, color='gold')

    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(1e-3, 1e1); ax.set_ylim(1e-1, 1e3)
    ax.set_xlabel('Concentration (wt%)', fontsize=10)
    ax.set_ylabel('Nsp', fontsize=10)
    ax.set_title(f'SR: {shear_rate:.2f} s⁻¹', fontsize=11)
    ax.legend(fontsize=7, loc='upper left')
    ax.grid(True, alpha=0.3, which='both')

plt.suptitle('Spline-split Bayesian power-law — Individual fits', fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(f'{OUTDIR}/individual_fits.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {OUTDIR}/individual_fits.png")

# Plot 2: Spline + 2nd derivative (diagnostic)
fig, axes = plt.subplots(2, 4, figsize=(24, 12))
axes = axes.ravel()

for idx, shear_rate in enumerate(valid_srs):
    ax   = axes[idx]
    res  = results[shear_rate]
    c_grid = np.exp(res['x_grid'])

    ax.scatter(res['c_data'], res['eta_data'], s=60, color='black', zorder=5)
    ax.plot(c_grid, np.exp(res['y_spline']), color='steelblue', linewidth=2,
            label='Cubic spline')
    ax.axvline(res['split_c'], color='gray',  linestyle=':',  linewidth=1.5,
               label=f"Split: {res['split_c']:.2f}")
    ax.axvline(res['gel_mean'], color='green', linestyle='--', linewidth=2,
               label=f"GP: {res['gel_mean']:.2f}")
    ax.axvspan(GP_MIN, GP_MAX, alpha=0.08, color='gold')

    ax2 = ax.twinx()
    ax2.plot(c_grid, res['d2'], color='orange', linewidth=1.5, linestyle='--',
             alpha=0.7, label='d²')
    ax2.axhline(0, color='orange', linewidth=0.5, linestyle=':')
    ax2.set_ylabel('d²(log Nsp)/d(log c)²', color='orange', fontsize=8)
    ax2.tick_params(axis='y', labelcolor='orange')

    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(1e-3, 1e1); ax.set_ylim(1e-1, 1e3)
    ax.set_xlabel('Concentration (wt%)', fontsize=10)
    ax.set_ylabel('Nsp', fontsize=10)
    ax.set_title(f'SR: {shear_rate:.2f} s⁻¹', fontsize=11)
    ax.legend(fontsize=7, loc='upper left')
    ax.grid(True, alpha=0.3, which='both')

plt.suptitle('Cubic spline and 2nd derivative (split detection)', fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(f'{OUTDIR}/spline_d2.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {OUTDIR}/spline_d2.png")

# Plot 3: Gel point distributions
utils.plot_gel_point_distributions(
    valid_srs, results,
    outpath=f'{OUTDIR}/gel_point_distributions.png',
    title='Spline-split method — Gel Point Posterior Distributions',
    gp_min=GP_MIN, gp_max=GP_MAX, color='steelblue',
)
print(f"Saved: {OUTDIR}/gel_point_distributions.png")

# Plot 4: Comparison of both gel point definitions vs shear rate
fig, ax = plt.subplots(figsize=(11, 6))

# Intersection-based
int_means  = np.array([results[sr]['gel_mean']  for sr in valid_srs])
int_ci_low = np.array([results[sr]['gel_ci'][0] for sr in valid_srs])
int_ci_hi  = np.array([results[sr]['gel_ci'][1] for sr in valid_srs])
ax.fill_between(valid_srs, int_ci_low, int_ci_hi, alpha=0.2, color='steelblue')
ax.plot(valid_srs, int_means, 'o-', color='steelblue', linewidth=2, markersize=8,
        label='Power-law intersection (Bayesian)')

# d2-peak-based (bootstrap)
d2_means  = np.array([results[sr]['d2_gel_mean']  for sr in valid_srs])
d2_ci_low = np.array([results[sr]['d2_gel_ci'][0] for sr in valid_srs])
d2_ci_hi  = np.array([results[sr]['d2_gel_ci'][1] for sr in valid_srs])
ax.fill_between(valid_srs, d2_ci_low, d2_ci_hi, alpha=0.2, color='mediumpurple')
ax.plot(valid_srs, d2_means, 's--', color='mediumpurple', linewidth=2, markersize=8,
        label='d² peak of spline (bootstrap) — MATLAB method')

# Original method comparison
if os.path.exists(ORIG_CSV):
    df_orig = pd.read_csv(ORIG_CSV)
    ax.fill_between(df_orig['shear_rate'],
                    df_orig['gel_point_ci_low'], df_orig['gel_point_ci_high'],
                    alpha=0.12, color='tomato')
    ax.plot(df_orig['shear_rate'], df_orig['gel_point_mean'], '^:',
            color='tomato', linewidth=2, markersize=8, label='Original (fixed split)')

ax.axhspan(GP_MIN, GP_MAX, color='gold', alpha=0.12, label='Physical GP range')
ax.set_xscale('log')
ax.set_xlabel('Shear Rate (s⁻¹)', fontsize=12)
ax.set_ylabel('Gel Point (wt%)', fontsize=12)
ax.set_title('Gel Point vs Shear Rate — Two spline-based definitions', fontsize=13)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{OUTDIR}/gel_point_vs_shear_rate.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {OUTDIR}/gel_point_vs_shear_rate.png")

# ── CSV ───────────────────────────────────────────────────────────────────────

utils.save_summary_csv(f'{OUTDIR}/gel_point_summary.csv', valid_srs, results)
print(f"Saved: {OUTDIR}/gel_point_summary.csv")
print("\nDone!")
