"""
Model comparison: Fixed-cutpoint (M1) vs Learned-changepoint (M2)

Both models use the same broken-stick formulation in log-log space:
  log(Nsp) = beta0 + beta1*log(c) + beta2*max(log(c)-tau, 0) + eps

M1 (fixed_cp):    tau fixed at the midpoint (in log space) between the 4th and 5th
                  highest concentrations — the split used by the original method.

M2 (changepoint): tau ~ Uniform(log GP_MIN, log GP_MAX) — same as stickbreak_method.py.

Model comparison methods
------------------------
1. ArviZ PSIS-LOO-CV  — ELPD comparison per shear rate + combined table.
2. MorphZ LnZ         — log marginal likelihood via bridge sampling.
3. Bayes factor       — BF = exp(LnZ_M2 - LnZ_M1); BF > 1 favours M2.

Outputs (results/model_comparison/)
------------------------------------
- m1_sr<rate>.nc / m2_sr<rate>.nc     : ArviZ InferenceData netCDF files
- morphz_m1_<rate>/ morphz_m2_<rate>/ : MorphZ artefacts
- loo_comparison.csv                   : ELPD table
- lnz_bayes_factor.csv                 : LnZ + Bayes factor table
- loo_comparison.png                   : ELPD bar chart
- bayes_factor.png                     : Bayes factor plot
- diagnostics_sr<rate>.png             : ArviZ trace + energy per shear rate
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
from jax import random
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, Predictive
from numpyro.infer.util import log_likelihood
import arviz as az
import inference_utils

# ── Config ────────────────────────────────────────────────────────────────────

NSP_DATA  = 'data/CNC_tidy.csv'
CONC_DATA = 'data/CNC_concentrations.csv'
OUTDIR    = 'results/model_comparison'

GP_MIN = 1.28   # wt%
GP_MAX = 4.22   # wt%

NUM_WARMUP  = 1000
NUM_SAMPLES = 2000
NUM_CHAINS  = 1
RNG_SEED    = 42

MORPHZ_N_RESAMPLES = 1000
MORPHZ_N_EST       = 3
MORPHZ_THIN        = 2

os.makedirs(OUTDIR, exist_ok=True)

# ── Data ──────────────────────────────────────────────────────────────────────

df_nsp  = pd.read_csv(NSP_DATA)
df_conc = pd.read_csv(CONC_DATA)

concentrations = np.sort(df_conc['true_concentration'].values)[::-1]
print(f"Concentrations: {concentrations}")

df_agg = (df_nsp
          .groupby(['concentration', 'shear_rate'])['Nsp']
          .mean()
          .reset_index())

shear_rates = np.sort(df_agg['shear_rate'].unique())
print(f"Shear rates: {shear_rates}")

# Fixed-cutpoint: midpoint in log space between 4th and 5th highest concentrations
first_4 = concentrations[:4]
rest    = concentrations[4:]
fixed_tau_log = 0.5 * (np.log(first_4[-1]) + np.log(rest[0]))
print(f"Fixed tau (log space): {fixed_tau_log:.4f}  →  {np.exp(fixed_tau_log):.4f} wt%")

# ── Models ────────────────────────────────────────────────────────────────────

def fixed_cp_model(log_c, tau_fixed, log_eta=None):
    """M1: broken-stick in log-log space, change point FIXED."""
    beta0 = numpyro.sample('beta0', dist.Normal(0., 5.))
    beta1 = numpyro.sample('beta1', dist.Normal(1., 2.))
    beta2 = numpyro.sample('beta2', dist.HalfNormal(3.))   # semi-dilute slope must be steeper
    sigma = numpyro.sample('sigma', dist.HalfNormal(1.))
    hinge = jnp.maximum(log_c - tau_fixed, 0.)
    mu    = beta0 + beta1 * log_c + beta2 * hinge
    with numpyro.plate('data', len(log_c)):
        numpyro.sample('obs', dist.Normal(mu, sigma), obs=log_eta)


def changepoint_model(log_c, log_eta=None):
    """M2: broken-stick in log-log space, change point INFERRED."""
    tau   = numpyro.sample('tau',   dist.Uniform(jnp.log(GP_MIN), jnp.log(GP_MAX)))
    beta0 = numpyro.sample('beta0', dist.Normal(0., 5.))
    beta1 = numpyro.sample('beta1', dist.Normal(1., 2.))
    beta2 = numpyro.sample('beta2', dist.HalfNormal(3.))
    sigma = numpyro.sample('sigma', dist.HalfNormal(1.))
    hinge = jnp.maximum(log_c - tau, 0.)
    mu    = beta0 + beta1 * log_c + beta2 * hinge
    numpyro.deterministic('gel_point', jnp.exp(tau))
    with numpyro.plate('data', len(log_c)):
        numpyro.sample('obs', dist.Normal(mu, sigma), obs=log_eta)


# ── Helpers ───────────────────────────────────────────────────────────────────

def run_mcmc(model, rng_key, **kwargs):
    mcmc = MCMC(NUTS(model), num_warmup=NUM_WARMUP, num_samples=NUM_SAMPLES,
                num_chains=NUM_CHAINS, progress_bar=False)
    mcmc.run(rng_key, **kwargs)
    return mcmc


def run_morphz(model, latent_samples, param_names, model_kwargs, out_path):
    return inference_utils.run_morphz(
        model, latent_samples, param_names, model_kwargs, out_path,
        n_resamples=MORPHZ_N_RESAMPLES,
        n_estimations=MORPHZ_N_EST,
        thin=MORPHZ_THIN,
    )


# ── Main loop ─────────────────────────────────────────────────────────────────

rng_key  = random.PRNGKey(RNG_SEED)
results  = {}

M1_PARAMS = ['beta0', 'beta1', 'beta2', 'sigma']
M2_PARAMS = ['tau', 'beta0', 'beta1', 'beta2', 'sigma']

for shear_rate in shear_rates:
    print(f"\n{'='*60}")
    print(f"Shear rate: {shear_rate:.4f} s⁻¹")
    print(f"{'='*60}")

    df_sr = df_agg[df_agg['shear_rate'] == shear_rate].copy()
    df_sr = df_sr[df_sr['concentration'].isin(concentrations)].sort_values('concentration')
    df_sr = df_sr[(df_sr['Nsp'] > 0) & (df_sr['concentration'] > 0)]

    log_c   = jnp.array(np.log(df_sr['concentration'].values))
    log_eta = jnp.array(np.log(df_sr['Nsp'].values))
    n_obs   = len(log_c)
    print(f"  Observations: {n_obs}")

    # ── M1: fixed cutpoint ────────────────────────────────────────────────────
    rng_key, subkey = random.split(rng_key)
    mcmc_m1  = run_mcmc(fixed_cp_model, subkey,
                        log_c=log_c, tau_fixed=float(fixed_tau_log), log_eta=log_eta)
    samps_m1 = mcmc_m1.get_samples()

    m1_kwargs = {'log_c': log_c, 'tau_fixed': float(fixed_tau_log), 'log_eta': log_eta}
    ll_m1 = log_likelihood(fixed_cp_model, samps_m1, **m1_kwargs)   # {'obs': (N, n_obs)}

    nc_m1    = f'{OUTDIR}/m1_sr{shear_rate:.4f}.nc'
    idata_m1 = inference_utils.save_idata(mcmc_m1, ll_m1, nc_m1)
    print(f"  Saved: {nc_m1}")

    loo_m1 = az.loo(idata_m1)
    print(f"  M1 ELPD-LOO: {float(loo_m1.elpd):.3f} ± {float(loo_m1.se):.3f}")

    lnz_m1, lnz_m1_all = run_morphz(
        fixed_cp_model,
        {k: samps_m1[k] for k in M1_PARAMS},
        M1_PARAMS,
        m1_kwargs,
        f'{OUTDIR}/morphz_m1_{shear_rate:.4f}',
    )
    print(f"  M1 LnZ: {lnz_m1:.3f}  (estimates: {[f'{v:.3f}' for v in lnz_m1_all]})")

    # ── M2: learned changepoint ───────────────────────────────────────────────
    rng_key, subkey = random.split(rng_key)
    mcmc_m2  = run_mcmc(changepoint_model, subkey, log_c=log_c, log_eta=log_eta)
    samps_m2 = mcmc_m2.get_samples()

    # Exclude deterministic site 'gel_point' from log_likelihood call
    samps_m2_latent = {k: v for k, v in samps_m2.items() if k != 'gel_point'}
    m2_kwargs = {'log_c': log_c, 'log_eta': log_eta}
    ll_m2 = log_likelihood(changepoint_model, samps_m2_latent, **m2_kwargs)

    nc_m2    = f'{OUTDIR}/m2_sr{shear_rate:.4f}.nc'
    idata_m2 = inference_utils.save_idata(mcmc_m2, ll_m2, nc_m2)
    print(f"  Saved: {nc_m2}")

    loo_m2 = az.loo(idata_m2)
    print(f"  M2 ELPD-LOO: {float(loo_m2.elpd):.3f} ± {float(loo_m2.se):.3f}")

    lnz_m2, lnz_m2_all = run_morphz(
        changepoint_model,
        {k: samps_m2[k] for k in M2_PARAMS},
        M2_PARAMS,
        m2_kwargs,
        f'{OUTDIR}/morphz_m2_{shear_rate:.4f}',
    )
    print(f"  M2 LnZ: {lnz_m2:.3f}  (estimates: {[f'{v:.3f}' for v in lnz_m2_all]})")

    # ── Bayes factor ──────────────────────────────────────────────────────────
    log_bf = lnz_m2 - lnz_m1
    bf     = float(np.exp(log_bf))
    print(f"  log BF (M2/M1): {log_bf:.3f}  BF: {bf:.3f}  "
          f"({'M2 preferred' if bf > 1 else 'M1 preferred'})")

    results[shear_rate] = dict(
        loo_m1=loo_m1, loo_m2=loo_m2,
        lnz_m1=lnz_m1, lnz_m1_all=lnz_m1_all,
        lnz_m2=lnz_m2, lnz_m2_all=lnz_m2_all,
        log_bf=log_bf, bf=bf,
        samps_m2=samps_m2,        # keep for gel point summary
    )

# ── Save comparison tables ────────────────────────────────────────────────────

loo_rows = []
lnz_rows = []

for sr in shear_rates:
    r = results[sr]
    loo_rows.append({
        'shear_rate':  sr,
        'elpd_loo_m1': float(r['loo_m1'].elpd),
        'se_m1':       float(r['loo_m1'].se),
        'p_loo_m1':    float(r['loo_m1'].p),
        'elpd_loo_m2': float(r['loo_m2'].elpd),
        'se_m2':       float(r['loo_m2'].se),
        'p_loo_m2':    float(r['loo_m2'].p),
        'delta_elpd':  float(r['loo_m2'].elpd) - float(r['loo_m1'].elpd),
    })
    lnz_rows.append({
        'shear_rate': sr,
        'lnz_m1':     r['lnz_m1'],
        'lnz_m2':     r['lnz_m2'],
        'log_bf':     r['log_bf'],
        'bf':         r['bf'],
    })

df_loo = pd.DataFrame(loo_rows)
df_lnz = pd.DataFrame(lnz_rows)

df_loo.to_csv(f'{OUTDIR}/loo_comparison.csv', index=False)
df_lnz.to_csv(f'{OUTDIR}/lnz_bayes_factor.csv', index=False)
print(f"\nSaved: {OUTDIR}/loo_comparison.csv")
print(f"Saved: {OUTDIR}/lnz_bayes_factor.csv")

# ── Print summary table ───────────────────────────────────────────────────────

print("\n" + "="*90)
print("SUMMARY: LOO-CV and Bayes Factor Comparison")
print("="*90)
print(f"{'Shear Rate':>12} | "
      f"{'ELPD M1':>9} {'ELPD M2':>9} {'ΔELPD':>8} | "
      f"{'LnZ M1':>9} {'LnZ M2':>9} {'log BF':>8} {'BF':>8} | Verdict")
print("-"*90)

for sr in shear_rates:
    r = results[sr]
    elpd1 = float(r['loo_m1'].elpd)
    elpd2 = float(r['loo_m2'].elpd)
    de    = elpd2 - elpd1
    verdict = "M2>M1" if r['bf'] > 3 else ("M1>M2" if r['bf'] < 1/3 else "~tie")
    print(f"{sr:>12.4f} | "
          f"{elpd1:>9.3f} {elpd2:>9.3f} {de:>+8.3f} | "
          f"{r['lnz_m1']:>9.3f} {r['lnz_m2']:>9.3f} "
          f"{r['log_bf']:>+8.3f} {r['bf']:>8.2f} | {verdict}")

print("-"*90)
print(f"\nM1 = fixed change point at {np.exp(fixed_tau_log):.3f} wt%")
print(f"M2 = learned change point ~ Uniform({GP_MIN}, {GP_MAX}) wt%")
print(f"\nBayes factor interpretation: BF>3 = moderate M2 evidence, "
      f"BF>10 = strong, BF>100 = decisive")

# ── Plots ─────────────────────────────────────────────────────────────────────

# -- 1. LOO comparison bar chart
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
x      = np.arange(len(shear_rates))
width  = 0.35
elpds1 = [float(results[sr]['loo_m1'].elpd) for sr in shear_rates]
elpds2 = [float(results[sr]['loo_m2'].elpd) for sr in shear_rates]
ses1   = [float(results[sr]['loo_m1'].se) for sr in shear_rates]
ses2   = [float(results[sr]['loo_m2'].se) for sr in shear_rates]

bars1 = ax.bar(x - width/2, elpds1, width, yerr=ses1, capsize=4,
               color='coral', alpha=0.8, label='M1 (fixed CP)')
bars2 = ax.bar(x + width/2, elpds2, width, yerr=ses2, capsize=4,
               color='steelblue', alpha=0.8, label='M2 (learned CP)')
ax.set_xticks(x)
ax.set_xticklabels([f'{sr:.2f}' for sr in shear_rates], rotation=45, ha='right')
ax.set_xlabel('Shear Rate (s⁻¹)')
ax.set_ylabel('ELPD-LOO')
ax.set_title('PSIS-LOO Comparison')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# -- 2. ΔELPD (M2 - M1)
ax = axes[1]
delta_elpds = [float(results[sr]['loo_m2'].elpd) - float(results[sr]['loo_m1'].elpd)
               for sr in shear_rates]
colors = ['steelblue' if d > 0 else 'coral' for d in delta_elpds]
ax.bar(x, delta_elpds, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
ax.axhline(0, color='black', linewidth=1.5)
ax.set_xticks(x)
ax.set_xticklabels([f'{sr:.2f}' for sr in shear_rates], rotation=45, ha='right')
ax.set_xlabel('Shear Rate (s⁻¹)')
ax.set_ylabel('ΔELPD-LOO  (M2 − M1)')
ax.set_title('LOO Difference (positive = M2 better)')
ax.grid(True, alpha=0.3, axis='y')

plt.suptitle('LOO-CV Model Comparison: Fixed vs Learned Change Point', fontsize=13)
plt.tight_layout()
plt.savefig(f'{OUTDIR}/loo_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {OUTDIR}/loo_comparison.png")

# -- 3. LnZ and Bayes factor
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
lnzs_m1 = [results[sr]['lnz_m1'] for sr in shear_rates]
lnzs_m2 = [results[sr]['lnz_m2'] for sr in shear_rates]
ax.plot(shear_rates, lnzs_m1, 'o-', color='coral',    linewidth=2, markersize=7, label='M1 (fixed CP)')
ax.plot(shear_rates, lnzs_m2, 's-', color='steelblue', linewidth=2, markersize=7, label='M2 (learned CP)')
ax.set_xscale('log')
ax.set_xlabel('Shear Rate (s⁻¹)')
ax.set_ylabel('Log Marginal Likelihood (LnZ)')
ax.set_title('MorphZ Log Evidence')
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[1]
log_bfs = [results[sr]['log_bf'] for sr in shear_rates]
bfs     = [results[sr]['bf']     for sr in shear_rates]
bar_colors = ['steelblue' if lb > 0 else 'coral' for lb in log_bfs]
ax.bar(np.arange(len(shear_rates)), log_bfs, color=bar_colors, alpha=0.8,
       edgecolor='black', linewidth=0.5)
ax.axhline(0,          color='black',  linewidth=1.5)
ax.axhline(np.log(3),  color='green',  linewidth=1, linestyle='--', label='BF=3  (moderate)')
ax.axhline(np.log(10), color='orange', linewidth=1, linestyle='--', label='BF=10 (strong)')
ax.axhline(-np.log(3), color='green',  linewidth=1, linestyle='--')
ax.axhline(-np.log(10),color='orange', linewidth=1, linestyle='--')
ax.set_xticks(np.arange(len(shear_rates)))
ax.set_xticklabels([f'{sr:.2f}' for sr in shear_rates], rotation=45, ha='right')
ax.set_xlabel('Shear Rate (s⁻¹)')
ax.set_ylabel('log Bayes Factor (M2/M1)')
ax.set_title('Bayes Factor (positive = M2 preferred)')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, axis='y')

plt.suptitle('MorphZ Evidence: Fixed vs Learned Change Point', fontsize=13)
plt.tight_layout()
plt.savefig(f'{OUTDIR}/bayes_factor.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {OUTDIR}/bayes_factor.png")

# -- 4. ArviZ diagnostics (trace + energy) for each shear rate
#    Loads from saved netCDF files to demonstrate the workflow.
print("\nGenerating ArviZ diagnostic plots ...")
for sr in shear_rates:
    nc_m1 = f'{OUTDIR}/m1_sr{sr:.4f}.nc'
    nc_m2 = f'{OUTDIR}/m2_sr{sr:.4f}.nc'

    idata_m1 = az.from_netcdf(nc_m1)
    idata_m2 = az.from_netcdf(nc_m2)

    fig, axes = plt.subplots(2, 4, figsize=(22, 10))

    # M1 Rhat + ESS summary  (top-left 2 cells used as text)
    summ_m1 = az.summary(idata_m1, var_names=M1_PARAMS)
    summ_m2 = az.summary(idata_m2, var_names=M2_PARAMS)

    def rhat_str(summ, param):
        v = summ.loc[param, 'r_hat']
        return f'{v:.3f}' if (v is not None and not np.isnan(v)) else 'N/A (1 chain)'

    # Trace plots — M1
    for i, param in enumerate(['beta0', 'beta1', 'beta2', 'sigma']):
        ax = axes[0, i]
        draws = np.array(idata_m1['posterior'][param]).flatten()
        ax.plot(draws, alpha=0.6, linewidth=0.5, color='coral')
        ax.set_title(f'M1 {param}  R̂={rhat_str(summ_m1, param)}', fontsize=9)
        ax.set_xlabel('Draw')
        ax.grid(True, alpha=0.2)

    # Trace plots — M2 (tau + 3 shared params)
    for i, param in enumerate(['tau', 'beta0', 'beta1', 'sigma']):
        ax = axes[1, i]
        draws = np.array(idata_m2['posterior'][param]).flatten()
        ax.plot(draws, alpha=0.6, linewidth=0.5, color='steelblue')
        ax.set_title(f'M2 {param}  R̂={rhat_str(summ_m2, param)}', fontsize=9)
        ax.set_xlabel('Draw')
        ax.grid(True, alpha=0.2)

    plt.suptitle(f'Trace plots — Shear Rate {sr:.4f} s⁻¹\n'
                 f'M1 (coral) = fixed CP | M2 (blue) = learned CP',
                 fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(f'{OUTDIR}/diagnostics_sr{sr:.4f}.png', dpi=200, bbox_inches='tight')
    plt.close()

print(f"Saved: {OUTDIR}/diagnostics_sr*.png")

print("\n" + "="*60)
print("Model comparison complete!")
print(f"Outputs in: {OUTDIR}/")
print("="*60)
