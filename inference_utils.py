"""
Shared utilities for ArviZ netCDF saving and MorphZ LnZ computation.
Used by original_method.py, stickbreak_method.py, and model_comparison.py.
"""

import numpy as np
import jax
import jax.numpy as jnp
from numpyro.infer.util import log_density
import arviz as az
from morphZ import evidence


# ── ArviZ ─────────────────────────────────────────────────────────────────────

def save_idata(mcmc, log_likelihood_dict, path):
    """Create ArviZ InferenceData from a numpyro MCMC object and save to netCDF."""
    idata = az.from_numpyro(mcmc, log_likelihood=log_likelihood_dict)
    idata.to_netcdf(path)
    return idata


# ── MorphZ ────────────────────────────────────────────────────────────────────

def compute_log_posteriors(model, samples, model_kwargs):
    """Evaluate log joint p(theta_constrained, y) for each posterior sample."""
    kw = jax.tree_util.tree_map(jnp.asarray, model_kwargs)
    n  = len(next(iter(samples.values())))
    lp = np.zeros(n)
    for i in range(n):
        params  = {k: v[i] for k, v in samples.items()}
        lp[i], _ = log_density(model, (), kw, params)
    return lp


def samples_to_matrix(samples, param_names):
    """Stack posterior samples into an (N, d) numpy array."""
    return np.column_stack([
        np.array(samples[k]).reshape(len(samples[k]), -1) for k in param_names
    ])


def build_morphz_log_fn(model, param_names, model_kwargs):
    """Return a callable (1-D numpy array → float) as required by MorphZ."""
    kw = jax.tree_util.tree_map(jnp.asarray, model_kwargs)

    def log_fn(theta):
        params = {name: jnp.array(float(theta[i]))
                  for i, name in enumerate(param_names)}
        lp, _ = log_density(model, (), kw, params)
        return float(lp)

    return log_fn


def run_morphz(model, latent_samples, param_names, model_kwargs, out_path,
               n_resamples=1000, n_estimations=3, thin=2):
    """
    Compute log marginal likelihood (LnZ) via MorphZ bridge sampling.

    Returns
    -------
    mean_lnz : float
    all_estimates : list[float]   — one per n_estimations run
    """
    lp_vals  = compute_log_posteriors(model, latent_samples, model_kwargs)
    post_mat = samples_to_matrix(latent_samples, param_names)
    log_fn   = build_morphz_log_fn(model, param_names, model_kwargs)

    est = evidence(
        post_samples          = post_mat,
        log_posterior_values  = lp_vals,
        log_posterior_function= log_fn,
        n_resamples           = n_resamples,
        thin                  = thin,
        kde_fraction          = 0.6,
        bridge_start_fraction = 0.5,
        morph_type            = 'indep',
        n_estimations         = n_estimations,
        output_path           = out_path,
        verbose               = False,
        plot                  = False,
        show_progress         = False,
    )
    lnz_values = [row[0] for row in est]
    return float(np.mean(lnz_values)), lnz_values
