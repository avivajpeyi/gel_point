"""
Shared utility functions for gel point analysis scripts.
Contains common plotting functions used by original_method.py and stickbreak_method.py.
"""

import matplotlib.pyplot as plt
import numpy as np


def plot_gel_point_vs_shear_rate(shear_rates, gel_means, gel_ci_low, gel_ci_high,
                                   title, outpath, color='steelblue', label='Mean',
                                   additional_data=None, gp_min=None, gp_max=None):
    """
    Plot gel point vs shear rate with confidence intervals.
    
    Parameters
    ----------
    shear_rates : array-like
        Shear rates (x-axis)
    gel_means : array-like
        Mean gel point values
    gel_ci_low : array-like
        Lower 90% CI bounds
    gel_ci_high : array-like
        Upper 90% CI bounds
    title : str
        Plot title
    outpath : str
        Output file path
    color : str, optional
        Color for primary data
    label : str, optional
        Label for primary data
    additional_data : dict, optional
        Additional datasets to overlay. Format:
        {'means': [...], 'ci_low': [...], 'ci_high': [...], 
         'color': 'red', 'label': 'Other'}
    gp_min, gp_max : float, optional
        Physical gel point range to show as shaded region
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Primary data
    ax.fill_between(shear_rates, gel_ci_low, gel_ci_high,
                    alpha=0.3, color=color, label=f'{label} 90% CI')
    ax.plot(shear_rates, gel_means, 'o-', color=color,
            linewidth=2, markersize=8, label=f'{label}')
    
    # Additional data (e.g., comparison with another method)
    if additional_data:
        ax.fill_between(shear_rates,
                        additional_data['ci_low'],
                        additional_data['ci_high'],
                        alpha=0.25, color=additional_data.get('color', 'tomato'),
                        label=f"{additional_data['label']} 90% CI")
        ax.plot(shear_rates, additional_data['means'],
                's--', color=additional_data.get('color', 'tomato'),
                linewidth=2, markersize=8,
                label=f"{additional_data['label']}")
    
    # Physical range
    if gp_min is not None and gp_max is not None:
        ax.axhspan(gp_min, gp_max, color='gold', alpha=0.15,
                   label='Physical GP range')
    
    ax.set_xscale('log')
    ax.set_xlabel('Shear Rate (1/s)', fontsize=12)
    ax.set_ylabel('Gel Point Concentration (wt%)', fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close()


def plot_gel_point_distributions(shear_rates, results, outpath, title,
                                   gp_min=None, gp_max=None, color='green'):
    """
    Plot posterior distributions of gel points for each shear rate.
    
    Parameters
    ----------
    shear_rates : array-like
        Shear rates
    results : dict
        Dictionary with shear_rate -> result_dict mapping.
        Each result_dict must have: 'gp_samples', 'gel_mean', 'gel_ci'
    outpath : str
        Output file path
    title : str
        Suptitle for the figure
    gp_min, gp_max : float, optional
        Physical gel point range to show as shaded region
    color : str, optional
        Histogram color
    """
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.ravel()
    
    for idx, shear_rate in enumerate(shear_rates):
        ax = axes[idx]
        res = results[shear_rate]
        
        # Get samples (key can vary between methods)
        samples = res.get('gp_samples', res.get('x_gel'))
        
        # Histogram
        ax.hist(samples, bins=50, density=True, alpha=0.6,
                color=color, edgecolor='black')
        
        # Mean line
        ax.axvline(res['gel_mean'], color='red', linestyle='--',
                   linewidth=2, label=f"Mean: {res['gel_mean']:.3f}")
        
        # CI lines
        ax.axvline(res['gel_ci'][0], color='orange', linestyle=':',
                   linewidth=2, label='90% CI')
        ax.axvline(res['gel_ci'][1], color='orange', linestyle=':',
                   linewidth=2)
        
        # Physical range
        if gp_min is not None and gp_max is not None:
            ax.axvspan(gp_min, gp_max, color='gold', alpha=0.15,
                       label='Physical range')
        
        ax.set_xlabel('Gel Point Concentration (wt%)', fontsize=10)
        ax.set_ylabel('Posterior Density', fontsize=10)
        ax.set_title(f'Shear Rate: {shear_rate:.2f} 1/s', fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, y=1.00)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close()


def add_gel_point_marker(ax, gel_mean, gel_ci, y_value=None, alpha=0.2):
    """
    Add gel point marker and uncertainty band to an existing axis.
    
    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis to add marker to
    gel_mean : float
        Mean gel point value
    gel_ci : tuple
        (lower, upper) bounds of 90% CI
    y_value : float, optional
        Y-coordinate for star marker. If None, no star is plotted.
    alpha : float, optional
        Transparency for uncertainty band
    """
    gel_ci_low, gel_ci_high = gel_ci
    
    # Shaded band for uncertainty
    ax.axvspan(gel_ci_low, gel_ci_high, alpha=alpha, color='green',
               label='GP 90% CI')
    
    # Mean line
    ax.axvline(gel_mean, color='green', linestyle='--',
               linewidth=2, alpha=0.8)
    
    # Star marker
    if y_value is not None:
        ax.scatter([gel_mean], [y_value], s=200, marker='*',
                   color='green', edgecolors='black', linewidth=1.5,
                   label=f'GP: {gel_mean:.2f}', zorder=10)


def setup_standard_axis(ax, xlabel='Concentration (wt%)', ylabel='Nsp',
                        title='', xscale='linear', yscale='linear',
                        legend=True, grid=True):
    """
    Apply standard formatting to an axis.
    
    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis to format
    xlabel, ylabel : str
        Axis labels
    title : str
        Axis title
    xscale, yscale : str
        'linear' or 'log'
    legend : bool
        Whether to show legend
    grid : bool
        Whether to show grid
    """
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11)
    
    if xscale == 'log':
        ax.set_xscale('log')
    if yscale == 'log':
        ax.set_yscale('log')
    
    if legend:
        ax.legend(fontsize=8, loc='best')
    
    if grid:
        ax.grid(True, alpha=0.3)


def save_summary_csv(outpath, shear_rates, results):
    """
    Save gel point and aspect ratio summary to CSV.
    
    Parameters
    ----------
    outpath : str
        Output CSV file path
    shear_rates : array-like
        Shear rates
    results : dict
        Dictionary with shear_rate -> result_dict mapping.
        Each result_dict must have: 'gel_mean', 'gel_median', 'gel_std', 'gel_ci'
        and optionally 'ar_mean', 'ar_median', 'ar_std', 'ar_ci' for aspect ratio
    """
    import pandas as pd
    
    # Build basic columns
    data = {
        'shear_rate': shear_rates,
        'gel_point_mean': [results[sr]['gel_mean'] for sr in shear_rates],
        'gel_point_median': [results[sr]['gel_median'] for sr in shear_rates],
        'gel_point_std': [results[sr]['gel_std'] for sr in shear_rates],
        'gel_point_ci_low': [results[sr]['gel_ci'][0] for sr in shear_rates],
        'gel_point_ci_high': [results[sr]['gel_ci'][1] for sr in shear_rates],
    }
    
    # Add aspect ratio if available
    if 'ar_mean' in results[shear_rates[0]]:
        data.update({
            'aspect_ratio_mean': [results[sr]['ar_mean'] for sr in shear_rates],
            'aspect_ratio_median': [results[sr]['ar_median'] for sr in shear_rates],
            'aspect_ratio_std': [results[sr]['ar_std'] for sr in shear_rates],
            'aspect_ratio_ci_low': [results[sr]['ar_ci'][0] for sr in shear_rates],
            'aspect_ratio_ci_high': [results[sr]['ar_ci'][1] for sr in shear_rates],
        })
    
    summary_df = pd.DataFrame(data)
    summary_df.to_csv(outpath, index=False)
