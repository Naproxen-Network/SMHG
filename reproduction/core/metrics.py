"""
Evaluation Metrics for SMHG Measure Estimation
===============================================
  - KS statistic
  - Pearson correlation coefficient (PCC)
  - Normalised root mean square error (NRMSE)
  - Kullback–Leibler divergence (KL)
"""

import numpy as np
from scipy.stats import ks_2samp, pearsonr


def ks_stat(true_samples, est_samples):
    """Kolmogorov–Smirnov statistic between two empirical distributions."""
    stat, _ = ks_2samp(true_samples, est_samples)
    return stat


def pcc(true_samples, est_samples, n_grid=200):
    """
    Pearson correlation coefficient between the empirical CDFs
    of the true and estimated samples evaluated on a common grid.
    """
    all_vals = np.concatenate([true_samples, est_samples])
    lo, hi = all_vals.min(), all_vals.max()
    if lo == hi:
        return 1.0
    grid = np.linspace(lo, hi, n_grid)
    ecdf_t = np.searchsorted(np.sort(true_samples), grid, side='right') / len(true_samples)
    ecdf_e = np.searchsorted(np.sort(est_samples), grid, side='right') / len(est_samples)
    r, _ = pearsonr(ecdf_t, ecdf_e)
    return r


def nrmse_val(true_samples, est_samples, n_grid=200):
    """
    Normalised root mean square error between empirical CDFs.
    """
    all_vals = np.concatenate([true_samples, est_samples])
    lo, hi = all_vals.min(), all_vals.max()
    if lo == hi:
        return 0.0
    grid = np.linspace(lo, hi, n_grid)
    ecdf_t = np.searchsorted(np.sort(true_samples), grid, side='right') / len(true_samples)
    ecdf_e = np.searchsorted(np.sort(est_samples), grid, side='right') / len(est_samples)
    rmse = np.sqrt(np.mean((ecdf_t - ecdf_e) ** 2))
    return rmse  # already normalised since CDFs ∈ [0, 1]


def kl_div(true_samples, est_samples, n_bins=50):
    """
    Kullback–Leibler divergence D_KL(P || Q) estimated via histograms.
    """
    all_vals = np.concatenate([true_samples, est_samples])
    bins = np.linspace(all_vals.min() - 1e-6, all_vals.max() + 1e-6, n_bins + 1)

    p, _ = np.histogram(true_samples, bins=bins, density=False)
    q, _ = np.histogram(est_samples, bins=bins, density=False)

    # Convert to probabilities with Laplace smoothing
    eps = 1e-10
    p = (p + eps) / (p.sum() + eps * n_bins)
    q = (q + eps) / (q.sum() + eps * n_bins)

    return float(np.sum(p * np.log(p / q)))


def evaluate_all(true_samples, est_samples):
    """
    Compute all four evaluation metrics.

    Returns
    -------
    results : dict
        Keys: 'KS', 'PCC', 'NRMSE', 'KL'
    """
    return {
        'KS':    ks_stat(true_samples, est_samples),
        'PCC':   pcc(true_samples, est_samples),
        'NRMSE': nrmse_val(true_samples, est_samples),
        'KL':    kl_div(true_samples, est_samples),
    }
