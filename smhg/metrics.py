"""Metrics for comparing empirical distributions."""

from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp, pearsonr


def kolmogorov_smirnov(
    reference_samples: np.ndarray,
    estimated_samples: np.ndarray,
) -> float:
    """Kolmogorov-Smirnov statistic between two sample sets."""
    statistic, _ = ks_2samp(reference_samples, estimated_samples)
    return float(statistic)


def cdf_correlation(
    reference_samples: np.ndarray,
    estimated_samples: np.ndarray,
    grid_size: int = 200,
) -> float:
    """Pearson correlation between empirical CDFs on a common grid."""
    reference_cdf, estimated_cdf = _empirical_cdfs(
        reference_samples,
        estimated_samples,
        grid_size,
    )
    if np.array_equal(reference_cdf, estimated_cdf):
        return 1.0
    correlation, _ = pearsonr(reference_cdf, estimated_cdf)
    return float(correlation)


def normalized_cdf_rmse(
    reference_samples: np.ndarray,
    estimated_samples: np.ndarray,
    grid_size: int = 200,
) -> float:
    """Root mean square error between empirical CDFs."""
    reference_cdf, estimated_cdf = _empirical_cdfs(
        reference_samples,
        estimated_samples,
        grid_size,
    )
    return float(np.sqrt(np.mean((reference_cdf - estimated_cdf) ** 2)))


def kl_divergence(
    reference_samples: np.ndarray,
    estimated_samples: np.ndarray,
    number_of_bins: int = 50,
) -> float:
    """Histogram estimate of D_KL(reference || estimate)."""
    _validate_samples(reference_samples, estimated_samples)
    combined = np.concatenate([reference_samples, estimated_samples])
    lower, upper = float(combined.min()), float(combined.max())
    if lower == upper:
        return 0.0
    bins = np.linspace(lower - 1e-6, upper + 1e-6, number_of_bins + 1)
    reference_counts, _ = np.histogram(reference_samples, bins=bins)
    estimated_counts, _ = np.histogram(estimated_samples, bins=bins)

    epsilon = 1e-10
    reference_probability = (
        reference_counts + epsilon
    ) / (reference_counts.sum() + epsilon * number_of_bins)
    estimated_probability = (
        estimated_counts + epsilon
    ) / (estimated_counts.sum() + epsilon * number_of_bins)
    return float(
        np.sum(
            reference_probability
            * np.log(reference_probability / estimated_probability)
        )
    )


def compare_distributions(
    reference_samples: np.ndarray,
    estimated_samples: np.ndarray,
) -> dict[str, float]:
    """Compute all distribution-comparison metrics."""
    return {
        "kolmogorov_smirnov": kolmogorov_smirnov(
            reference_samples,
            estimated_samples,
        ),
        "cdf_correlation": cdf_correlation(
            reference_samples,
            estimated_samples,
        ),
        "normalized_cdf_rmse": normalized_cdf_rmse(
            reference_samples,
            estimated_samples,
        ),
        "kl_divergence": kl_divergence(
            reference_samples,
            estimated_samples,
        ),
    }


def _empirical_cdfs(
    reference_samples: np.ndarray,
    estimated_samples: np.ndarray,
    grid_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    _validate_samples(reference_samples, estimated_samples)
    combined = np.concatenate([reference_samples, estimated_samples])
    lower, upper = float(combined.min()), float(combined.max())
    if lower == upper:
        ones = np.ones(grid_size, dtype=float)
        return ones, ones.copy()
    grid = np.linspace(lower, upper, grid_size)
    reference_cdf = np.searchsorted(
        np.sort(reference_samples),
        grid,
        side="right",
    ) / len(reference_samples)
    estimated_cdf = np.searchsorted(
        np.sort(estimated_samples),
        grid,
        side="right",
    ) / len(estimated_samples)
    return reference_cdf, estimated_cdf


def _validate_samples(
    reference_samples: np.ndarray,
    estimated_samples: np.ndarray,
) -> None:
    if len(reference_samples) == 0 or len(estimated_samples) == 0:
        raise ValueError("sample arrays must be non-empty")
