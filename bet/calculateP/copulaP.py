# Copyright (C) 2014-2020 The BET Development Team

"""Copula correction and copula density utilities."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri


def density_cdf(
        density_fn,
        x: np.ndarray | float | list,
        support: tuple[float, float] = (-10.0, 10.0),
        n_grid: int = 1000) -> np.ndarray | float:
    """
    Numerically compute the CDF of a one-dimensional density.

    The density is integrated once over a uniform grid using the trapezoidal
    rule. Query values are evaluated with local quadratic interpolation.

    Args:
        density_fn: Vectorized callable that evaluates a density.
        x: Scalar or array of query points.
        support: Finite lower and upper bounds for the integration.
        n_grid: Number of grid points used for numerical integration.

    Returns:
        CDF value(s), matching the shape of ``x`` or a float for scalar input.
    """
    lo, hi = support
    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        raise ValueError("Support bounds must be finite and increasing.")
    if not isinstance(n_grid, (int, np.integer)) or n_grid < 3:
        raise ValueError("n_grid must be an integer of at least 3.")

    x_array = np.asarray(x, dtype=float)
    is_scalar = x_array.ndim == 0
    x_flat = np.atleast_1d(x_array).reshape(-1)

    grid_x = np.linspace(lo, hi, n_grid)
    y_grid = np.asarray(density_fn(grid_x), dtype=float)
    if y_grid.shape != grid_x.shape:
        raise ValueError("density_fn must return one density value per grid point.")
    if not np.all(np.isfinite(y_grid)) or np.any(y_grid < 0.0):
        raise ValueError("Density values must be finite and non-negative.")

    dx = (hi - lo) / (n_grid - 1)
    cdf_grid = np.concatenate((
        np.zeros(1),
        np.cumsum((y_grid[:-1] + y_grid[1:]) * (0.5 * dx)),
    ))
    normalization = cdf_grid[-1]
    if not np.isfinite(normalization) or normalization <= 0.0:
        raise ValueError("Density integrates to zero over the given support.")
    cdf_grid /= normalization

    x_clipped = np.clip(x_flat, lo, hi)
    index_cont = (x_clipped - lo) / dx
    mid_idx = np.clip(np.rint(index_cont).astype(int), 1, n_grid - 2)

    y0 = cdf_grid[mid_idx - 1]
    y1 = cdf_grid[mid_idx]
    y2 = cdf_grid[mid_idx + 1]
    t = (x_clipped - (lo + mid_idx * dx)) / dx
    results = (y0 * (t * (t - 1.0) / 2.0)
               + y1 * (1.0 - t**2)
               + y2 * (t * (t + 1.0) / 2.0))
    results = np.clip(results, 0.0, 1.0).reshape(x_array.shape)

    if is_scalar:
        return float(results)
    return results


class GaussianCopula:
    """Gaussian copula density, sampling, and maximum-likelihood fitting."""

    def __init__(self, rho_matrix: Optional[np.ndarray] = None,
                 eps: float = 1e-12):
        """
        Args:
            rho_matrix: Optional correlation matrix.
            eps: Clamping epsilon that keeps inputs strictly inside (0, 1).
        """
        if not np.isfinite(eps) or not 0.0 < eps < 0.5:
            raise ValueError("eps must be finite and between 0 and 0.5.")
        self.rho_matrix = (
            None if rho_matrix is None else np.asarray(rho_matrix, dtype=float).copy()
        )
        self.eps = eps

    @staticmethod
    def _correlation_matrix(rho_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Validate a correlation matrix and return it with its Cholesky factor."""
        matrix = np.asarray(rho_matrix, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("Correlation matrix must be square.")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Correlation matrix must contain finite values.")
        if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
            raise ValueError("Correlation matrix must be symmetric.")
        if not np.allclose(np.diag(matrix), 1.0, rtol=1e-10, atol=1e-12):
            raise ValueError("Correlation matrix must have a unit diagonal.")
        try:
            cholesky = np.linalg.cholesky(matrix)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Correlation matrix must be positive definite.") from exc
        return matrix, cholesky

    def log_density(self, U: np.ndarray,
                    rho_matrix: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute Gaussian copula log-density values.

        Args:
            U: Uniform marginal samples with shape ``(..., d)``.
            rho_matrix: Optional correlation matrix overriding the fitted one.

        Returns:
            Log-density values with shape ``U.shape[:-1]``.
        """
        matrix = rho_matrix if rho_matrix is not None else self.rho_matrix
        if matrix is None:
            raise ValueError(
                "Correlation matrix 'rho_matrix' must be provided or fitted first."
            )
        matrix, cholesky = self._correlation_matrix(matrix)

        uniforms = np.asarray(U, dtype=float)
        if uniforms.ndim == 0 or uniforms.shape[-1] != matrix.shape[0]:
            raise ValueError("U's final dimension must match the correlation matrix.")
        if not np.all(np.isfinite(uniforms)):
            raise ValueError("U must contain finite values.")

        normal_scores = ndtri(np.clip(uniforms, self.eps, 1.0 - self.eps))
        dimension = matrix.shape[0]
        log_det = 2.0 * np.sum(np.log(np.diag(cholesky)))
        precision_difference = (
            np.linalg.solve(matrix, np.eye(dimension)) - np.eye(dimension)
        )
        quadratic = np.einsum(
            "...i,ij,...j->...", normal_scores, precision_difference, normal_scores
        )
        return -0.5 * log_det - 0.5 * quadratic

    def density(self, U: np.ndarray,
                rho_matrix: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute Gaussian copula density values."""
        return np.exp(self.log_density(U, rho_matrix))

    def sample(self, n: int) -> np.ndarray:
        """
        Draw samples from the fitted Gaussian copula.

        Args:
            n: Number of samples to draw.

        Returns:
            Array of shape ``(n, d)`` with uniform marginals.
        """
        if self.rho_matrix is None:
            raise ValueError("Correlation matrix 'rho_matrix' must be set to sample.")
        if not isinstance(n, (int, np.integer)) or n < 0:
            raise ValueError("n must be a non-negative integer.")

        matrix, _ = self._correlation_matrix(self.rho_matrix)
        normal_samples = np.random.multivariate_normal(
            np.zeros(matrix.shape[0]), matrix, size=n
        )
        return ndtr(normal_samples)

    def fit(self, U_obs: np.ndarray, max_iter: int = 200,
            weights: Optional[np.ndarray] = None,
            verbose: bool = False) -> "GaussianCopula":
        """
        Fit correlation parameters by minimizing the negative log-likelihood.

        A Cholesky parameterization ensures the optimized matrix remains
        positive definite, and its diagonal is normalized to produce a
        correlation matrix.

        Args:
            U_obs: Observed uniform samples with shape ``(N, p)``.
            max_iter: Maximum number of optimizer iterations.
            weights: Optional non-negative sample weights with shape ``(N,)``.
            verbose: Print optimizer progress every 20 iterations.

        Returns:
            This instance, for method chaining.
        """
        observations = np.asarray(U_obs, dtype=float)
        if observations.ndim != 2 or observations.shape[0] == 0:
            raise ValueError("U_obs must be a non-empty array with shape (N, p).")
        n_samples, dimension = observations.shape
        if dimension < 2:
            raise ValueError(
                "Number of variables (p={}) must be at least 2.".format(dimension)
            )
        if not np.all(np.isfinite(observations)):
            raise ValueError("U_obs must contain finite values.")
        if not isinstance(max_iter, (int, np.integer)) or max_iter <= 0:
            raise ValueError("max_iter must be a positive integer.")

        if weights is None:
            sample_weights = np.full(n_samples, 1.0 / n_samples)
        else:
            sample_weights = np.asarray(weights, dtype=float)
            if sample_weights.shape != (n_samples,):
                raise ValueError("weights must have shape (N,).")
            if (not np.all(np.isfinite(sample_weights))
                    or np.any(sample_weights < 0.0)
                    or np.sum(sample_weights) <= 0.0):
                raise ValueError("weights must be finite, non-negative, and nonzero.")
            sample_weights = sample_weights / np.sum(sample_weights)

        lower_rows, lower_cols = np.tril_indices(dimension, k=-1)

        def matrix_from_parameters(parameters: np.ndarray) -> np.ndarray:
            factor = np.zeros((dimension, dimension))
            factor[0, 0] = 1.0
            num_lower = len(lower_rows)
            factor[lower_rows, lower_cols] = parameters[:num_lower]
            factor[np.arange(1, dimension), np.arange(1, dimension)] = np.exp(
                parameters[num_lower:]
            )
            covariance = factor @ factor.T
            scales = np.sqrt(np.diag(covariance))
            return covariance / np.outer(scales, scales)

        def objective(parameters: np.ndarray) -> float:
            try:
                matrix = matrix_from_parameters(parameters)
                log_density = self.log_density(observations, matrix)
                value = -float(np.dot(sample_weights, log_density))
                return value if np.isfinite(value) else np.finfo(float).max
            except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                return np.finfo(float).max

        num_lower = len(lower_rows)
        initial = np.zeros(num_lower + dimension - 1)
        bounds = [(-10.0, 10.0)] * num_lower + [(-8.0, 8.0)] * (dimension - 1)
        iteration = 0

        def report_progress(parameters: np.ndarray) -> None:
            nonlocal iteration
            iteration += 1
            if verbose and iteration % 20 == 0:
                print("Iteration {:4d} | NLL = {:.6f}".format(
                    iteration, objective(parameters)
                ))

        result = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            bounds=bounds,
            callback=report_progress,
            options={"maxiter": max_iter},
        )
        if not result.success or not np.isfinite(result.fun):
            raise RuntimeError("Gaussian copula fitting failed: {}".format(result.message))

        self.rho_matrix = matrix_from_parameters(result.x)
        return self

    @staticmethod
    def create_2d_matrix(rho: float) -> np.ndarray:
        """Create a 2-by-2 correlation matrix from a correlation coefficient."""
        if not np.isfinite(rho) or not -1.0 < rho < 1.0:
            raise ValueError("rho must be finite and strictly between -1 and 1.")
        return np.array([[1.0, rho], [rho, 1.0]])

    @classmethod
    def log_density_2d(cls, u: np.ndarray, v: np.ndarray, rho: float,
                       eps: float = 1e-12) -> np.ndarray:
        """Compute a bivariate Gaussian copula log-density."""
        u_array, v_array = np.broadcast_arrays(u, v)
        uniforms = np.stack((u_array, v_array), axis=-1)
        return cls(rho_matrix=cls.create_2d_matrix(rho), eps=eps).log_density(uniforms)

    @classmethod
    def sample_2d(cls, n: int, rho: float) -> Tuple[np.ndarray, np.ndarray]:
        """Draw samples from a bivariate Gaussian copula."""
        uniforms = cls(rho_matrix=cls.create_2d_matrix(rho)).sample(n)
        return uniforms[:, 0], uniforms[:, 1]
