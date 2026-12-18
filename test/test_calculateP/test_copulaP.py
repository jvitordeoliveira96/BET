# Copyright (C) 2014-2020 The BET Development Team

"""Tests for :mod:`bet.calculateP.copulaP`."""

import unittest
from unittest.mock import patch

import numpy as np
import numpy.testing as nptest
from scipy.special import ndtri

from bet.calculateP.copulaP import GaussianCopula, density_cdf
from bet.calculateP import calculateR
from bet.calculateP.calculateR import gaussian_copula_transform
from bet.sample import discretization, sample_set


class TestDensityCDF(unittest.TestCase):
    def test_normal_density_cdf_scalar_and_array(self):
        from scipy.stats import norm

        values = np.array([-1.0, 0.0, 1.0])
        result = density_cdf(norm.pdf, values, support=(-6.0, 6.0),
                             n_grid=2001)
        nptest.assert_allclose(result, norm.cdf(values), atol=1e-6)
        self.assertAlmostEqual(
            density_cdf(norm.pdf, 0.0, support=(-6.0, 6.0),
                        n_grid=2001), 0.5, places=6
        )

    def test_rejects_zero_density(self):
        with self.assertRaisesRegex(ValueError, "integrates to zero"):
            density_cdf(lambda x: np.zeros_like(x), 0.0)


class TestGaussianCopula(unittest.TestCase):
    def test_independent_density_is_one(self):
        copula = GaussianCopula(np.eye(2))
        values = np.array([[0.1, 0.8], [0.5, 0.5], [0.9, 0.2]])
        nptest.assert_allclose(copula.density(values), 1.0)

    def test_log_density_matches_bivariate_formula(self):
        rho = 0.6
        values = np.array([[0.2, 0.7], [0.8, 0.9]])
        copula = GaussianCopula(GaussianCopula.create_2d_matrix(rho))
        normal_scores = ndtri(values)
        expected = (
            -0.5 * np.log1p(-rho**2)
            - 0.5 * (
                (normal_scores[:, 0]**2 - 2.0 * rho * normal_scores[:, 0]
                 * normal_scores[:, 1] + normal_scores[:, 1]**2)
                / (1.0 - rho**2)
                - np.sum(normal_scores**2, axis=1)
            )
        )
        nptest.assert_allclose(copula.log_density(values), expected)

    def test_sampling_and_2d_helpers(self):
        np.random.seed(123)
        u, v = GaussianCopula.sample_2d(5000, 0.7)
        self.assertEqual(u.shape, (5000,))
        self.assertEqual(v.shape, (5000,))
        self.assertAlmostEqual(np.corrcoef(u, v)[0, 1], 0.7, delta=0.04)
        self.assertTrue(np.all((u > 0.0) & (u < 1.0)))

    def test_fit_recovers_bivariate_correlation(self):
        np.random.seed(321)
        observations = GaussianCopula.sample_2d(3000, 0.55)
        fitted = GaussianCopula().fit(np.column_stack(observations))
        self.assertAlmostEqual(fitted.rho_matrix[0, 1], 0.55, delta=0.06)
        nptest.assert_allclose(np.diag(fitted.rho_matrix), 1.0)

    def test_fit_accepts_weights(self):
        np.random.seed(456)
        observations = np.column_stack(GaussianCopula.sample_2d(500, 0.3))
        fitted = GaussianCopula().fit(
            observations, weights=np.ones(observations.shape[0])
        )
        self.assertAlmostEqual(fitted.rho_matrix[0, 1], 0.3, delta=0.15)

    def test_rejects_non_positive_definite_correlation(self):
        copula = GaussianCopula(np.array([[1.0, 1.1], [1.1, 1.0]]))
        with self.assertRaisesRegex(ValueError, "positive definite"):
            copula.log_density(np.array([[0.5, 0.5]]))


class TestGaussianCopulaTransform(unittest.TestCase):
    def test_corrects_and_stores_i_dci_weights(self):
        rng = np.random.default_rng(814)
        num_samples = 600
        predict_correlation = np.array([[1.0, -0.5], [-0.5, 1.0]])
        observed_correlation = np.array([[1.0, 0.65], [0.65, 1.0]])
        predict_values = rng.multivariate_normal(
            np.zeros(2), predict_correlation, size=num_samples
        )
        observed_values = rng.multivariate_normal(
            np.zeros(2), observed_correlation, size=num_samples
        )

        regions = np.repeat([0, 1], num_samples // 2)
        input_set = sample_set(1)
        input_set.set_values(rng.random((num_samples, 1)))
        predict_set = sample_set(2)
        predict_set.set_region(regions)
        predict_set.set_cluster_maps([
            predict_values[regions == cluster] for cluster in range(2)
        ])
        observed_set = sample_set(2)
        observed_set.set_region(regions.copy())
        observed_set.set_cluster_maps([
            observed_values[regions == cluster] for cluster in range(2)
        ])
        discretization_obj = discretization(
            input_sample_set=input_set,
            output_sample_set=predict_set,
            output_observed_set=observed_set,
        )

        dci_weights = np.linspace(0.5, 1.5, num_samples)
        corrected = gaussian_copula_transform(
            discretization_obj, rs_dci=dci_weights
        )

        self.assertTrue(np.all(np.isfinite(corrected)))
        self.assertTrue(np.all(corrected >= 0.0))
        self.assertAlmostEqual(corrected.mean(), 1.0)
        nptest.assert_array_equal(input_set.get_weights(), corrected)
        nptest.assert_array_equal(predict_set.get_weights(), corrected)
        self.assertFalse(np.allclose(corrected, dci_weights / dci_weights.mean()))


class TestGenerateOutputMarginalKDEs(unittest.TestCase):
    def test_reuses_default_observed_marginals(self):
        rng = np.random.default_rng(625)
        num_samples = 100
        input_set = sample_set(1)
        input_set.set_values(rng.random((num_samples, 1)))

        predict_set = sample_set(2)
        predict_set.set_values(rng.normal(size=(num_samples, 2)))
        predict_set.set_region(np.zeros(num_samples, dtype=int))
        observed_set = sample_set(2)
        observed_set.set_values(rng.normal(size=(num_samples, 2)))
        observed_set.set_region(np.zeros(num_samples, dtype=int))
        discretization_obj = discretization(
            input_sample_set=input_set,
            output_sample_set=predict_set,
            output_observed_set=observed_set,
        )

        _, first_observed_marginals, _ = (
            calculateR.generate_output_marginal_kdes(discretization_obj)
        )
        self.assertEqual(observed_set.get_prob_type(), "kde")

        _, second_observed_marginals, _ = (
            calculateR.generate_output_marginal_kdes(discretization_obj)
        )
        for dimension in range(2):
            self.assertIs(
                second_observed_marginals[dimension][0],
                first_observed_marginals[dimension][0],
            )

    def test_custom_qoi_spaces_do_not_reuse_default_cache(self):
        rng = np.random.default_rng(927)
        num_samples = 100
        input_set = sample_set(1)
        input_set.set_values(rng.random((num_samples, 1)))

        predict_set = sample_set(3)
        predict_set.set_values(rng.normal(size=(num_samples, 3)))
        predict_set.set_region(np.zeros(num_samples, dtype=int))
        observed_set = sample_set(3)
        observed_set.set_values(rng.normal(size=(num_samples, 3)))
        observed_set.set_region(np.zeros(num_samples, dtype=int))
        discretization_obj = discretization(
            input_sample_set=input_set,
            output_sample_set=predict_set,
            output_observed_set=observed_set,
        )
        _, default_marginals, _ = calculateR.generate_output_marginal_kdes(
            discretization_obj
        )

        _, joint_marginals, _ = calculateR.generate_output_marginal_kdes(
            discretization_obj, QoI_spaces=[[0, 1], [2]]
        )

        self.assertEqual(default_marginals[0][0].d, 1)
        self.assertEqual(joint_marginals[0][0].d, 2)


class TestIDCIInitialization(unittest.TestCase):
    def test_invert_idci_reuses_existing_weights_by_cluster(self):
        rng = np.random.default_rng(128)
        num_samples = 80
        input_set = sample_set(1)
        input_set.set_values(rng.random((num_samples, 1)))
        input_set.set_weights_init(np.ones(num_samples))

        predict_set = sample_set(2)
        predict_values = rng.normal(size=(num_samples, 2))
        predict_set.set_values(predict_values)
        predict_set.set_region(np.repeat([0, 1], num_samples // 2))

        observed_set = sample_set(2)
        observed_set.set_values(rng.normal(size=(num_samples, 2)))
        observed_set.set_region(np.repeat([0, 1], num_samples // 2))

        existing_weights = np.linspace(0.25, 1.75, num_samples)
        predict_set.set_weights(existing_weights.copy())
        input_set.set_weights(existing_weights.copy())
        discretization_obj = discretization(
            input_sample_set=input_set,
            output_sample_set=predict_set,
            output_observed_set=observed_set,
        )
        received_initial_weights = []

        def fake_iterative_dci(qoi_values, observed_densities, **kwargs):
            cluster_weights = np.asarray(kwargs["r_init"], dtype=float)
            received_initial_weights.append(cluster_weights.copy())
            history = cluster_weights[:, np.newaxis, np.newaxis]
            return history, 1, 1, np.zeros((1, 1))

        with patch.object(calculateR, "_iterative_dci",
                          side_effect=fake_iterative_dci):
            calculateR.invert_idci(discretization_obj)

        nptest.assert_array_equal(
            received_initial_weights[0], existing_weights[:num_samples // 2]
        )
        nptest.assert_array_equal(
            received_initial_weights[1], existing_weights[num_samples // 2:]
        )
        nptest.assert_array_equal(input_set.get_weights_init(), np.ones(num_samples))

    def test_invert_idci_allows_uniform_restart(self):
        rng = np.random.default_rng(910)
        num_samples = 40
        input_set = sample_set(1)
        input_set.set_values(rng.random((num_samples, 1)))
        predict_set = sample_set(2)
        predict_set.set_values(rng.normal(size=(num_samples, 2)))
        predict_set.set_region(np.zeros(num_samples, dtype=int))
        predict_set.set_weights(np.linspace(0.5, 1.5, num_samples))
        observed_set = sample_set(2)
        observed_set.set_values(rng.normal(size=(num_samples, 2)))
        observed_set.set_region(np.zeros(num_samples, dtype=int))
        discretization_obj = discretization(
            input_sample_set=input_set,
            output_sample_set=predict_set,
            output_observed_set=observed_set,
        )
        received_initial_weights = []

        def fake_iterative_dci(qoi_values, observed_densities, **kwargs):
            received_initial_weights.append(kwargs["r_init"])
            history = np.ones((len(qoi_values), 1, 1))
            return history, 1, 1, np.zeros((1, 1))

        with patch.object(calculateR, "_iterative_dci",
                          side_effect=fake_iterative_dci):
            calculateR.invert_idci(discretization_obj, r_init=1)

        self.assertEqual(received_initial_weights, [1])


if __name__ == "__main__":
    unittest.main()
