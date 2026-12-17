# Copyright (C) 2014-2020 The BET Development Team

"""
This module contains unittests for :mod:`~bet.calculateP.calculateR`
"""

import unittest
import os
import pydoe
import numpy.testing as nptest
import numpy as np
import scipy.io as sio
import bet
import bet.sampling.basicSampling as bsam
from bet.Comm import comm
import bet.sample
from bet.sample import sample_set
from bet.sample import discretization as disc
import collections
from test.problem_setups import *


class Test_calculateR(unittest.TestCase):
    """
    Testing ``bet.calculateP.calculateR``
    """
    def setUp(self):
        self.in_dim = 1
        self.out_dim = 1
        self.vals = np.ones((10, ))
        self.vals_marg= np.ones((10, ))

    def test_kde(self):
        """
        Test ``bet.calculateP.calculateR.invert_to_kde``
        """
        disc, _ = random_kde(dim=self.in_dim, out_dim=self.out_dim, level=2)
        disc.get_input_sample_set().pdf(self.vals)
        disc.get_input_sample_set().pdf_init(self.vals)
        disc.get_input_sample_set().marginal_pdf(self.vals, i=0)
        disc.get_input_sample_set().marginal_pdf_init(self.vals, i=0)
        disc.get_input_sample_set().marginal_pdf(self.vals_marg, i=0)
        disc.get_input_sample_set().marginal_pdf_init(self.vals_marg, i=0)

    def test_output_marginal_kdes(self):
        """
        Test ``bet.calculateP.calculateR.generate_output_marginal_kdes``
        """
        discretization, observed_discretization = random_kde(
            dim=self.in_dim, out_dim=self.out_dim, level=2)
        predict_kdes, obs_kdes, num_clusters = (
            calculateR.generate_output_marginal_kdes(discretization))

        self.assertEqual(len(predict_kdes), self.out_dim)
        self.assertEqual(len(obs_kdes), self.out_dim)
        self.assertEqual(num_clusters, 1)
        for dimension in range(self.out_dim):
            self.assertEqual(len(predict_kdes[dimension]), num_clusters)
            self.assertEqual(len(obs_kdes[dimension]), num_clusters)
            self.assertTrue(np.isfinite(predict_kdes[dimension][0](
                discretization.get_output_sample_set().get_values()[0, dimension])))
            self.assertTrue(np.isfinite(obs_kdes[dimension][0](
                discretization.get_output_observed_set().get_values()[0, dimension])))

        predict_set = discretization.get_output_sample_set()
        observed_set = observed_discretization.get_output_sample_set()
        self.assertEqual(predict_set.get_prob_type(), "kde")
        self.assertEqual(observed_set.get_prob_type(), "kde")
        theta = np.linspace(
            min(predict_set.get_values()[:, 0].min(),
                observed_set.get_values()[:, 0].min()),
            max(predict_set.get_values()[:, 0].max(),
                observed_set.get_values()[:, 0].max()),
            20)
        self.assertTrue(np.all(np.isfinite(predict_set.marginal_pdf(theta, 0))))
        self.assertTrue(np.all(np.isfinite(observed_set.marginal_pdf(theta, 0))))

    def test_output_joint_and_marginal_kdes(self):
        """
        Test requesting joint and 1D output KDEs.
        """
        discretization, _ = random_kde(dim=3, out_dim=3, level=2)
        predict_kdes, obs_kdes, num_clusters = (
            calculateR.generate_output_marginal_kdes(
                discretization, QoI_spaces=[[0, 2], [1]]))

        self.assertEqual(num_clusters, 1)
        self.assertEqual(len(predict_kdes), 2)
        self.assertEqual(predict_kdes[0][0].d, 2)
        self.assertEqual(predict_kdes[1][0].d, 1)
        self.assertEqual(obs_kdes[0][0].d, 2)
        self.assertEqual(obs_kdes[1][0].d, 1)

    def test_invert_idci_with_cluster_maps(self):
        """
        Test iDCI with output sample sets represented by cluster maps.
        """
        samples_per_cluster = 40
        num_clusters = 2
        num_samples = samples_per_cluster * num_clusters

        input_set = sample_set(1)
        input_set.set_values(np.linspace(0.0, 1.0, num_samples))

        regions = np.repeat(np.arange(num_clusters), samples_per_cluster)
        cluster_maps = [
            np.linspace(-2.0, -0.5, samples_per_cluster).reshape(-1, 1),
            np.linspace(0.5, 2.0, samples_per_cluster).reshape(-1, 1),
        ]

        predict_set = sample_set(1)
        predict_set.set_region(regions)
        predict_set.set_cluster_maps(cluster_maps)

        observed_set = sample_set(1)
        observed_set.set_region(regions.copy())
        observed_set.set_cluster_maps([values.copy() for values in cluster_maps])

        discretization = disc(
            input_sample_set=input_set,
            output_sample_set=predict_set,
            output_observed_set=observed_set,
        )
        calculateR.invert_to_marginal_kde(discretization, use_idci=True)

        self.assertEqual(input_set.get_prob_type(), "kde")
        self.assertEqual(predict_set.get_prob_type(), "kde")
        self.assertEqual(observed_set.get_prob_type(), "kde")
        self.assertTrue(np.all(np.isfinite(input_set.get_weights())))

    def test_rv(self):
        """
        Test ``bet.calculateP.calculateR.invert_to_random_variable``
        """
        disc, _ = random_rv(dim=self.in_dim, out_dim=self.out_dim, level=2)
        disc.get_input_sample_set().pdf(self.vals)
        disc.get_input_sample_set().pdf_init(self.vals)
        disc.get_input_sample_set().marginal_pdf(self.vals, i=0)
        disc.get_input_sample_set().marginal_pdf_init(self.vals, i=0)
        disc.get_input_sample_set().marginal_pdf(self.vals_marg, i=0)
        disc.get_input_sample_set().marginal_pdf_init(self.vals_marg, i=0)

    def test_gmm(self):
        """
        Test ``bet.calculateP.calculateR.invert_to_gmm``
        """
        disc, _ = random_gmm(dim=self.in_dim, out_dim=self.out_dim, level=2)
        disc.get_input_sample_set().pdf(self.vals)
        disc.get_input_sample_set().pdf_init(self.vals)
        disc.get_input_sample_set().marginal_pdf(self.vals, i=0)
        disc.get_input_sample_set().marginal_pdf_init(self.vals, i=0)
        disc.get_input_sample_set().marginal_pdf(self.vals_marg, i=0)
        disc.get_input_sample_set().marginal_pdf_init(self.vals_marg, i=0)

    def test_multivariate_gaussian(self):
        """
        Test ``bet.calculateP.calculateR.invert_to_multivariate_gaussian``
        """
        disc, _ = random_multivariate_gaussian(dim=self.in_dim, out_dim=self.out_dim, level=2)
        disc.get_input_sample_set().pdf(self.vals)
        disc.get_input_sample_set().pdf_init(self.vals)
        disc.get_input_sample_set().marginal_pdf(self.vals, i=0)
        disc.get_input_sample_set().marginal_pdf_init(self.vals, i=0)
        disc.get_input_sample_set().marginal_pdf(self.vals_marg, i=0)
        disc.get_input_sample_set().marginal_pdf_init(self.vals_marg, i=0)

class Test_calculateR_3to2(Test_calculateR):
    """
    Testing ``bet.calculateP.calculateR`` with a 3 to 2 map.
    """
    def setUp(self):
        self.in_dim = 3
        self.out_dim = 3
        self.vals = np.ones((10, 3))
        self.vals_marg= np.ones((10, ))


class Test_invert_to_random_variable(unittest.TestCase):
    """
    Test `bet.calculateP.calculateR.invert_to_random_variable`
    """
    def test_string(self):
        """
        Test when rv is a string.
        """
        random_rv(dim=2, out_dim=1, rv_invert='beta', level=2)

    def test_list1(self):
        """
        Test when rv is a list of length 2.
        """
        random_rv(dim=2, out_dim=1, rv_invert=['beta', {'loc': 0.25}], level=2)

    def test_list2(self):
        """
        Test when rv is a list of lists.
        """
        random_rv(dim=2, out_dim=1, rv_invert=[['beta', {'floc': 0.25}], ['norm', {}]], level=2)

    def test_sample_from_updated(self):
        disc, _ = random_rv(dim=2, out_dim=1, rv_invert=[['beta', {'floc': 0.25}], ['norm', {}]], level=2)
        new_set = bsam.sample_from_updated(disc, num_samples=100)
        assert new_set.get_dim() == 2
        assert new_set.check_num() == 100

        disc, _ = random_gmm(dim=2, out_dim=1, level=2)
        new_set = bsam.sample_from_updated(disc, num_samples=100)
        assert new_set.get_dim() == 2
        assert new_set.check_num() == 100

        disc, _ = random_kde(dim=2, out_dim=1, level=2)
        new_set = bsam.sample_from_updated(disc, num_samples=100)
        assert new_set.get_dim() == 2
        assert new_set.check_num() == 100
        disc.global_to_local()




class Test_rejection_sampling(unittest.TestCase):
    def Test_rejection_sampling(self):
        """
        Testing ``bet.calculateP.calculateR.invert_rejection_sampling``
        """
        rv = 'uniform'
        dim = 1
        out_dim = 1
        num_samples = 1000
        globalize = True
        rv2 = "norm"
        def my_model(samples):
            A = np.eye(dim, out_dim)
            return np.dot(samples, A)

        sampler1 = bsam.sampler(lb_model=my_model, error_estimates=False, jacobians=False)
        sampler1.random_sample_set(rv, dim, num_samples, globalize)
        disc1 = sampler1.compute_qoi_and_create_discretization()

        sampler2 = bsam.sampler(lb_model=my_model, error_estimates=False, jacobians=False)
        sampler2.random_sample_set(rv2, dim, num_samples, globalize)
        disc2 = sampler1.compute_qoi_and_create_discretization()

        disc1.set_output_observed_set(disc2.get_output_sample_set())
        calculateR.invert_rejection_sampling(disc1)


