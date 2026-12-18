#! /usr/bin/env python

# Copyright (C) 2014-2020 The BET Development Team

r"""
This example evaluates a nonlinear map to a 1d or 2d space and applies a
Gaussian copula correction after iDCI inversion.
Modify QoI_num in myModel.py to change the dimension of the output. The maps
are quantities of interest (QoI) defined as spatial observations of the
solution to an elliptic PDE:

.. math::
  :nowrap:

  \begin{cases}
    -\nabla \cdot (A(\lambda)\cdot\nabla u) &= f(x,y;\lambda), \ (x,y)\in\Omega, \\
    u|_{\partial \Omega} &= 0,
  \end{cases}

where :math:`A(\lambda)=\text{diag}(1/\lambda_1^2,1/\lambda_2^2)`,
:math:`f(x,y;\lambda) = \pi^2 \sin(\pi x\lambda_1)\sin(\pi y \lambda_2)`,
and :math:`\Omega=[0,1]\times[0,1]`.

The 2-D input space is sampled with initial i.i.d. uniform random samples.
We also generate observed data from a different ("data-generating") random
variable. The data-consistent inversion updates the initial probability
measure, and the Gaussian copula correction then adjusts the iDCI weights to
account for dependence between the output dimensions.
"""

import numpy as np
import matplotlib.pyplot as plt
import bet.calculateP.calculateR as calculateR
import bet.sample as samp
import bet.sampling.basicSampling as bsam
import bet.postProcess.compareP as compP
from myModel import my_model

# Setting seed for reproducibility.
np.random.seed(36)

# Define the sampler that will be used to create the discretization object.
sampler = bsam.sampler(my_model)

# Initialize 2-dimensional input parameter sample set object
input_samples = samp.sample_set(2)
input_samples.set_domain(np.array([[3.0, 6.0],
                                   [1.0, 5.0]]))

num_samples = int(5E3)

# Generate prediction samples and create the prediction discretization.
input_samples = sampler.random_sample_set(
    'uniform', input_samples, num_samples=num_samples)
disc_predict = sampler.compute_qoi_and_create_discretization(input_samples)

# Generate observed data.
sampler_obs = bsam.sampler(my_model)
input_samples_obs = samp.sample_set(2)
input_samples_obs.set_domain(input_samples.get_domain())

beta_a = 2.0
beta_b = 2.0
domain_obs = input_samples_obs.get_domain()
input_samples_obs = sampler_obs.random_sample_set(
    [['beta', {'a': beta_a, 'b': beta_b, 'loc': domain_obs[0, 0],
               'scale': domain_obs[0, 1] - domain_obs[0, 0]}],
     ['beta', {'a': beta_a, 'b': beta_b, 'loc': domain_obs[1, 0],
               'scale': domain_obs[1, 1] - domain_obs[1, 0]}]],
    input_samples_obs, num_samples=int(1E3))
disc_obs = sampler_obs.compute_qoi_and_create_discretization(input_samples_obs)

# Set observed outputs for predictions.
disc_predict.set_output_observed_set(disc_obs.get_output_sample_set())

# Calculate initial total variation of marginals.
comp_init = compP.compare(disc_predict, disc_obs, set1_init=True, set2_init=True)
print("Initial TV of Marginals")
for i in range(2):
    print(comp_init.distance_marginal_quad(
        i=i, compare_factor=0.2, epsrel=1.0e-3, limit=100))

print("------------------------------------------------------")
print("iDCI inversion followed by Gaussian copula transform")
calculateR.invert_to_marginal_kde(disc_predict, use_idci=True)
calculateR.gaussian_copula_transform(disc_predict)
calculateR.invert_to_marginal_kde(disc_predict, use_idci=True)


# Plot input marginal densities.
predict_input_set = disc_predict.get_input_sample_set()
observed_input_set = disc_obs.get_input_sample_set()
all_parameter_values = np.vstack((predict_input_set.get_values(),
                                  observed_input_set.get_values()))
theta_min = np.min(all_parameter_values, axis=0)
theta_max = np.max(all_parameter_values, axis=0)

for i in range(2):
    padding = 0.1 * (theta_max[i] - theta_min[i])
    range_theta = np.linspace(theta_min[i] - padding,
                              theta_max[i] + padding, 200)
    plt.figure()
    if predict_input_set.get_prob_type_init() is not None:
        plt.plot(range_theta,
                 predict_input_set.marginal_pdf_init(range_theta, i),
                 label='Initial')
    if predict_input_set.get_prob_type() is not None:
        plt.plot(range_theta, predict_input_set.marginal_pdf(range_theta, i),
                 label='Updated', linestyle='--')
    if observed_input_set.get_prob_type_init() is not None:
        plt.plot(range_theta,
                 observed_input_set.marginal_pdf_init(range_theta, i),
                 label='Data-Generating')
    plt.xlabel('Parameter dimension {}'.format(i))
    plt.ylabel('Density')
    plt.legend()
    plt.show()

# Plot predicted versus observed output marginal densities.
predict_output_set = disc_predict.get_output_sample_set()
observed_output_set = disc_obs.get_output_sample_set()
predict_output_marginals, observed_output_marginals, num_clusters = (
    calculateR.generate_output_marginal_kdes(disc_predict))
observed_regions = observed_output_set.get_region()
output_cluster_weights = np.array([
    np.count_nonzero(observed_regions == cluster) / observed_output_set.check_num()
    for cluster in range(num_clusters)
])
predict_output_set.set_prob_type('kde')
predict_output_set.set_prob_parameters(
    (predict_output_marginals, output_cluster_weights))
observed_output_set.set_prob_type('kde')
observed_output_set.set_prob_parameters(
    (observed_output_marginals, output_cluster_weights))

all_output_values = np.vstack((predict_output_set.get_values(),
                               observed_output_set.get_values()))
output_min = np.min(all_output_values, axis=0) - 0.1
output_max = np.max(all_output_values, axis=0) + 0.1
for dimension in range(predict_output_set.get_dim()):
    padding = 0.05 * (output_max[dimension] - output_min[dimension])
    range_qoi = np.linspace(output_min[dimension] - padding,
                            output_max[dimension] + padding, 200)
    plt.figure()
    plt.plot(range_qoi,
             predict_output_set.marginal_pdf(range_qoi, dimension),
             label='Predicted')
    plt.plot(range_qoi,
             observed_output_set.marginal_pdf(range_qoi, dimension),
             label='Observed', linestyle='--')
    plt.xlabel('Output dimension {}'.format(dimension))
    plt.ylabel('Density')
    plt.legend()
    plt.show()

# Calculate updated total variation.
comp_init = compP.compare(disc_predict, disc_obs, set1_init=False, set2_init=True)
print("Updated TV of Marginals")
for i in range(2):
    print(comp_init.distance_marginal_quad(
        i=i, compare_factor=0.2, epsrel=1.0e-3, limit=1000))
