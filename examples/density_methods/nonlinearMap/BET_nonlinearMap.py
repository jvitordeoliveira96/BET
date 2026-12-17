#! /usr/bin/env python

# Copyright (C) 2014-2020 The BET Development Team

r"""
This example evaluates a nonlinear map to a 1d or 2d space.
Modify QoI_num in myModel.py to change the dimension of the output.
The maps are defined
as quantities of interest (QoI) defined as spatial
observations of the solution to the elliptic PDE .. math::
  :nowrap:

  \begin{cases}
    -\nabla \cdot (A(\lambda)\cdot\nabla u) &= f(x,y;\lambda), \ (x,y)\in\Omega, \\
    u|_{\partial \Omega} &= 0,
  \end{cases}

where :math:`A(\lambda)=\text{diag}(1/\lambda_1^2,1/\lambda_2^2)`,
:math: `f(x,y;\lambda) = \pi^2 \sin(\pi x\lambda_1)\sin(\pi y \lambda_2)`,
and :math:`\Omega=[0,1]\times[0,1]`.

The 2-D input space is sampled with initial i.i.d. uniform
random samples.
We refer to the input space as the parameter space,
and use parameter to refer to a particular
point (e.g., a particular random sample) in this space.
The model is solved for these parameters to generate
"predicted" data.

The parameter space is also sampled with a different ("data-generating") random variable, and the linear map
is applied to generate artificial "observed" data.
We solve the density-based approach problem defined by the predicted inputs and outputs and the
observed output data.
In this problem, the initial uniform probability on the parameter space is updated to a new probability measure
based on the data-consistent inversion framework.
This can be compared to the data-generating distribution through plots and a variety of distance metrics.
"""

import numpy as np
import matplotlib.pyplot as plt
import bet.calculateP.calculateR as calculateR
import bet.sample as samp
import bet.sampling.basicSampling as bsam
import bet.postProcess.compareP as compP
from myModel import my_model

# Define the sampler that will be used to create the discretization
# object, which is the fundamental object used by BET to compute
# solutions to the stochastic inverse problem.
# The sampler and my_model is the interface of BET to the model,
# and it allows BET to create input/output samples of the model.
sampler = bsam.sampler(my_model)

# Initialize 2-dimensional input parameter sample set object
input_samples = samp.sample_set(2)

# Set parameter domain
input_samples.set_domain(np.array([[3.0, 6.0],
                                   [1.0, 5.0]]))

num_samples = int(1E4)
'''
Suggested changes for user:

Try num_samples = 1E3 and 1E4.
What happens when num_samples = 1E2?
'''

# Generate samples on the parameter space
input_samples = sampler.random_sample_set('uniform', input_samples, num_samples=num_samples)

# Create the prediction discretization object using the input samples
disc_predict = sampler.compute_qoi_and_create_discretization(input_samples)

# Generate observed data
sampler_obs = bsam.sampler(my_model)

# Initialize 3-dimensional input parameter sample set object
input_samples_obs = samp.sample_set(2)

# Set parameter domain
input_samples_obs.set_domain(input_samples.get_domain())

# Generate samples on the parameter space
beta_a = 2.0  # a parameter for beta distribution
beta_b = 2.0  # b parameter for beta distribution

'''
Suggested changes for user:

Try changing beta_a and beta_b to shift the data-generating distribution.
Try beta_a = 5, beta_b = 2.
Try beta_a = 0.5, beta_b = 3

Both parameters must be non-negative.
'''
domain_obs = input_samples_obs.get_domain()

input_samples_obs = sampler_obs.random_sample_set([['beta', {'a': beta_a, 'b': beta_b, 'loc': domain_obs[0, 0],
                                                             'scale': domain_obs[0, 1] - domain_obs[0, 0]}],
                                                   ['beta', {'a': beta_a, 'b': beta_b, 'loc': domain_obs[1, 0],
                                                             'scale': domain_obs[1, 1] - domain_obs[1, 0]}]],
                                                  input_samples_obs, num_samples=int(1E3))
disc_obs = sampler_obs.compute_qoi_and_create_discretization(input_samples_obs)

# Set probability set for predictions
disc_predict.set_output_observed_set(disc_obs.get_output_sample_set())


# Calculate initial total variation of marginals
comp_init = compP.compare(disc_predict, disc_obs, set1_init=True, set2_init=True)
print("Initial TV of Marginals")
for i in range(2):
    print(comp_init.distance_marginal_quad(i=i, compare_factor=0.2, epsrel=1.0e-3, limit=100))

print("------------------------------------------------------")

invert_to = 'idci_kde'  # 'multivariate_gaussian', 'expon', or 'beta'

'''
Suggested changes for user:

Try changing the type of probability measure to invert to:
'idci_kde': iDCI weighted marginal kernel density estimate
'multivariate_gaussian': fit a multivariate Gaussian distribution
'beta': fit a beta distribution
'expon': fit an exponential distribution (useful if beta_a or beta_b <= 1)

'''

if invert_to == 'multivariate_gaussian':
    # Invert to multivariate Gaussian
    print("Multivariate Gaussian")
    calculateR.invert_to_multivariate_gaussian(disc_predict)
elif invert_to == 'beta':
    # Invert and fit Beta distribution
    print("Beta Distribution")
    calculateR.invert_to_random_variable(disc_predict, rv='beta')
elif invert_to == 'expon':
    # Invert and fit Beta distribution
    print("Beta Distribution")
    calculateR.invert_to_random_variable(disc_predict, rv='expon')
elif invert_to == 'idci_kde':
    print("iDCI Weighted Marginal Kernel Density Estimate")
    calculateR.invert_to_marginal_kde(disc_predict, use_idci=True)
else:
    raise RuntimeError("Not an acceptable type of Inversion.")


# Calculate Total Variation between updated marginals and data-generating marginals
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

# Calculate updated total variation
comp_init = compP.compare(disc_predict, disc_obs, set1_init=False, set2_init=True)
print("Updated TV of Marginals")
for i in range(2):
    print(comp_init.distance_marginal_quad(i=i, compare_factor=0.2, epsrel=1.0e-3, limit=1000))
