#! /usr/bin/env python

# Copyright (C) 2014-2020 The BET Development Team

"""
This example solves a stochastic inverse problem for a
linear 3-to-2 map with a density-based method.
We refer to the map as the QoI map,
or just a QoI. We refer to the range of the QoI map as
the data space.
The 3-D input space is sampled with initial i.i.d. uniform
random samples.
We refer to the input space as the parameter space,
and use parameter to refer to a particular
point (e.g., a particular random sample) in this space.
The model, a 3-to-2 linear map is solved for these parameters to generate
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
import bet.postProcess.plotP as plotP
import bet.calculateP.calculateR as calculateR
import bet.sample as samp
import bet.sampling.basicSampling as bsam
import bet.postProcess.compareP as compP
from myModel import my_model

# Set seed
np.random.seed(42)

# Define the sampler that will be used to create the discretization
# object, which is the fundamental object used by BET to compute
# solutions to the stochastic inverse problem.
# The sampler and my_model is the interface of BET to the model,
# and it allows BET to create input/output samples of the model.
sampler = bsam.sampler(my_model)

# Initialize 3-dimensional input parameter sample set object
input_samples = samp.sample_set(3)

# Set parameter domain
input_samples.set_domain(np.repeat([[0.0, 1.0]], 3, axis=0))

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
input_samples_obs = samp.sample_set(3)

# Set parameter domain
input_samples_obs.set_domain(np.repeat([[0.0, 1.0]], 3, axis=0))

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

input_samples_obs = sampler_obs.random_sample_set(['beta', {'a': beta_a, 'b': beta_b}],
                                                  input_samples_obs, num_samples=int(1E3))
disc_obs = sampler_obs.compute_qoi_and_create_discretization(input_samples_obs)

# Set probability set for predictions
disc_predict.set_output_observed_set(disc_obs.get_output_sample_set())


# Calculate initial total variation of marginals
comp_init = compP.compare(disc_predict, disc_obs, set1_init=True, set2_init=True)
print("Initial TV of Marginals")
for i in range(3):
    print(comp_init.distance_marginal_quad(i=i, compare_factor=0.2, epsrel=1.0e-3, limit=100))

print("------------------------------------------------------")

predict_marginal_kdes, obs_marginal_kdes, num_clusters = calculateR.generate_output_marginal_kdes(disc_predict)
weights = disc_predict.get_output_sample_set().get_weights()
# Plot each output dimension's predicted and observed marginal densities.
predict_values = disc_predict.get_output_sample_set().get_values()
obs_values = disc_predict.get_output_observed_set().get_values()
from scipy.stats import gaussian_kde

for dimension, (predict_kdes, observed_kdes) in enumerate(
        zip(predict_marginal_kdes, obs_marginal_kdes)):
    values = np.concatenate((predict_values[:, dimension], obs_values[:, dimension]))
    x = np.linspace(np.min(values), np.max(values), 200)
    plt.figure()
    plt.hist(predict_values[:, dimension], bins=20, range=(x[0], x[-1]),
             density=True, alpha=0.25, color="tab:blue", label="Predicted histogram")
    plt.hist(obs_values[:, dimension], bins=20, range=(x[0], x[-1]),
             density=True, alpha=0.25, color="tab:orange", label="Observed histogram")
    for cluster, (predict_kde, observed_kde) in enumerate(zip(predict_kdes, observed_kdes)):
        cluster_label = "" if num_clusters == 1 else " (cluster {})".format(cluster)
        if predict_kde is not None:
            plt.plot(x, predict_kde(x), color="tab:blue",
                     label="Predicted{}".format(cluster_label))
        if observed_kde is not None:
            plt.plot(x, observed_kde(x), color="tab:orange",
                     label="Observed{}".format(cluster_label))
    plt.xlabel("Output dimension {}".format(dimension))
    plt.ylabel("Density")
    plt.legend()
plt.show()
#rs, r, lam_ptr, num_clusters = calculateR.invert_idci(disc_predict)
#print(r[0][0:10], rs)


# Plot the inverted marginal density for each parameter dimension.
param_marginals, cluster_weights = calculateR.invert_to_marginal_kde(disc_predict, use_idci=True)
range_theta = np.linspace(0, 1, 100)

parameter_values = input_samples.get_values()
for dimension, marginal_kdes in enumerate(param_marginals):
    x = np.linspace(np.min(parameter_values[:, dimension]),
                    np.max(parameter_values[:, dimension]), 200)
    plt.figure()
    for cluster, marginal_kde in enumerate(marginal_kdes):
        if marginal_kde is not None:
            cluster_label = "" if len(marginal_kdes) == 1 else " (cluster {})".format(cluster)
            plt.plot(x, marginal_kde(x),
                     label="Parameter {}{}".format(dimension, cluster_label))
            plt.plot(range_theta,disc_predict.get_input_sample_set().marginal_pdf(range_theta, dimension))
    plt.xlabel("Parameter dimension {}".format(dimension))
    plt.ylabel("Density")
    plt.legend()
plt.show()

# param_marginals, cluster_weights = calculateR.invert_to_marginal_kde(disc_predict, use_idci=True)
# print(disc_predict.get_output_sample_set().get_weights())
# print(disc_predict.get_output_sample_set().get_weights_init())

#print(disc_predict.get_output_sample_set().get_values())

#rs, r, lam_ptr, num_clusters = calculateR.invert_idci(disc_predict)
#print(r[0][0:10], rs)
# calculateR.invert_to_marginal_kde(disc_predict, use_idci=True)
# print(disc_predict.get_output_sample_set().get_weights())
# print(disc_predict.get_output_sample_set().get_weights_init())



predict_marginal_kdes, obs_marginal_kdes, num_clusters = calculateR.generate_output_marginal_kdes(disc_predict)
weights = disc_predict.get_output_sample_set().get_weights()
# Plot each output dimension's predicted and observed marginal densities.
predict_values = disc_predict.get_output_sample_set().get_values()
obs_values = disc_predict.get_output_observed_set().get_values()
from scipy.stats import gaussian_kde

for dimension, (predict_kdes, observed_kdes) in enumerate(
        zip(predict_marginal_kdes, obs_marginal_kdes)):
    values = np.concatenate((predict_values[:, dimension], obs_values[:, dimension]))
    x = np.linspace(np.min(values), np.max(values), 200)
    plt.figure()
    plt.hist(predict_values[:, dimension], bins=20, range=(x[0], x[-1]),
             density=True, alpha=0.25, color="tab:blue", label="Predicted histogram")
    plt.hist(obs_values[:, dimension], bins=20, range=(x[0], x[-1]),
             density=True, alpha=0.25, color="tab:orange", label="Observed histogram")
    for cluster, (predict_kde, observed_kde) in enumerate(zip(predict_kdes, observed_kdes)):
        cluster_label = "" if num_clusters == 1 else " (cluster {})".format(cluster)
        if predict_kde is not None:
            plt.plot(x, predict_kde(x), color="tab:blue",
                     label="Predicted{}".format(cluster_label))
            plt.plot(x, disc_predict.get_output_sample_set().marginal_pdf(x, dimension), color="tab:green",
                     label="Predicted (marginal pdf)")
        if observed_kde is not None:
            plt.plot(x, observed_kde(x), color="tab:orange",
                     label="Observed{}".format(cluster_label))
            plt.plot(x, disc_predict.get_output_observed_set().marginal_pdf(x, dimension), color="tab:red",
                     label="Observed (marginal pdf)")
    plt.xlabel("Output dimension {}".format(dimension))
    plt.ylabel("Density")
    plt.legend()
plt.show()


# Plot the inverted marginal density for each parameter dimension.
parameter_values = input_samples.get_values()
for dimension, marginal_kdes in enumerate(param_marginals):
    x = np.linspace(np.min(parameter_values[:, dimension]),
                    np.max(parameter_values[:, dimension]), 200)
    plt.figure()
    for cluster, marginal_kde in enumerate(marginal_kdes):
        if marginal_kde is not None:
            cluster_label = "" if len(marginal_kdes) == 1 else " (cluster {})".format(cluster)
            plt.plot(x, marginal_kde(x),
                     label="Parameter {}{}".format(dimension, cluster_label))
    plt.xlabel("Parameter dimension {}".format(dimension))
    plt.ylabel("Density")
    plt.legend()
plt.show()
