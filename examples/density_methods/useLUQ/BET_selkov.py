# Copyright (C) 2014-2020 The BET Development Team

import bet.sampling.basicSampling as bsam
import bet.calculateP.calculateR as calculateR
import bet.sampling.useLUQ as useLUQ
import bet.postProcess.compareP as compP
import matplotlib.pyplot as plt
import numpy as np

"""
Use LUQ to solve the Sel'kov model for glycolysis and learn quantities of interest.
This also illustrates several different options available within `calculateR`  to approximate the updated density.

The LUQ package must be installed to run this example.
"""

# sample for prediction set
p_set = bsam.random_sample_set(rv=[['uniform', {'loc': .01, 'scale': 0.114}],
                              ['uniform', {'loc': .05, 'scale': 1.45}]],
                               input_obj=2, num_samples=800)

# sample for observation set
o_set = bsam.random_sample_set(rv=[['beta', {'a': 2, 'b': 2, 'loc': .01, 'scale': 0.114}],
                                   ['beta', {'a': 2, 'b': 2, 'loc': .05, 'scale': 1.45}]],
                               input_obj=2, num_samples=500)

# Construct the predicted time series data
time_start = 2.0
time_end = 6.5
num_time_preds = int((time_end-time_start)*100)  # number of predictions (uniformly space) between [time_start,time_end]
times = np.linspace(time_start, time_end, num_time_preds)

# Initialize and setup LUQ
luq = useLUQ.useLUQ(predict_set=p_set, obs_set=o_set, lb_model=useLUQ.myModel, times=times)
luq.setup()

# Clean the data
time_start_idx = 0
time_end_idx = len(luq.times) - 1
luq.clean_data(tol=5.0e-2, min_knots=3, max_knots=12, 
               filter_method = "splines", filtered_data_coordinates = times)

# Cluster and classify the dynamics
luq.dynamics(cluster_method='kmeans', kwargs={'n_clusters': 3, 'n_init': 10})

# Learn quantities of interest and transform the data
luq.learn_qois_and_transform(num_qoi=2)

# Convert LUQ output to discretization objects
disc1, disc2 = luq.make_disc()

# Set labels
param_labels = [r'$a$', r'$b$']


def plot_input_marginals(discretization, observed_discretization, title):
    input_set = discretization.get_input_sample_set()
    observed_set = observed_discretization.get_input_sample_set()
    all_values = np.vstack((input_set.get_values(), observed_set.get_values()))
    value_min = np.min(all_values, axis=0)
    value_max = np.max(all_values, axis=0)

    for i, label in enumerate(param_labels):
        padding = 0.1 * (value_max[i] - value_min[i])
        values = np.linspace(value_min[i] - padding, value_max[i] + padding, 200)
        plt.figure()
        if input_set.get_prob_type_init() is not None:
            plt.plot(values, input_set.marginal_pdf_init(values, i),
                     label='Initial')
        if input_set.get_prob_type() is not None:
            plt.plot(values, input_set.marginal_pdf(values, i),
                     label='Updated', linestyle='--')
        if observed_set.get_prob_type_init() is not None:
            plt.plot(values, observed_set.marginal_pdf_init(values, i),
                     label='Data-Generating')
        plt.xlabel(label)
        plt.ylabel('Density')
        plt.title(title)
        plt.legend()
        plt.show()


def plot_output_marginals(discretization):
    predict_output_set = discretization.get_output_sample_set()
    observed_output_set = discretization.get_output_observed_set()
    predict_marginals, observed_marginals, num_clusters = (
        calculateR.generate_output_marginal_kdes(discretization))
    observed_regions = observed_output_set.get_region()
    cluster_weights = np.array([
        np.count_nonzero(observed_regions == cluster) /
        observed_output_set.check_num()
        for cluster in range(num_clusters)
    ])
    predict_output_set.set_prob_type('kde')
    predict_output_set.set_prob_parameters((predict_marginals, cluster_weights))
    observed_output_set.set_prob_type('kde')
    observed_output_set.set_prob_parameters((observed_marginals, cluster_weights))

    all_output_values = []
    for output_set in (predict_output_set, observed_output_set):
        values = output_set.get_values()
        if values is not None:
            all_output_values.append(values)
        else:
            cluster_maps = output_set.get_cluster_maps()
            if cluster_maps is not None:
                all_output_values.extend(
                    values for values in cluster_maps if values is not None)
    if not all_output_values:
        raise ValueError("Output sample sets contain no values to plot.")

    all_values = np.vstack(all_output_values)
    value_min = np.min(all_values, axis=0) - 0.1
    value_max = np.max(all_values, axis=0) + 0.1
    for dimension in range(predict_output_set.get_dim()):
        padding = 0.05 * (value_max[dimension] - value_min[dimension])
        values = np.linspace(value_min[dimension] - padding,
                             value_max[dimension] + padding, 200)
        plt.figure()
        plt.plot(values, predict_output_set.marginal_pdf(values, dimension),
                 label='Predicted')
        plt.plot(values, observed_output_set.marginal_pdf(values, dimension),
                 label='Observed', linestyle='--')
        plt.xlabel('Output dimension {}'.format(dimension))
        plt.ylabel('Density')
        plt.legend()
        plt.show()


# Calculate initial total variation
comp_init = compP.compare(disc1, disc2, set1_init=True, set2_init=True)
print("Initial TV")
for i in range(2):
    print(comp_init.distance_marginal_quad(i=i, compare_factor=0.2,  epsrel=1.0e-3, limit=100))
# Invert to multivariate Gaussian
print("------------------------------------------------------")
print("Multivariate Gaussian")
calculateR.invert_to_multivariate_gaussian(disc1)

# Plot marginal probabilities and calculate total variations between probability measures
plot_input_marginals(disc1, disc2, "Multivariate Gaussian")

# Calculate updated total variation
comp_init = compP.compare(disc1, disc2, set1_init=False, set2_init=True)
print("Updated TV")
for i in range(2):
    print(comp_init.distance_marginal_quad(i=i, compare_factor=0.2,  epsrel=1.0e-3, limit=100))

# Invert to Gaussian Mixture Model
print("------------------------------------------------------")
print("Gaussian Mixture Model")
calculateR.invert_to_gmm(disc1)
plot_input_marginals(disc1, disc2, "Gaussian Mixture Model")
# Calculate updated total variation
comp_init = compP.compare(disc1, disc2, set1_init=False, set2_init=True)
print("Updated TV")
for i in range(2):
    print(comp_init.distance_marginal_quad(i=i, compare_factor=0.2,  epsrel=1.0e-3, limit=100))

print("------------------------------------------------------")
print("Weighted Kernel Density Estimate using iDCI")
calculateR.invert_to_marginal_kde(disc1, use_idci=True)
plot_input_marginals(disc1, disc2, "Weighted KDEs using iDCI")
plot_output_marginals(disc1)
# Calculate updated total variation
comp_init = compP.compare(disc1, disc2, set1_init=False, set2_init=True)
print("Updated TV")
for i in range(2):
    print(comp_init.distance_marginal_quad(i=i, compare_factor=0.2,  epsrel=1.0e-3, limit=100))

# print("------------------------------------------------------")
# print("Beta distribution")

calculateR.invert_to_random_variable(disc1, rv='beta')
plot_input_marginals(disc1, disc2, "Fitted Beta Distribution")
# Calculate updated total variation
comp_init = compP.compare(disc1, disc2, set1_init=False, set2_init=True)
print("Updated TV")
for i in range(2):
    print(comp_init.distance_marginal_quad(i=i, compare_factor=0.2,  epsrel=1.0e-3, limit=100))
