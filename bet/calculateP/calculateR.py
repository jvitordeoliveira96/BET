# Copyright (C) 2014-2020 The BET Development Team

r"""
This module contains functions for the density-based approach that utilizes a ratio of observed to predicted densities
to update an initial density on the parameter space.

* :meth:`~bet.calculateP.calculateR.generate_output_kdes` generates joint KDEs on output sets.
* :meth:`~bet.calculateP.calculateR.generate_output_marginal_kdes` generates marginal KDEs on output sets.
* :meth:`~bet.calculateP.calculateR.invert_to_kde` solves SIP for weighted KDEs.
* :meth:`~bet.calculateP.calculateR.invert_to_gmm` solves SIP for a Gaussian Mixture Model.
* :meth:`~bet.calculateP.calculateR.invert_to_multivariate_gaussian` solves SIP for a multivariate Gaussian.
* :meth:`~bet.calculateP.calculateR.invert_to_random_variable` solves SIP for random variables.
* :meth:`~bet.calculateP.calculateR.invert_rejection_sampling` solves SIP with rejection sampling.

"""
import bet.sample
import numpy as np
import logging
from tqdm import tqdm



def generate_output_kdes(discretization, bw_method=None):
    """
    Generate Kernel Density Estimates on predicted and observed output sample sets.

    :param discretization: Discretization used to calculate KDes
    :type discretization: :class:`bet.sample.discretization`
    :param bw_method: bandwidth method for `scipy.stats.gaussian_kde`.
        See https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html.
    :type bw_method: str

    :returns: prediction set, prediction kdes, observation set, observation kdes, number of clusters
    :rtype: :class:`bet.discretization.sample_set`, list, :class:`bet.discretization.sample_set`, list, int
    """
    from scipy.stats import gaussian_kde
    discretization.local_to_global()

    predict_set = discretization.get_output_sample_set()
    obs_set = discretization.get_output_observed_set()
    if predict_set.get_region() is None or obs_set.get_region() is None:
        predict_set.set_region(np.array([0] * predict_set.check_num()))
        obs_set.set_region(np.array([0] * obs_set.check_num()))

    if predict_set.get_cluster_maps() is None:
        num_clusters = int(np.max(predict_set.get_region()) + 1)
    else:
        num_clusters = len(predict_set.get_cluster_maps())

    predict_kdes = []
    obs_kdes = []
    for i in range(num_clusters):
        if predict_set.get_cluster_maps() is not None:
            if len(predict_set.get_cluster_maps()) > 1:
                if predict_set.get_weights_init() is None:
                    predict_kdes.append(gaussian_kde(predict_set.get_cluster_maps()[i].T, bw_method=bw_method))
                else:
                    predict_pointer = np.where(predict_set.get_region() == i)[0]
                    weights = predict_set.get_weights()[predict_pointer]
                    predict_kdes.append(gaussian_kde(predict_set.get_cluster_maps()[i].T, bw_method=bw_method,
                                                     weights=weights))
            else:
                predict_kdes.append(None)
        else:
            predict_pointer = np.where(predict_set.get_region() == i)[0]
            if len(predict_pointer) > 1:
                if predict_set.get_weights_init() is None:
                    predict_kdes.append(gaussian_kde(predict_set.get_values()[predict_pointer].T, bw_method=bw_method))
                else:
                    weights = predict_set.get_weights()[predict_pointer]
                    predict_kdes.append(gaussian_kde(predict_set.get_values()[predict_pointer].T, bw_method=bw_method,
                                                     weights=weights))
            else:
                predict_kdes.append(None)

        if obs_set.get_cluster_maps() is not None:
            if len(obs_set.get_cluster_maps()) > 1:
                obs_kdes.append(gaussian_kde(obs_set.get_cluster_maps()[i].T, bw_method=bw_method))
            else:
                obs_kdes.append(None)
        else:
            obs_pointer = np.where(obs_set.get_region() == i)[0]
            if len(obs_pointer) > 1:
                obs_kdes.append(gaussian_kde(obs_set.get_values()[obs_pointer].T, bw_method=bw_method))
            else:
                obs_kdes.append(None)
    return predict_kdes, obs_kdes, num_clusters


def generate_output_marginal_kdes(discretization, bw_method=None, QoI_spaces=None):
    """
    Generate marginal KDEs on predicted and observed output sample sets.

    :param discretization: Discretization used to calculate KDEs
    :type discretization: :class:`bet.sample.discretization`
    :param bw_method: bandwidth method for `scipy.stats.gaussian_kde`.
        See https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html.
    :type bw_method: str
    :param QoI_spaces: list of output-dimension lists defining each marginal
        or joint KDE. Defaults to one 1D KDE for each output dimension.
    :type QoI_spaces: list

    :returns: prediction KDEs, observation KDEs, number of clusters.
        Each KDE list is indexed by requested QoI space and then cluster.
    :rtype: list, list, int
    """
    from scipy.stats import gaussian_kde

    discretization.local_to_global()
    predict_set = discretization.get_output_sample_set()
    obs_set = discretization.get_output_observed_set()

    if predict_set.get_region() is None or obs_set.get_region() is None:
        if predict_set.get_region() is None:
            predict_set.set_region(np.array([0] * predict_set.check_num()))
        if obs_set.get_region() is None:
            obs_set.set_region(np.array([0] * obs_set.check_num()))

    if predict_set.get_cluster_maps() is None:
        num_clusters = int(np.max(predict_set.get_region()) + 1)
    else:
        num_clusters = len(predict_set.get_cluster_maps())

    if not QoI_spaces:
        QoI_spaces = [[dimension] for dimension in range(predict_set.get_dim())]
    for qoi_space in QoI_spaces:
        if not qoi_space:
            raise ValueError("Each QoI space must contain at least one output dimension.")
        if any(not isinstance(dimension, (int, np.integer)) or
               dimension < 0 or dimension >= predict_set.get_dim() or
               dimension >= obs_set.get_dim()
               for dimension in qoi_space):
            raise ValueError("QoI space dimensions must be valid for both output sample sets.")

    predict_marginal_kdes = [[] for _ in QoI_spaces]
    obs_marginal_kdes = [[] for _ in QoI_spaces]

    for cluster in range(num_clusters):
        for sample_set, marginal_kdes, is_prediction in (
                (predict_set, predict_marginal_kdes, True),
                (obs_set, obs_marginal_kdes, False)):
            cluster_maps = sample_set.get_cluster_maps()
            if cluster_maps is not None:
                if len(cluster_maps) <= 1:
                    for kdes_for_space in marginal_kdes:
                        kdes_for_space.append(None)
                    continue
                values = cluster_maps[cluster]
                weights = None
                if is_prediction and sample_set.get_weights_init() is not None:
                    pointer = np.where(sample_set.get_region() == cluster)[0]
                    weights = sample_set.get_weights()[pointer]
            else:
                pointer = np.where(sample_set.get_region() == cluster)[0]
                values = sample_set.get_values()[pointer]
                weights = None
                if is_prediction and sample_set.get_weights_init() is not None:
                    weights = sample_set.get_weights()[pointer]

            for space_index, qoi_space in enumerate(QoI_spaces):
                if len(values) > 1:
                    marginal_kdes[space_index].append(gaussian_kde(
                        values[:, qoi_space].T, bw_method=bw_method, weights=weights))
                else:
                    marginal_kdes[space_index].append(None)

    return predict_marginal_kdes, obs_marginal_kdes, num_clusters


def invert(discretization, bw_method=None):
    """
    Solve the data consistent stochastic inverse problem, solving for input sample weights.

    :param discretization: Discretization on which to perform inversion.
    :type discretization: :class:`bet.sample.discretization`
    :param bw_method: bandwidth method for `scipy.stats.gaussian_kde`.
        See https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html.
    :type bw_method: str

    :return: acceptance rate, mean acceptance rate, pointers for samples to clusters
    :rtype: list, `np.ndarray`, list
    """
    predict_kdes, obs_kdes, num_clusters = generate_output_kdes(discretization, bw_method)
    predict_set = discretization.get_output_sample_set()
    

    rs = []
    r = []
    lam_ptr = []
    weights = np.zeros((discretization.get_output_sample_set().check_num(), ))
    weights_init = np.ones((discretization.get_output_sample_set().check_num(), )) if discretization.get_input_sample_set().get_weights_init() is None else discretization.get_input_sample_set().get_weights()

    for i in range(num_clusters):
        predict_pointer = np.where(predict_set.get_region() == i)[0]
        # First compute the rejection ratio
        if predict_set.get_cluster_maps() is None:
            vals = predict_set.get_values()[predict_pointer]
        else:
            vals = predict_set.get_cluster_maps()[i]
        if len(predict_pointer) > 0:
            r_vals = np.divide(obs_kdes[i](vals.T), predict_kdes[i](vals.T))
            r_mean = np.mean(r_vals)
            rs.append(r_mean)
            r.append(r_vals / r_mean)
        else:
            r.append(None)
            rs.append(None)
        weights[predict_pointer] = r[i]
        lam_ptr.append(predict_pointer)
    discretization.get_input_sample_set().set_weights(weights)
    discretization.get_output_sample_set().set_weights(weights)
    discretization.get_input_sample_set().set_weights_init(weights_init)
    discretization.get_output_sample_set().set_weights_init(weights_init)
    return rs, r, lam_ptr, num_clusters


def invert_to_kde(discretization, bw_method=None):
    """Deprecated alias for :func:`invert_to_marginal_kde`."""
    logging.warning("invert_to_kde is outdated and will be removed in a future version; "
                    "use invert_to_marginal_kde instead.")
    return invert_to_marginal_kde(discretization, bw_method)

def invert_to_joint_kde(discretization, bw_method=None):
    """
    Solve the data consistent stochastic inverse problem, solving for a weighted kernel density estimate of the joint distributions.

    :param discretization: Discretization on which to perform inversion.
    :type discretization: :class:`bet.sample.discretization`
    :param bw_method: bandwidth method for `scipy.stats.gaussian_kde`.
        See https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html.
    :type bw_method: str

    :return: weighted joint KDEs and cluster weights
    :rtype: list, `np.ndarray`
    """
    from scipy.stats import gaussian_kde

    #predict_kdes, obs_kdes, num_clusters = generate_output_kdes(discretization, bw_method)

    rs, r, lam_ptr, num_clusters = invert(discretization, bw_method)

    obs_set = discretization.get_output_observed_set()

    # Compute a weighted joint KDE for each cluster.
    joint_kdes = []
    cluster_weights = []
    num_obs = obs_set.check_num()

    params = discretization.get_input_sample_set().get_values()

    for i in range(num_clusters):
        cluster_weights.append(len(np.where(obs_set.get_region() == i)[0]) / num_obs)
    for j in range(num_clusters):
        if r[j] is not None:
            joint_kdes.append(gaussian_kde(params[lam_ptr[j], :].T, weights=r[j], bw_method=bw_method))
        else:
            joint_kdes.append(None)
    discretization.get_input_sample_set().set_prob_type("kde")
    discretization.get_input_sample_set().set_prob_parameters((joint_kdes, cluster_weights))
    print('Diagnostic for clusters [sample average of ratios in each cluster]: ', rs)
    return joint_kdes, cluster_weights

def invert_to_marginal_kde(discretization, bw_method=None, use_idci = False, QoI_spaces=None):
    """
    Solve the data consistent stochastic inverse problem, solving for a weighted kernel density estimate of the marginal distribution.

    :param discretization: Discretization on which to perform inversion.
    :type discretization: :class:`bet.sample.discretization`
    :param bw_method: bandwidth method for `scipy.stats.gaussian_kde`.
        See https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html.
    :type bw_method: str

    :return: marginal probabilities and cluster weights
    :rtype: list, `np.ndarray`

    The predicted and observed output sample sets are also configured with
    marginal KDEs, allowing their marginals to be evaluated with
    :meth:`bet.sample.sample_set.marginal_pdf`.
    """
    from scipy.stats import gaussian_kde

    #predict_kdes, obs_kdes, num_clusters = generate_output_kdes(discretization, bw_method)
    if use_idci:
        rs, r, lam_ptr, num_clusters = invert_idci(discretization, bw_method=bw_method, QoI_spaces=QoI_spaces)
    else:
        rs, r, lam_ptr, num_clusters = invert(discretization, bw_method)

    obs_set = discretization.get_output_observed_set()

    # Compute marginal probabilities for each parameter and initial condition.
    param_marginals = []
    cluster_weights = []
    num_obs = obs_set.check_num()

    input_dim = discretization.get_input_sample_set().get_dim()
    params = discretization.get_input_sample_set().get_values()

    for i in range(num_clusters):
        cluster_weights.append(len(np.where(obs_set.get_region() == i)[0]) / num_obs)
    for i in range(input_dim):
        param_marginals.append([])
        for j in range(num_clusters):
            if r[j] is not None:
                param_marginals[i].append(gaussian_kde(params[lam_ptr[j], i], weights=r[j], bw_method=bw_method))
            else:
                param_marginals[i].append(None)
    discretization.get_input_sample_set().set_prob_type("kde")
    discretization.get_input_sample_set().set_prob_parameters((param_marginals, cluster_weights))

    predict_output_marginals, obs_output_marginals, _ = (
        generate_output_marginal_kdes(discretization, bw_method))
    predict_output_set = discretization.get_output_sample_set()
    obs_output_set = discretization.get_output_observed_set()
    predict_output_set.set_prob_type("kde")
    predict_output_set.set_prob_parameters(
        (predict_output_marginals, cluster_weights))
    obs_output_set.set_prob_type("kde")
    obs_output_set.set_prob_parameters(
        (obs_output_marginals, cluster_weights))

    print('Diagnostic for clusters [sample average of ratios in each cluster]: ', rs)
    return param_marginals, cluster_weights


def invert_idci(discretization, 
                bw_method=None, 
                QoI_spaces=None, 
                num_epochs=1,
                r_init=1,
                pred_tol=1e-12,
                ratio_tol=0.1,
                KL_tol=1e-7,
                KL_update_rel_tol = 1e-2,
                verbose=False):
    """
    Solve the data consistent stochastic inverse problem, solving for a weighted kernel density estimate of the marginal distribution.

    :param discretization: Discretization on which to perform inversion.
    :type discretization: :class:`bet.sample.discretization`
     :param QoI_spaces: list of QoI spaces to use for inversion. If empty, all QoI spaces 1D marginals will be used.
    :param num_epochs: maximum number of iterative updates to perform.
    :type num_epochs: int
    :param r_init: initial value for the sample-wise likelihood ratios.
    :type r_init: float
    :param pred_tol: tolerance for convergence of the predicted marginal probabilities.
    :type pred_tol: float
    :param ratio_tol: tolerance for convergence of the likelihood ratios.
    :type ratio_tol: float
    :param KL_tol: tolerance for the Kullback-Leibler divergence from the observed marginal.
    :type KL_tol: float
    :param KL_update_rel_tol: relative tolerance for updating the KL divergence.
    :type KL_update_rel_tol: float
    :param verbose: whether to print iteration diagnostics.
    :type verbose: bool
    
    See https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html.
    :type bw_method: str
    :type QoI_spaces: list 

    :return: marginal probabilities and cluster weights
    :rtype: list, `np.ndarray`
    """
    from scipy.stats import gaussian_kde

    _, obs_kdes, num_clusters = generate_output_marginal_kdes(discretization,
                                                               bw_method,
                                                               QoI_spaces=QoI_spaces)

    predict_set = discretization.get_output_sample_set()
    predict_values = predict_set.get_values()
    predict_maps = predict_set.get_cluster_maps()

    lam_ptr = []
    rs = []
    r = []
    weights = np.zeros((discretization.get_output_sample_set().check_num(), ))
    weights_init = np.ones((discretization.get_output_sample_set().check_num(), )) if discretization.get_input_sample_set().get_weights_init() is None else discretization.get_input_sample_set().get_weights()

    for i in range(num_clusters):
        predict_pointer = np.where(predict_set.get_region() == i)[0]
        if len(predict_pointer) > 0:
            cluster_obs_kdes = [kdes[i] for kdes in obs_kdes]
            if predict_maps is None:
                cluster_predict_values = predict_values[predict_pointer]
            else:
                cluster_predict_values = predict_maps[i]
                if len(cluster_predict_values) != len(predict_pointer):
                    raise ValueError(
                        "Predicted cluster map {} has {} samples, but its "
                        "region contains {} samples."
                        .format(i, len(cluster_predict_values),
                                len(predict_pointer))
                    )
            ratio_history, epoch_count, qoi_count, _ = _iterative_dci(
                cluster_predict_values,
                cluster_obs_kdes,
                num_epochs=num_epochs,
                r_init=r_init,
                pred_tol=pred_tol,
                ratio_tol=ratio_tol,
                KL_tol=KL_tol,
                KL_update_rel_tol=KL_update_rel_tol,
                verbose=verbose,
                QoI_spaces=QoI_spaces)
            # Use the final completed QoI update for this cluster.
            cluster_ratios = ratio_history[:, qoi_count - 1, epoch_count - 1]
            r.append(cluster_ratios)
            rs.append(cluster_ratios.mean())
            weights[predict_pointer] = cluster_ratios
        else:
            r.append(None)
            rs.append(None)
        lam_ptr.append(predict_pointer)

    discretization.get_input_sample_set().set_weights(weights)
    discretization.get_output_sample_set().set_weights(weights)
    discretization.get_input_sample_set().set_weights_init(weights_init)
    discretization.get_output_sample_set().set_weights_init(weights_init)
    
    return rs, r, lam_ptr, num_clusters
    

    
    

def invert_rejection_sampling(discretization, bw_method=None):
    """
    Solve the data consistent stochastic inverse problem by rejection sampling.

    :param discretization: Discretization on which to perform inversion.
    :type discretization: :class:`bet.sample.discretization`
    :param bw_method: bandwidth method for `scipy.stats.gaussian_kde`.
        See https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html.
    :type bw_method: str

    :return: sample set containing samples
    :rtype: :class:`bet.sample.sample_set`
    """
    # predict_kdes, obs_kdes, num_clusters = generate_output_kdes(discretization, bw_method)

    rs, r, lam_ptr, num_clusters = invert(discretization, bw_method)

    discretization.get_input_sample_set().local_to_global()
    new_vals = []
    for i in range(num_clusters):
        check = np.random.uniform(low=0, high=1, size=r[i].size)  # create random uniform weights to check r against
        new_r = r[i] / np.max(r[i])  # normalize weights
        idx = np.where(new_r >= check)[0]  # rejection criterion
        new_vals.append(discretization.get_input_sample_set().get_values()[lam_ptr[i][idx]])
    vals = np.vstack(new_vals)
    new_set = bet.sample.sample_set(discretization.get_input_sample_set().get_dim())
    new_set.set_values(vals)
    n = vals.shape[0]
    probs = np.ones((n, )) / float(n)
    new_set.set_probabilities(probs)
    domain = []
    for i in range(new_set.get_dim()):
        x_max = np.max(vals[:, i])
        x_min = np.min(vals[:, i])
        domain.append([x_min, x_max])
    domain = np.array(domain)
    new_set.set_domain(domain)
    new_set.global_to_local()

    return new_set


def invert_to_gmm(discretization, bw_method=None):
    """
    Solve the data consistent stochastic inverse problem, solving for a Gaussian mixture model.

    :param discretization: Discretization on which to perform inversion.
    :type discretization: :class:`bet.sample.discretization`
    :param bw_method: bandwidth method for `scipy.stats.gaussian_kde`.
        See https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html.
    :type bw_method: str

    :return: means, covariances, and weights for Gaussians
    :rtype: list, list, list
    """
    def weighted_mean_and_cov(x, weights):
        sum_weights = np.sum(weights)
        mean1 = []
        for i in range(x.shape[1]):
            mean1.append((np.sum(x[:, i] * weights)/sum_weights))
        mean1 = np.array(mean1)

        cov1 = np.zeros((x.shape[1], x.shape[1]))
        for i in range(x.shape[0]):
            val = x[i, :] - mean1
            cov1 += weights[i] * np.outer(val, val)
        cov1 = cov1 / sum_weights
        return mean1, cov1

    #predict_kdes, obs_kdes, num_clusters = generate_output_kdes(discretization, bw_method)

    rs, r, lam_ptr, num_clusters = invert(discretization, bw_method)

    obs_set = discretization.get_output_observed_set()

    # Compute multivariate normal for each cluster
    means = []
    covariances = []
    cluster_weights = []
    num_obs = obs_set.check_num()

    input_dim = discretization.get_input_sample_set().get_dim()
    params = discretization.get_input_sample_set().get_values()

    for i in range(num_clusters):
        cluster_weights.append(len(np.where(obs_set.get_region() == i)[0]) / num_obs)
        if r[i] is not None:
            mean, cov = weighted_mean_and_cov(params[lam_ptr[i], :], r[i])
            means.append(mean)
            covariances.append(cov)
        else:
            means.append(None)
            covariances.append(None)

    discretization.get_input_sample_set().set_prob_type("gmm")
    discretization.get_input_sample_set().set_prob_parameters((means, covariances, cluster_weights))
    print('Diagnostic for clusters [sample average of ratios in each cluster]: ', rs)
    return means, covariances, cluster_weights


def invert_to_multivariate_gaussian(discretization, bw_method=None):
    """
    Solve the data consistent stochastic inverse problem, solving for a multivariate Gaussian.

    :param discretization: Discretization on which to perform inversion.
    :type discretization: :class:`bet.sample.discretization`
    :param bw_method: bandwidth method for `scipy.stats.gaussian_kde`.
        See https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html.
    :type bw_method: str

    :return: marginal probabilities and cluster weights
    :rtype: list, `np.ndarray`
    """
    def weighted_mean_and_cov(x, weights):
        sum_weights = np.sum(weights)
        mean1 = []
        for i in range(x.shape[1]):
            mean1.append((np.sum(x[:, i] * weights)/sum_weights))
        mean1 = np.array(mean1)

        cov1 = np.zeros((x.shape[1], x.shape[1]))
        for i in range(x.shape[0]):
            val = x[i, :] - mean1
            cov1 += weights[i] * np.outer(val, val)
        cov1 = cov1 / sum_weights
        return mean1, cov1

    #predict_kdes, obs_kdes, num_clusters = generate_output_kdes(discretization, bw_method)

    rs, r, lam_ptr, num_clusters = invert(discretization, bw_method)

    obs_set = discretization.get_output_observed_set()

    # Compute multivariate normal
    cluster_weights = []
    num_obs = obs_set.check_num()

    params = discretization.get_input_sample_set().get_values()
    total_weights = np.zeros((discretization.get_input_sample_set().check_num(), ))

    for i in range(num_clusters):
        cluster_weights.append(len(np.where(obs_set.get_region() == i)[0]) / num_obs)
        total_weights[lam_ptr[i]] = r[i] * cluster_weights[i]
    mean, cov = weighted_mean_and_cov(params, total_weights)
    means = [mean]
    covariances = [cov]
    cluster_weights = [1.0]

    discretization.get_input_sample_set().set_prob_type("gmm")
    discretization.get_input_sample_set().set_prob_parameters((means, covariances, cluster_weights))
    print('Diagnostic for clusters [sample average of ratios in each cluster]: ', rs)
    return means, covariances, cluster_weights


def invert_to_random_variable(discretization, rv, num_reweighted=10000, bw_method=None):
    """
    Solve the data consistent stochastic inverse problem, fitting a random variable.

    `rv` can take multiple types of formats depending on type of distribution.

    A string is used for the same distribution with default parameters in each dimension.
    ex. rv = 'uniform' or rv = 'beta'

    A list or tuple of length 2 is used for the same distribution with  fixed user-defined parameters in each dimension
    as a dictionary.
    ex. rv = ['uniform', {'floc':-2, 'fscale':5}] or rv = ['beta', {'fa': 2, 'fb':5, 'floc':-2, 'fscale':5}]

    A list of length dim which entries of lists or tuples of length 2 is used for different distributions with fixed
    user-defined parameters in each dimension as a dictionary.
    ex. rv = [['uniform', {'floc':-2, 'fscale':5}],
              ['beta', {'fa': 2, 'fb':5, 'floc':-2, 'fscale':5}]]

    :param discretization: Discretization on which to perform inversion.
    :type discretization: :class:`bet.sample.discretization`
    :param rv: Type and parameters for continuous random variables.
    :type rv: str, list, or tuple
    :param num_reweighted: number of reweighted samples for fitting
    :type num_reweighted: int
    :param bw_method: bandwidth method for `scipy.stats.gaussian_kde`.
        See https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html.
    :type bw_method: str

    :return: marginal probabilities and cluster weights
    :rtype: list, `np.ndarray`
    """
    import scipy.stats as stats

    dim = discretization.get_input_sample_set().get_dim()
    if type(rv) is str:
        rv = [[rv, {}]] * dim
    elif type(rv) in (list, tuple):
        if len(rv) == 2 and type(rv[0]) is str and type(rv[1]) is dict:
            rv = [rv] * dim
        elif len(rv) != dim:
            raise bet.sample.dim_not_matching("rv has fewer entries than the dimension.")
    else:
        raise bet.sample.wrong_input("rv must be a string, list, or tuple.")

    # predict_kdes, obs_kdes, num_clusters = generate_output_kdes(discretization, bw_method)

    rs, r, lam_ptr, num_clusters = invert(discretization, bw_method)

    obs_set = discretization.get_output_observed_set()

    # Compute multivariate normal
    cluster_weights = []
    num_obs = obs_set.check_num()

    params = discretization.get_input_sample_set().get_values()
    total_weights = np.zeros((discretization.get_input_sample_set().check_num(), ))

    for i in range(num_clusters):
        cluster_weights.append(len(np.where(obs_set.get_region() == i)[0]) / num_obs)
        total_weights[lam_ptr[i]] = r[i] * cluster_weights[i]
    total_weights = np.round(num_reweighted * total_weights/np.sum(total_weights)).astype(int)
    reweighted_vals = np.repeat(params, total_weights, axis=0)

    prob_params = []
    for i in range(dim):
        pp = [rv[i][0], {}]
        rv_continuous = getattr(stats, rv[i][0])
        A = rv_continuous.fit(reweighted_vals[:, i], **rv[i][1])
        if len(A) == 2:
            pp[1]['loc'] = A[0]
            pp[1]['scale'] = A[1]
        elif len(A) == 3:
            pp[1]['a'] = A[0]
            pp[1]['loc'] = A[1]
            pp[1]['scale'] = A[2]
        elif len(A) == 4:
            pp[1]['a'] = A[0]
            pp[1]['b'] = A[1]
            pp[1]['loc'] = A[2]
            pp[1]['scale'] = A[3]
        else:
            raise bet.sample.wrong_input("Type of random variable is not currently supported.")
        prob_params.append(pp)
    discretization.get_input_sample_set().set_prob_type('rv')
    discretization.get_input_sample_set().set_prob_parameters(prob_params)
    print('Random variable fits: ', prob_params)
    print('Diagnostic for clusters [sample average of ratios in each cluster]: ', rs)
    return prob_params


def _iterative_dci(Q_pred_vals, observed_densities, num_epochs=1, r_init=1, 
                  pred_tol=1e-12, ratio_tol=0.1, KL_tol=1e-7, KL_update_rel_tol = 1e-2,
                  verbose=False, QoI_spaces=None):
    '''
    Assume Q_pred_vals is a (num_samples x QoI_num) array of QoI vals 
    associated with initial parameter samples and observed_densities 
    is a list of observed QoI densities for each QoI map (coming from a
    data generating distribution)
    '''
    from scipy.stats import gaussian_kde
    from scipy.stats import entropy



    num_samples, num_QoI = np.shape(Q_pred_vals)

    if QoI_spaces is None:
        QoI_spaces = list(np.arange(num_QoI))
    
    true_obs_probs = []
    for d in range(len(QoI_spaces)):
        true_obs_probs.append(observed_densities[d](Q_pred_vals[:,QoI_spaces[d]].T))
    
    with tqdm(total=100) as pbar:    
        
        if np.size(r_init)==1:  # No initial weighting (possibly from prior iterations)
            rs = np.ones((num_samples, len(QoI_spaces), num_epochs))
            r_current = np.ones(num_samples)
        else:
            r_current = r_init
            rs = np.ones((num_samples, len(QoI_spaces), num_epochs))
            
        kl_from_observed_marginal = np.zeros((len(QoI_spaces), num_epochs))
        
        for k in range(num_epochs):
            
            if verbose is True:
                print('Starting epoch #', k)
            
            for d in range(len(QoI_spaces)):
                r_current /= np.mean(r_current)
                if verbose is True: 
                    print('Iteration #', d)
                    print('Some current r-values:', r_current[0:3])
                pred_dens = gaussian_kde(Q_pred_vals[:,QoI_spaces[d]].T,
                                 weights=r_current)
                # rs_update = np.where(pred_dens(Q_pred_vals[:,QoI_spaces[d]].T)>pred_tol,
                #                         np.divide(observed_densities[d](Q_pred_vals[:,QoI_spaces[d]].T),
                #                         pred_dens(Q_pred_vals[:,QoI_spaces[d]].T)), 0)
                rs_update = np.where(pred_dens(Q_pred_vals[:,QoI_spaces[d]].T)>pred_tol,
                                        np.divide(true_obs_probs[d],
                                        pred_dens(Q_pred_vals[:,QoI_spaces[d]].T)), 0)
                r_current *= rs_update
                rs[:,d,k] = r_current
                if np.abs(np.mean(r_current)-1.0)>ratio_tol:
                    print('Outside of ratio tolerance at epoch #', k+1, ' iteration #', d+1)
                    return rs[:,:d+1,:k+1], k+1, d+1, kl_from_observed_marginal[:,k]
                pbar.update(100/(len(QoI_spaces)*num_epochs))
            
            for d in range(len(QoI_spaces)):
                pred_dens = gaussian_kde(Q_pred_vals[:, QoI_spaces[d]].T, 
                                 weights=r_current)
                current_probs = pred_dens(Q_pred_vals[:,QoI_spaces[d]].T)
                kl_from_observed_marginal[d, k] = entropy(true_obs_probs[d], current_probs) 
            
            if verbose is True:
                print('Epoch #', k)
                print('KL divergences from observed marginals', kl_from_observed_marginal[:,k])
            
            if all( kl < KL_tol for kl in kl_from_observed_marginal[:,k]):
                print('KL divergences from observed marginals all within tolerance at epoch #', k+1)
                return rs[:,:,:k+1], k+1, d+1, kl_from_observed_marginal
            
            if k>0:
                kl_relative_update = np.abs(kl_from_observed_marginal[:,k-1] - kl_from_observed_marginal[:,k]) /\
                                    kl_from_observed_marginal[:,k-1]
                if all(kl_rel < KL_update_rel_tol for kl_rel in kl_relative_update):
                    print('KL divergences from observed marginals are not sufficiently updated at epoch #', k+1)
                    return rs[:,:,:k+1], k+1, d+1, kl_from_observed_marginal
                    
    return rs, k+1, d+1, kl_from_observed_marginal