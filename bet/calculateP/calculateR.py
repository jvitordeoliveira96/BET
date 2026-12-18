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
* :meth:`~bet.calculateP.calculateR.gaussian_copula_transform` applies a Gaussian copula correction to sample weights.

"""
import bet.sample
import numpy as np
import logging
from tqdm import tqdm

from bet.calculateP.copulaP import GaussianCopula, density_cdf


def gaussian_copula_transform(discretization, rs_dci=None, support=(-3, 3),
                              n_grid=512, bw_method=None):
    """
    Correct iDCI sample weights using observed and predicted Gaussian copulas.

    The observed marginal KDEs transform each output dimension to uniform
    scores. A separate Gaussian copula is fitted to observations and to the
    predictions weighted by their current iDCI weights. The likelihood ratio
    of these copulas is applied to the iDCI weights, normalized to mean one,
    and stored on both input and predicted-output sample sets.

    Args:
        discretization: Discretization containing predicted and observed
            output samples.
        rs_dci: Existing iDCI weights, one per predicted sample. If omitted,
            weights are read from the predicted output or input sample set.
        support: Finite support used when converting observed marginal KDEs
            to CDF values.
        n_grid: Number of grid points used by :func:`density_cdf`.
        bw_method: Optional KDE bandwidth method.

    Returns:
        Corrected weights, normalized to have mean one.
    """
    predict_set = discretization.get_output_sample_set()
    observed_set = discretization.get_output_observed_set()
    if observed_set is None:
        raise ValueError("An observed output sample set is required.")

    if rs_dci is None:
        rs_dci = predict_set.get_weights()
    if rs_dci is None:
        rs_dci = discretization.get_input_sample_set().get_weights()
    if rs_dci is None:
        raise ValueError("Existing iDCI weights must be supplied or stored.")

    rs_dci = np.asarray(rs_dci, dtype=float)
    num_predict = predict_set.check_num()
    if rs_dci.shape != (num_predict,):
        raise ValueError("rs_dci must contain one weight per predicted sample.")
    if (not np.all(np.isfinite(rs_dci)) or np.any(rs_dci < 0.0)
            or not np.any(rs_dci > 0.0)):
        raise ValueError("rs_dci must be finite, non-negative, and nonzero.")

    _, observed_marginal_kdes, num_clusters = (
        generate_output_marginal_kdes(discretization, bw_method=bw_method)
    )
    predict_regions = predict_set.get_region()
    observed_regions = observed_set.get_region()
    predict_values = predict_set.get_values()
    observed_values = observed_set.get_values()
    predict_maps = predict_set.get_cluster_maps()
    observed_maps = observed_set.get_cluster_maps()
    log_corrected_weights = np.full(num_predict, -np.inf)

    for cluster in range(num_clusters):
        predict_pointer = np.flatnonzero(predict_regions == cluster)
        if predict_pointer.size == 0:
            continue
        observed_pointer = np.flatnonzero(observed_regions == cluster)
        if observed_pointer.size == 0:
            raise ValueError(
                "No observed output samples are available for cluster {}."
                .format(cluster)
            )

        if predict_maps is None:
            cluster_predict_values = predict_values[predict_pointer]
        else:
            cluster_predict_values = predict_maps[cluster]
        if observed_maps is None:
            cluster_observed_values = observed_values[observed_pointer]
        else:
            cluster_observed_values = observed_maps[cluster]

        if cluster_predict_values is None or cluster_observed_values is None:
            raise ValueError(
                "Output values are unavailable for cluster {}.".format(cluster)
            )
        cluster_predict_values = np.asarray(cluster_predict_values, dtype=float)
        cluster_observed_values = np.asarray(cluster_observed_values, dtype=float)
        cluster_weights = rs_dci[predict_pointer]
        if not np.any(cluster_weights > 0.0):
            continue

        if cluster_predict_values.ndim != 2 or cluster_observed_values.ndim != 2:
            raise ValueError("Predicted and observed output values must be 2D arrays.")
        if cluster_predict_values.shape[0] != predict_pointer.size:
            raise ValueError(
                "Predicted values for cluster {} do not match its region."
                .format(cluster)
            )
        if cluster_observed_values.shape[0] != observed_pointer.size:
            raise ValueError(
                "Observed values for cluster {} do not match its region."
                .format(cluster)
            )

        output_dim = cluster_predict_values.shape[1]
        if output_dim < 2:
            raise ValueError(
                "Gaussian copula correction requires at least two output dimensions."
            )
        if cluster_observed_values.shape[1] != output_dim:
            raise ValueError(
                "Predicted and observed outputs must have matching dimensions."
            )

        for dimension in range(output_dim):
            if observed_marginal_kdes[dimension][cluster] is None:
                raise ValueError(
                    "Observed KDE is unavailable for cluster {}, dimension {}."
                    .format(cluster, dimension)
                )
        u_observed = np.column_stack([
            density_cdf(observed_marginal_kdes[dimension][cluster],
                        cluster_observed_values[:, dimension],
                        support=support, n_grid=n_grid)
            for dimension in range(output_dim)
        ])
        u_predict = np.column_stack([
            density_cdf(observed_marginal_kdes[dimension][cluster],
                        cluster_predict_values[:, dimension],
                        support=support, n_grid=n_grid)
            for dimension in range(output_dim)
        ])

        gaussian_copula_observed = GaussianCopula().fit(u_observed)
        gaussian_copula_predict = GaussianCopula().fit(
            u_predict, weights=cluster_weights
        )
        log_ratio = (
            gaussian_copula_observed.log_density(u_predict)
            - gaussian_copula_predict.log_density(u_predict)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            log_weights = np.log(cluster_weights) + log_ratio
        log_corrected_weights[predict_pointer] = np.where(
            np.isfinite(log_weights), log_weights, -np.inf
        )

    finite_weights = np.isfinite(log_corrected_weights)
    if not np.any(finite_weights):
        raise ValueError("Copula correction produced no finite positive weights.")
    shifted_weights = np.zeros(num_predict)
    shifted_weights[finite_weights] = np.exp(
        log_corrected_weights[finite_weights]
        - np.max(log_corrected_weights[finite_weights])
    )
    mean_weight = np.mean(shifted_weights)
    if not np.isfinite(mean_weight) or mean_weight <= 0.0:
        raise ValueError("Copula correction produced zero total weight.")
    corrected_weights = shifted_weights / mean_weight

    discretization.get_input_sample_set().set_weights(corrected_weights)
    predict_set.set_weights(corrected_weights)
    return corrected_weights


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
    use_default_qoi_spaces = QoI_spaces is None or len(QoI_spaces) == 0

    if predict_set.get_region() is None or obs_set.get_region() is None:
        if predict_set.get_region() is None:
            predict_set.set_region(np.array([0] * predict_set.check_num()))
        if obs_set.get_region() is None:
            obs_set.set_region(np.array([0] * obs_set.check_num()))

    if predict_set.get_cluster_maps() is None:
        num_clusters = int(np.max(predict_set.get_region()) + 1)
    else:
        num_clusters = len(predict_set.get_cluster_maps())

    if use_default_qoi_spaces:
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
    cached_observed_marginals = None
    if use_default_qoi_spaces and bw_method is None:
        if obs_set.get_prob_type() == "kde":
            prob_parameters = obs_set.get_prob_parameters()
            if (isinstance(prob_parameters, (tuple, list))
                    and len(prob_parameters) == 2):
                candidate = prob_parameters[0]
                if (isinstance(candidate, (tuple, list))
                        and len(candidate) == len(QoI_spaces)
                        and all(isinstance(marginal, (tuple, list))
                                and len(marginal) == num_clusters
                                for marginal in candidate)):
                    cached_observed_marginals = candidate

    obs_marginal_kdes = (
        [list(marginal) for marginal in cached_observed_marginals]
        if cached_observed_marginals is not None
        else [[] for _ in QoI_spaces]
    )

    for cluster in range(num_clusters):
        sample_sets = [(predict_set, predict_marginal_kdes, True)]
        if cached_observed_marginals is None:
            sample_sets.append((obs_set, obs_marginal_kdes, False))
        for sample_set, marginal_kdes, is_prediction in sample_sets:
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

    if use_default_qoi_spaces and bw_method is None and cached_observed_marginals is None:
        num_observed = obs_set.check_num()
        observed_cluster_weights = [
            np.count_nonzero(obs_set.get_region() == cluster) / num_observed
            for cluster in range(num_clusters)
        ]
        obs_set.set_prob_type("kde")
        obs_set.set_prob_parameters(
            (obs_marginal_kdes, observed_cluster_weights)
        )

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

    With ``use_idci=True``, existing sample weights are reused to initialize
    subsequent inversions. To explicitly restart iDCI from uniform ratios,
    call :func:`invert_idci` with ``r_init=1``.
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
                r_init=None,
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
    :param r_init: initial value for the sample-wise likelihood ratios. If
        omitted, existing predicted-output weights are reused, falling back to
        input weights or uniform weights when no current weights are available.
        Pass ``1`` explicitly to start from uniform ratios.
    :type r_init: float or :class:`numpy.ndarray`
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
    input_set = discretization.get_input_sample_set()

    if r_init is None:
        r_init = predict_set.get_weights()
        if r_init is None:
            r_init = input_set.get_weights()
    if r_init is not None and np.ndim(r_init) > 0:
        r_init = np.asarray(r_init, dtype=float)
        if r_init.shape != (predict_set.check_num(),):
            raise ValueError(
                "r_init must be a scalar or contain one weight per predicted sample."
            )
        if (not np.all(np.isfinite(r_init)) or np.any(r_init < 0.0)
                or not np.any(r_init > 0.0)):
            raise ValueError("r_init weights must be finite, non-negative, and nonzero.")

    lam_ptr = []
    rs = []
    r = []
    weights = np.zeros((discretization.get_output_sample_set().check_num(), ))
    weights_init = input_set.get_weights_init()
    if weights_init is None:
        weights_init = np.ones((predict_set.check_num(),))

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
            if r_init is None or np.ndim(r_init) == 0:
                cluster_r_init = 1 if r_init is None else r_init
            else:
                cluster_r_init = r_init[predict_pointer].copy()
                if not np.any(cluster_r_init > 0.0):
                    raise ValueError(
                        "r_init weights for cluster {} must have positive sum."
                        .format(i)
                    )
            ratio_history, epoch_count, qoi_count, _ = _iterative_dci(
                cluster_predict_values,
                cluster_obs_kdes,
                num_epochs=num_epochs,
                r_init=cluster_r_init,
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