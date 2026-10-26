# Copyright (C) 2014-2020 The BET Development Team
"""
Interface between BET and the newer LUQ API.

The wrapper evaluates a time-dependent model, initializes LUQ, performs
filtering/clustering/QoI learning, and converts the resulting LUQ maps into
BET discretization objects.
"""

import logging

import numpy as np

import bet.sample as sample
import bet.util as util


logger = logging.getLogger(__name__)


class missing_module(ImportError):
    """
    Exception raised when an optional dependency cannot be imported.
    """


def myModel(inputs, times):
    """
    Example interface between a time-dependent model and LUQ.

    Parameters
    ----------
    inputs : numpy.ndarray
        Parameter values with shape ``(num_inputs, num_params)``.
    times : numpy.ndarray
        Times at which the model is evaluated, with shape ``(num_times,)``.

    Returns
    -------
    numpy.ndarray
        Time-series data with shape ``(num_inputs, num_times)``.
    """
    try:
        from luq.dynamical_systems import Selkov
    except ImportError as exc:
        raise missing_module("LUQ cannot be imported.") from exc

    inputs = np.asarray(inputs)
    times = np.asarray(times)

    ics = np.ones_like(inputs, dtype=float)

    phys = Selkov()
    return phys.solve(
        ics=ics,
        params=inputs,
        t_eval=times,
    )


class useLUQ:
    """
    Wrapper for interfacing BET with the newer LUQ API.

    The class provides:

    1. Model evaluation for prediction and observation samples.
    2. Construction of a ``luq.luq.LUQ`` object.
    3. Wrappers for filtering, dynamics identification, and QoI learning.
    4. Construction of BET ``discretization`` objects from LUQ output.

    Parameters
    ----------
    predict_set : bet.sample.sample_set
        BET sample set containing input prediction samples.
    lb_model : callable
        Time-dependent model with signature

        ``lb_model(parameter_values, data_coordinates)``.

        It must return an array of shape
        ``(num_samples, num_data_coordinates)``.
    times : numpy.ndarray
        Coordinates at which predicted model data are computed. For a
        dynamical system, these are typically time coordinates.
    obs_set : bet.sample.sample_set, optional
        BET sample set containing input observation samples.
    """

    def __init__(self, predict_set, lb_model, times, obs_set=None):
        self.predict_set = predict_set
        self.obs_set = obs_set
        self.lb_model = lb_model

        self.times = self._validate_coordinates(times, "times")

        self.predicted_time_series = None
        self.obs_time_series = None

        self.learn = None

    @staticmethod
    def _validate_coordinates(coordinates, name):
        """
        Validate a one-dimensional coordinate array.
        """
        coordinates = np.asarray(coordinates)

        if coordinates.ndim != 1:
            raise ValueError(
                "{} must be a one-dimensional array; received shape {}."
                .format(name, coordinates.shape)
            )

        if coordinates.size == 0:
            raise ValueError("{} cannot be empty.".format(name))

        return coordinates

    @staticmethod
    def _validate_data(data, name, expected_num_samples=None):
        """
        Validate predicted or observed data.
        """
        if data is None:
            return None

        data = np.asarray(data)

        if data.ndim != 2:
            raise ValueError(
                "{} must be a two-dimensional array with shape "
                "(num_samples, num_dimensions); received shape {}."
                .format(name, data.shape)
            )

        if expected_num_samples is not None:
            if data.shape[0] != expected_num_samples:
                raise ValueError(
                    "{} contains {} samples, but {} were expected."
                    .format(
                        name,
                        data.shape[0],
                        expected_num_samples,
                    )
                )

        return data

    @staticmethod
    def _get_num_samples(sample_set):
        """
        Get the local number of samples from a BET sample set.

        This helper avoids relying on only one possible BET accessor.
        """
        if sample_set is None:
            return None

        values = sample_set.get_values()
        return np.asarray(values).shape[0]

    def save(self, savefile):
        """
        Save the wrapper object to a pickle file using BET utilities.

        Parameters
        ----------
        savefile : str
            Output filename.
        """
        util.save_object(
            save_set=self,
            file_name=savefile,
            globalize=True,
        )

    def get_predictions(self):
        """
        Evaluate the model at the prediction samples.

        Returns
        -------
        numpy.ndarray
            Predicted data with shape
            ``(num_prediction_samples, num_coordinates)``.
        """
        prediction_values = np.asarray(self.predict_set.get_values())

        predicted_data = self.lb_model(
            prediction_values,
            self.times,
        )

        self.predicted_time_series = self._validate_data(
            predicted_data,
            "predicted_time_series",
            expected_num_samples=prediction_values.shape[0],
        )

        if self.predicted_time_series.shape[1] != self.times.size:
            raise ValueError(
                "The model returned {} coordinates per prediction, but "
                "{} time coordinates were supplied."
                .format(
                    self.predicted_time_series.shape[1],
                    self.times.size,
                )
            )

        return self.predicted_time_series

    def get_obs(self):
        """
        Evaluate the model at the observation input samples.

        Returns
        -------
        numpy.ndarray or None
            Observed data with shape
            ``(num_observation_samples, num_coordinates)``, or ``None``
            when no observation sample set was provided.
        """
        if self.obs_set is None:
            logger.info(
                "No observation sample set was supplied. "
                "Skipping observation model evaluations."
            )
            self.obs_time_series = None
            return None

        observation_values = np.asarray(self.obs_set.get_values())

        observed_data = self.lb_model(
            observation_values,
            self.times,
        )

        self.obs_time_series = self._validate_data(
            observed_data,
            "obs_time_series",
            expected_num_samples=observation_values.shape[0],
        )

        if self.obs_time_series.shape[1] != self.times.size:
            raise ValueError(
                "The model returned {} coordinates per observation, but "
                "{} time coordinates were supplied."
                .format(
                    self.obs_time_series.shape[1],
                    self.times.size,
                )
            )

        return self.obs_time_series

    def set_observed_time_series(self, obs_time_series):
        """
        Set observed data manually.

        This is useful when observations are experimental measurements rather
        than model evaluations associated with a BET input sample set.

        Parameters
        ----------
        obs_time_series : numpy.ndarray
            Observed data with shape
            ``(num_observations, num_coordinates)``.
        """
        obs_time_series = self._validate_data(
            obs_time_series,
            "obs_time_series",
        )

        if obs_time_series.shape[1] != self.times.size:
            raise ValueError(
                "obs_time_series contains {} coordinates, but times contains "
                "{} coordinates."
                .format(
                    obs_time_series.shape[1],
                    self.times.size,
                )
            )

        self.obs_time_series = obs_time_series

        if self.learn is not None:
            self.learn.set_observations(obs_time_series)

    def initialize(
        self,
        predicted_time_series=None,
        obs_time_series=None,
        times=None,
    ):
        """
        Initialize the LUQ object.

        Unlike the older LUQ interface, the new ``LUQ`` constructor does not
        receive the coordinate array. Coordinates are supplied later to
        ``filter_data``.

        Parameters
        ----------
        predicted_time_series : numpy.ndarray, optional
            Prediction data with shape
            ``(num_prediction_samples, num_dimensions)``.
        obs_time_series : numpy.ndarray, optional
            Observation data with shape
            ``(num_observations, num_dimensions)``.
        times : numpy.ndarray, optional
            Data coordinates. This argument is retained for backward
            compatibility and updates ``self.times`` but is not passed to the
            LUQ constructor.

        Returns
        -------
        luq.luq.LUQ
            Initialized LUQ object.
        """
        try:
            from luq.luq import LUQ
        except ImportError as exc:
            raise missing_module("LUQ cannot be imported.") from exc

        if times is not None:
            self.times = self._validate_coordinates(times, "times")

        if predicted_time_series is None:
            predicted_time_series = self.predicted_time_series

        if obs_time_series is None:
            obs_time_series = self.obs_time_series

        if predicted_time_series is None:
            raise RuntimeError(
                "Prediction data are unavailable. Call get_predictions(), "
                "setup(), or provide predicted_time_series explicitly."
            )

        predicted_time_series = self._validate_data(
            predicted_time_series,
            "predicted_time_series",
        )

        obs_time_series = self._validate_data(
            obs_time_series,
            "obs_time_series",
        )

        if predicted_time_series.shape[1] != self.times.size:
            raise ValueError(
                "predicted_time_series contains {} coordinates, but times "
                "contains {} coordinates."
                .format(
                    predicted_time_series.shape[1],
                    self.times.size,
                )
            )

        if (
            obs_time_series is not None
            and obs_time_series.shape[1] != self.times.size
        ):
            raise ValueError(
                "obs_time_series contains {} coordinates, but times contains "
                "{} coordinates."
                .format(
                    obs_time_series.shape[1],
                    self.times.size,
                )
            )

        self.predicted_time_series = predicted_time_series
        self.obs_time_series = obs_time_series

        self.learn = LUQ(
            predicted_data=predicted_time_series,
            observed_data=obs_time_series,
        )

        return self.learn

    def setup(self):
        """
        Evaluate available model samples and initialize LUQ.

        Returns
        -------
        luq.luq.LUQ
            Initialized LUQ object.
        """
        self.get_predictions()

        if self.obs_set is not None:
            self.get_obs()

        return self.initialize()

    def _require_initialized(self):
        """
        Raise an informative error if LUQ has not been initialized.
        """
        if self.learn is None:
            raise RuntimeError(
                "The LUQ object has not been initialized. "
                "Call initialize() or setup() first."
            )

    def filter_data(
        self,
        filter_method,
        filtered_data_coordinates=None,
        predicted_data_coordinates=None,
        observed_data_coordinates=None,
        **kwargs
    ):
        """
        Filter prediction and observation data using the new LUQ API.

        Parameters
        ----------
        filter_method : str
            One of ``'splines'``, ``'splines_tol'``, or ``'rbfs'``.
        filtered_data_coordinates : numpy.ndarray, optional
            Coordinates at which filtered data are evaluated. Defaults to
            ``self.times``.
        predicted_data_coordinates : numpy.ndarray, optional
            Coordinates of the raw prediction data. Defaults to ``self.times``.
        observed_data_coordinates : numpy.ndarray, optional
            Coordinates of the raw observation data. Defaults to
            ``self.times``.
        **kwargs
            Additional arguments passed to ``LUQ.filter_data``.

        Returns
        -------
        tuple
            ``(filtered_predictions, filtered_observations)``.
        """
        self._require_initialized()

        if filtered_data_coordinates is None:
            filtered_data_coordinates = self.times

        if predicted_data_coordinates is None:
            predicted_data_coordinates = self.times

        if (
            observed_data_coordinates is None
            and self.learn.observed_data is not None
        ):
            observed_data_coordinates = self.times

        return self.learn.filter_data(
            filter_method=filter_method,
            filtered_data_coordinates=np.asarray(
                filtered_data_coordinates
            ),
            predicted_data_coordinates=np.asarray(
                predicted_data_coordinates
            ),
            observed_data_coordinates=(
                None
                if observed_data_coordinates is None
                else np.asarray(observed_data_coordinates)
            ),
            **kwargs
        )

    def clean_data(self, *args, **kwargs):
        """
        Backward-compatible alias for filtering data.

        The old LUQ method ``clean_data`` was replaced by ``filter_data``.

        The preferred use is now::

            wrapper.filter_data(
                filter_method="splines",
                filtered_data_coordinates=times,
                tol=1e-3,
            )

        For temporary compatibility, this method forwards its arguments to
        :meth:`filter_data`.
        """
        logger.warning(
            "clean_data() is deprecated because the new LUQ API uses "
            "filter_data()."
        )
        return self.filter_data(*args, **kwargs)

    def filter_observations(
        self,
        observed_data_coordinates=None,
        **kwargs
    ):
        """
        Filter newly supplied observations using the prediction filter setup.

        Parameters
        ----------
        observed_data_coordinates : numpy.ndarray, optional
            Coordinates of the observed data. Defaults to ``self.times``.
        **kwargs
            Filtering options used when prediction filtering parameters are
            unavailable.

        Returns
        -------
        numpy.ndarray
            Filtered observations.
        """
        self._require_initialized()

        if observed_data_coordinates is None:
            observed_data_coordinates = self.times

        return self.learn.filter_observations(
            observed_data_coordinates=np.asarray(
                observed_data_coordinates
            ),
            **kwargs
        )

    def dynamics(self, **kwargs):
        """
        Learn prediction dynamics and classify observations.

        Parameters
        ----------
        **kwargs
            Arguments passed to ``LUQ.dynamics``.

        Returns
        -------
        None
        """
        self._require_initialized()
        return self.learn.dynamics(**kwargs)

    def learn_qois(self, **kwargs):
        """
        Learn LUQ quantities of interest without transforming the data.
        """
        self._require_initialized()
        return self.learn.learn_qois(**kwargs)

    def transform_predictions(self):
        """
        Transform prediction data using the learned QoI maps.
        """
        self._require_initialized()
        return self.learn.transform_predictions()

    def classify_observations(self):
        """
        Classify observations into learned dynamics clusters.
        """
        self._require_initialized()
        return self.learn.classify_observations()

    def transform_observations(self):
        """
        Transform observations using the learned QoI maps.
        """
        self._require_initialized()
        return self.learn.transform_observations()

    def classify_and_transform_observations(self):
        """
        Classify and transform observations.
        """
        self._require_initialized()
        return self.learn.classify_and_transform_observations()

    def learn_qois_and_transform(self, **kwargs):
        """
        Learn QoIs and transform prediction and observation data.

        Parameters
        ----------
        **kwargs
            Arguments passed to ``LUQ.learn_qois_and_transform``.

        Returns
        -------
        object
            The return value from ``LUQ.learn_qois_and_transform``.
        """
        self._require_initialized()
        return self.learn.learn_qois_and_transform(**kwargs)

    def new_data_coordinates(
        self,
        data_coordinates,
        recalc_obs=True,
        recalc_pred=True,
    ):
        """
        Re-evaluate fitted filters at new coordinates.

        Parameters
        ----------
        data_coordinates : numpy.ndarray
            New coordinates.
        recalc_obs : bool, optional
            Recalculate filtered observations.
        recalc_pred : bool, optional
            Recalculate filtered predictions.

        Returns
        -------
        list
            Recalculated LUQ arrays.
        """
        self._require_initialized()

        data_coordinates = self._validate_coordinates(
            data_coordinates,
            "data_coordinates",
        )

        result = self.learn.new_data_coordinates(
            data_coordinates=data_coordinates,
            recalc_obs=recalc_obs,
            recalc_pred=recalc_pred,
        )

        self.times = data_coordinates
        return result

    def _validate_luq_maps(self):
        """
        Validate the LUQ state needed to construct BET sample sets.
        """
        self._require_initialized()

        if self.learn.predict_labels is None:
            raise RuntimeError(
                "Prediction labels are unavailable. Call dynamics() before "
                "make_disc()."
            )

        if not self.learn.predict_maps:
            raise RuntimeError(
                "Transformed prediction maps are unavailable. Call "
                "learn_qois_and_transform() before make_disc()."
            )

        if not self.learn.num_pcs:
            raise RuntimeError(
                "LUQ has not selected any QoI dimensions."
            )

        num_pcs = np.asarray(self.learn.num_pcs, dtype=int)

        if np.any(num_pcs <= 0):
            raise ValueError(
                "All entries in LUQ num_pcs must be positive."
            )

        # BET sample_set has one global output dimension. Therefore all
        # cluster-specific LUQ maps must have the same number of QoIs.
        if not np.all(num_pcs == num_pcs[0]):
            raise ValueError(
                "BET requires one fixed output dimension, but LUQ learned "
                "different numbers of QoIs for different clusters: {}. "
                "Call learn_qois_and_transform(num_qoi=k) with a fixed k."
                .format(num_pcs.tolist())
            )

        return int(num_pcs[0])

    def make_disc(self):
        """
        Construct BET discretizations from LUQ labels and transformed maps.

        LUQ stores a separate transformed array for each dynamics cluster.
        BET stores these through ``set_region_local`` and
        ``set_cluster_maps``.

        Returns
        -------
        predict_disc : bet.sample.discretization
            Prediction discretization containing the prediction input set,
            transformed prediction output, and transformed observed output
            when observations are available.
        obs_disc : bet.sample.discretization or None
            Observation discretization when ``obs_set`` was supplied.
            Otherwise ``None``.

        Notes
        -----
        BET requires a fixed output dimension. If LUQ selected different
        values of ``num_pcs`` for different clusters, call LUQ with a fixed
        ``num_qoi`` before invoking this method.
        """
        out_dim = self._validate_luq_maps()

        predict_output = sample.sample_set(out_dim)
        predict_output.set_region_local(
            np.asarray(self.learn.predict_labels)
        )
        predict_output.set_cluster_maps(self.learn.predict_maps)

        observations_transformed = (
            self.learn.observed_data is not None
            and self.learn.obs_labels is not None
            and len(self.learn.obs_maps) > 0
        )

        obs_output = None

        if observations_transformed:
            obs_output = sample.sample_set(out_dim)
            obs_output.set_region_local(
                np.asarray(self.learn.obs_labels)
            )
            obs_output.set_cluster_maps(self.learn.obs_maps)

        predict_disc = sample.discretization(
            input_sample_set=self.predict_set,
            output_sample_set=predict_output,
            output_observed_set=obs_output,
        )
        predict_disc.local_to_global()

        if self.obs_set is None:
            obs_disc = None
        else:
            if obs_output is None:
                raise RuntimeError(
                    "An observation input sample set was supplied, but LUQ "
                    "observations have not been classified and transformed. "
                    "Call dynamics() and learn_qois_and_transform() first."
                )

            expected_obs = self._get_num_samples(self.obs_set)
            actual_obs = len(self.learn.obs_labels)

            if expected_obs != actual_obs:
                raise ValueError(
                    "The observation BET sample set contains {} samples, "
                    "but LUQ contains {} transformed observations."
                    .format(expected_obs, actual_obs)
                )

            obs_disc = sample.discretization(
                input_sample_set=self.obs_set,
                output_sample_set=obs_output,
            )
            obs_disc.local_to_global()

        return predict_disc, obs_disc

    def local_to_global(self):
        """
        Dummy method retained for compatibility with BET serialization.
        """
        pass