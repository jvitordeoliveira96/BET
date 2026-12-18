# Copyright (C) 2014-2020 The BET Development Team

import math as m

import numpy as np


QoI_num = 2

if QoI_num == 1:
    x = np.array([0.5])
    y = np.array([0.5])
else:
    x = np.array([0.1, 0.05])
    y = np.array([0.05, 0.1])


class QoI_component:
    def __init__(self, x_value, y_value):
        self.x = x_value
        self.y = y_value

    def eval(self, parameter_samples):
        if parameter_samples.shape == (2,):
            lam1 = parameter_samples[0]
            lam2 = parameter_samples[1]
        else:
            lam1 = parameter_samples[:, 0]
            lam2 = parameter_samples[:, 1]
        return np.sin(m.pi * self.x * lam1) * np.sin(m.pi * self.y * lam2)


if QoI_num == 1:
    def QoI_map(parameter_samples):
        qoi = QoI_component(x[0], y[0])
        return np.array([qoi.eval(parameter_samples)]).transpose()
else:
    def QoI_map(parameter_samples):
        qoi_1 = QoI_component(x[0], y[0])
        qoi_2 = QoI_component(x[1], y[1])
        return np.array([
            qoi_1.eval(parameter_samples),
            qoi_2.eval(parameter_samples),
        ]).transpose()


def my_model(parameter_samples):
    return QoI_map(parameter_samples)
