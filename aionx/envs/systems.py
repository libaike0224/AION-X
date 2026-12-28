"""环境内部的动力系统定义。

约定：dx/dt = drift(x, params) + control_matrix * u
- 隐藏参数 params 由环境生成器采样，不进入观测通道；
- 每个系统声明默认的"部分可观测"维度（学习器只能看到其中一部分）。
"""
from __future__ import annotations

import numpy as np


class LinearOscillator:
    """阻尼谐振子。state = (x, v)。"""
    name = "oscillator"
    state_dim = 2
    param_names = ("omega", "gamma")
    param_bounds = ((0.8, 2.0), (0.05, 0.3))
    x0_bounds = ((-1.0, 1.0), (-1.0, 1.0))
    control_matrix = np.array([0.0, 1.0])
    default_observed_dims = (0,)      # 只观测位置，不观测速度
    default_dt = 0.01

    @staticmethod
    def drift(x, params):
        omega, gamma = float(params[0]), float(params[1])
        return np.array([x[1], -omega * omega * x[0] - 2.0 * gamma * x[1]])

    @staticmethod
    def energy(x, params):
        omega = float(params[0])
        return 0.5 * x[1] ** 2 + 0.5 * omega * omega * x[0] ** 2

    @staticmethod
    def analytic(x0, t, params):
        """u=0 时的解析解，用于校验积分器精度。"""
        omega, gamma = float(params[0]), float(params[1])
        wd = float(np.sqrt(omega * omega - gamma * gamma))
        A = float(x0[0])
        B = float((x0[1] + gamma * A) / wd)
        e = float(np.exp(-gamma * t))
        c, s = float(np.cos(wd * t)), float(np.sin(wd * t))
        x = e * (A * c + B * s)
        v = e * (-gamma * (A * c + B * s) + wd * (-A * s + B * c))
        return np.array([x, v])


class LorenzSystem:
    """洛伦兹系统（混沌）。state = (x, y, z)，只观测 x、y。"""
    name = "lorenz"
    state_dim = 3
    param_names = ("sigma", "rho", "beta")
    param_bounds = ((8.0, 12.0), (24.0, 32.0), (2.0, 3.0))
    x0_bounds = ((-8.0, 8.0), (-8.0, 8.0), (15.0, 30.0))
    control_matrix = np.array([0.0, 0.0, 1.0])
    default_observed_dims = (0, 1)
    default_dt = 0.005

    @staticmethod
    def drift(x, params):
        s, r, b = float(params[0]), float(params[1]), float(params[2])
        return np.array([
            s * (x[1] - x[0]),
            x[0] * (r - x[2]) - x[1],
            x[0] * x[1] - b * x[2],
        ])


class Pendulum:
    """带阻尼单摆（非多项式：sin）。state = (theta, omega)，只观测 theta。"""
    name = "pendulum"
    state_dim = 2
    param_names = ("g_over_l", "damping")
    param_bounds = ((1.5, 4.0), (0.0, 0.3))
    x0_bounds = ((-1.0, 1.0), (-1.0, 1.0))
    control_matrix = np.array([0.0, 1.0])
    default_observed_dims = (0,)
    default_dt = 0.01

    @staticmethod
    def drift(x, params):
        gl, d = float(params[0]), float(params[1])
        return np.array([x[1], -gl * np.sin(x[0]) - d * x[1]])

    @staticmethod
    def energy(x, params):
        gl = float(params[0])
        return 0.5 * x[1] ** 2 - gl * float(np.cos(x[0]))


SYSTEMS = {cls.name: cls for cls in (LinearOscillator, LorenzSystem, Pendulum)}