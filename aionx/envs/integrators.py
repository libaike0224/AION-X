"""固定步长 RK4 积分器。"""
from __future__ import annotations

import numpy as np


def rk4_step(drift, x, params, u, B, dt):
    """单步经典四阶 Runge-Kutta。"""
    x = np.asarray(x, dtype=float)
    uvec = np.asarray(B, dtype=float) * float(u)
    k1 = drift(x, params) + uvec
    k2 = drift(x + 0.5 * dt * k1, params) + uvec
    k3 = drift(x + 0.5 * dt * k2, params) + uvec
    k4 = drift(x + dt * k3, params) + uvec
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)