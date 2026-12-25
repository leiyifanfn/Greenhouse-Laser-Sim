"""Scalar constant-velocity Kalman model shared by the two observation paths."""
import numpy as np

class CVKalmanAxis:
    '单轴常量速度 Kalman（状态 [pos, vel]），世界系三轴各一个。'

    def __init__(self, r=0.035 ** 2, q_accel=0.005):
        self.r = float(r)
        self.q_accel = float(q_accel)
        self.x = np.zeros(2)
        self.P = np.eye(2) * 1e-4
        self.inited = False

    def init(self, z):
        self.x[:] = [z, 0.0]
        self.P = np.diag([0.02 ** 2, 0.01 ** 2])
        self.inited = True

    def step(self, z, dt):
        """predict(dt)+update(z) 一步，返回 innovation；z=None 只预测。"""
        if not self.inited:
            self.init(z)
            return 0.0
        dt = max(dt, 1e-4)
        self.x, self.P = self.project(dt)
        if z is None:
            return 0.0
        S = self.P[0, 0] + self.r
        K = self.P[:, 0] / S
        innov = float(z - self.x[0])
        self.x += K * innov
        self.P -= np.outer(K, K) * S
        return innov

    def project(self, dt):
        """Return the state and covariance at a nonnegative interval."""
        F = np.array([[1.0, dt], [0.0, 1.0]])

        Q = np.array([[dt ** 3 / 3.0, dt ** 2 / 2.0],
                      [dt ** 2 / 2.0, dt]]) * self.q_accel
        return F @ self.x, F @ self.P @ F.T + Q
