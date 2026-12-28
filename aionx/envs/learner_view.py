"""学习器可见视图：只暴露 reset / step / public_spec 三个入口。

用 __slots__ + 闭包绑定，学习器拿不到环境对象本身，
因此读不到隐藏参数、真实状态、事件日志与审计轨迹。
"""
from __future__ import annotations


class LearnerView:
    __slots__ = ("_reset", "_step", "_spec")

    def __init__(self, env):
        self._reset = env.reset
        self._step = env.step
        self._spec = env.public_spec

    def reset(self):
        return self._reset()

    def step(self, action=None):
        return self._step(action)

    def public_spec(self):
        return dict(self._spec())