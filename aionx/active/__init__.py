"""AX-MATH-00.4 主动实验机制。

- HypothesisGrid : 候选规律集合（离散参数网格）+ 一步预测 + 似然更新
- ActiveExperimenter : 后验维护 + 期望信息增益驱动的干预选择
- run_session : 通过 LearnerView 与未知环境交互一个会话
"""
from .hypothesis import DEFAULT_GAMMAS, DEFAULT_OMEGAS, HypothesisGrid
from .probing import ActiveExperimenter, action_space, run_session

__all__ = ["HypothesisGrid", "DEFAULT_OMEGAS", "DEFAULT_GAMMAS",
           "ActiveExperimenter", "action_space", "run_session"]