"""AX-MATH-00.10 新原语：CTAA-0.1（Change-Triggered Active Audit，变化触发的主动审计）。

问题：环境切换（结构改变、混杂可能开或关）之后，「继续被动观察」还是「花预算做主动干预审计」？
做法（只看可观测数据的触发规则）：
    1. 切换后用一小段被动窗口（16 回合）暖启动 EBCE，得到当前结构的临时拟合；
    2. 在这段被动窗口上算每个节点残差的一阶自相关绝对值 ac_i；
       若 max_i ac_i ≥ ac_threshold → 认为「还有没被结构解释掉的持续成分（疑似被隐藏混杂驱动）」
       → 花 8 条干预回合同等预算做全节点审计（EBCEA-0.1 的 audit_edges，阈值 10.0）；
       否则 → 不花干预预算，把同样的 8 条回合当被动数据继续拟合 EBCE；
    3. 两条分支花的总回合数相同（16 + 8 = 24 回合 = 4800 步），差别只在「第 17–24 条回合怎么用」：
       干预 + 审计，还是继续被动。

与 00.8/00.9 的衔接：
- 00.8/00.9 已证明：存在混杂时，被动 EBCE 会系统性偏置；全节点干预审计（8 条回合）能精确恢复。
- CTAA-0.1 不改变审计机制本身，只增加一个**基于可观测残差的决策门**：什么时候值得花这笔干预预算。
"""
from __future__ import annotations

import numpy as np

from aionx.primitives.ebce import EBCELearner
from aionx.primitives.ebce_active import audit_edges, refit_with_structure, residual_autocorr

AC_THRESHOLD = 0.15
AUDIT_THRESHOLD = 10.0


def confound_trigger(learner: EBCELearner, episodes, ac_threshold: float = AC_THRESHOLD):
    """残差自相关触发门：返回 (audit: bool, ac: np.ndarray)。只看回合与学习器，不看真值。"""
    ac = residual_autocorr(learner, episodes)
    max_ac = float(np.max(ac)) if ac.size else 0.0
    audit = bool(max_ac >= float(ac_threshold))
    return audit, ac


def adapt_triggered(prev_S, passive_window, extra_passive, inter_by_node, obs_dim: int,
                    lags=(1,), ridge: float = 1e-6,
                    ac_threshold: float = AC_THRESHOLD,
                    audit_threshold: float = AUDIT_THRESHOLD) -> dict:
    """切换后的触发式自适应：先被动窗口拟合 → 自相关门 → 干预审计 或 追加被动。

    参数：
        prev_S: 上一阶段结构 (L,D,D) bool 或 None（冷启动）
        passive_window: 切换后的前 16 条被动回合（所有策略共用同一批）
        extra_passive: 后 8 条被动回合（只在门不开时使用）
        inter_by_node: {node: [干预回合, ...]}（只在门开时使用；不使用时完全不看内容）
    返回 dict：S / audit / max_ac / ac / used / n_intervention / audit_log / learner
    """
    plist = list(passive_window)
    learner = EBCELearner(int(obs_dim), lags=tuple(lags), ridge=float(ridge))
    if prev_S is not None:
        learner.S = np.array(prev_S, dtype=bool)
    learner.fit(plist)
    audit, ac = confound_trigger(learner, plist, ac_threshold=ac_threshold)
    max_ac = float(np.max(ac)) if ac.size else 0.0
    if audit:
        S_new, log = audit_edges(learner, inter_by_node, threshold=audit_threshold)
        used = "intervention"
        n_inter = int(len(inter_by_node))
        final_learner = refit_with_structure(learner, S_new, plist)
        audit_log = {f"{int(k[0])},{int(k[1])},{int(k[2])}": float(v) for k, v in log.items()}
    else:
        extended = plist + list(extra_passive)
        learner.fit(extended)
        S_new = np.array(learner.S, dtype=bool)
        used = "passive"
        n_inter = 0
        final_learner = learner
        audit_log = None
    return {"S": S_new, "audit": audit, "max_ac": max_ac, "ac": [float(x) for x in ac],
            "used": used, "n_intervention": n_inter, "audit_log": audit_log,
            "learner": final_learner}