"""AX-MATH-00.8 主动证据获取：EBCEA-0.1（EBCE + 主动干预消歧）。

问题：存在未观测混杂（潜变量 u）时，被动数据上的 EBCE 会把「相关噪声」当成边（伪边）。
做法（三步闭环）：
    1. 被动阶段：EBCE 从空图拟合被动回合 → 结构 S_pass；
    2. 可疑度与主动选题：对 S_pass 的每条边算 BIC 余量 margin（去掉它 BIC 变差多少），
       score_j = Σ_{(d,i): S[d,i,j]=1} exp(−margin/10)（按「源节点」汇总）；
       预算 B 个干预回合 → 选 score 最高的 B 个节点（并列时按节点编号升序）；
    3. 干预审计：对每个被选节点 j 收集「持续随机化 do(x_j(t) ← ±1)」的回合（节点 j 变成外生源），
       在干预回合上对每个目标 i≠j 做**全回归**（全部 2D 个滞后列 + 截距），
       逐列算 ΔBIC_drop = BIC(去掉该列) − BIC(全模型)：
         Δ ≥ threshold(10)  → 干预证据支持该边（保留/加入）；
         Δ <  threshold     → 干预证据否定该边（删除）——被动伪边的反例。
       注意：对 j 自身的方程（i=j）被 do 覆盖破坏，自环保持被动阶段的判定，不由本次审计改动。

时间滞后上：d=1 的系数在持续随机化干预下就是直接因果边；d=2 的系数需要控制同回合其它滞后项
（全回归已经包含），其无偏性来自 do 把 x_j 的滞后列变成与潜变量无关的外生随机序列。
"""
from __future__ import annotations

import math

import numpy as np

from aionx.primitives.ebce import EBCELearner, _design

AUDIT_THRESHOLD = 10.0
SUSPICION_TEMP = 10.0


def edge_margins(learner: EBCELearner, episodes) -> np.ndarray:
    """对 learner.S 中每条激活边 (d,i,j)：margin = BIC(节点 i 去掉这条边) − BIC(节点 i 当前结构)。"""
    X, Y = _design(episodes, learner.lags)
    margins = np.zeros(learner.S.shape, dtype=float)
    for i in range(learner.D):
        cols = np.flatnonzero(learner._act_of(i)).tolist()
        if not cols:
            continue
        cur = learner._bic(X, Y[:, i], cols, learner.ridge)
        for c in cols:
            wo = [c2 for c2 in cols if c2 != c]
            margins[c // learner.D, i, c % learner.D] = learner._bic(X, Y[:, i], wo, learner.ridge) - cur
    return margins


def residual_autocorr(learner: EBCELearner, episodes) -> np.ndarray:
    """每个节点的残差一阶自相关绝对值（模型没解释掉的持续成分 → 该节点可能被隐藏混杂驱动）。"""
    X, Y = _design(episodes, learner.lags)
    pred = np.zeros_like(Y)
    for d_idx in range(learner.L):
        pred += X[:, d_idx * learner.D:(d_idx + 1) * learner.D] @ learner.W[d_idx].T
    pred += learner.b
    R = Y - pred
    ac = np.zeros(learner.D, dtype=float)
    for i in range(learner.D):
        r = R[:, i]
        ac[i] = abs(float(np.corrcoef(r[1:], r[:-1])[0, 1]))
    return ac


def suspicion_scores(learner: EBCELearner, margins: np.ndarray, temp: float = SUSPICION_TEMP) -> np.ndarray:
    """按源节点汇总可疑度：score_j = Σ_{(d,i): S[d,i,j]} exp(−margin / temp)。"""
    scores = np.zeros(learner.D, dtype=float)
    for d, i, j in zip(*np.nonzero(learner.S)):
        scores[j] += math.exp(-float(margins[d, i, j]) / float(temp))
    return scores


def select_nodes_to_probe(scores: np.ndarray, budget: int) -> list[int]:
    """按可疑度降序选 budget 个节点；并列按节点编号升序（确定性）。"""
    order = sorted(range(len(scores)), key=lambda j: (-float(scores[j]), j))
    return order[:int(budget)]


def audit_edges(learner: EBCELearner, inter_by_node: dict, threshold: float = AUDIT_THRESHOLD):
    """用持续随机化干预回合审计「源自节点 j」的全部候选边。

    inter_by_node: {node: episodes(list)}，每个回合内 do(x_node(t) ← ±1) 持续到整段。
    返回 (S_new, log)：S_new 为拷贝后的结构（仅改动被审计源节点 j、目标 i≠j 的列）；
    log[(d, i, j)] = ΔBIC_drop。
    """
    S_new = np.array(learner.S, dtype=bool)
    log = {}
    for j, eps in inter_by_node.items():
        j = int(j)
        X, Y = _design(eps, learner.lags)
        cols_all = list(range(learner.n_cand))
        for i in range(learner.D):
            if i == j:
                continue            # 节点 j 自身的方程被 do 覆盖破坏 → 自环不由本次审计判定
            full = learner._bic(X, Y[:, i], cols_all, learner.ridge)
            for d_idx in range(learner.L):
                c = d_idx * learner.D + j
                wo = [c2 for c2 in cols_all if c2 != c]
                delta = learner._bic(X, Y[:, i], wo, learner.ridge) - full
                S_new[d_idx, i, j] = bool(delta >= threshold)
                log[(d_idx, i, j)] = float(delta)
    return S_new, log


def refit_with_structure(template: EBCELearner, S_new: np.ndarray, episodes) -> EBCELearner:
    """给定新结构，在被动回合上闭式重估权重。"""
    out = EBCELearner(template.D, lags=template.lags, ridge=template.ridge)
    out.S = np.array(S_new, dtype=bool)
    X, Y = _design(episodes, template.lags)
    out._refit_weights(X, Y)
    return out