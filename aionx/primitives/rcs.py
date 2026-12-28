"""AX-MATH-00.12 预算受限的主动干预选题：RCS-0.1（Risk-Coverage Selector，风险-覆盖选题器）。

问题（00.8 的 H5d 负结果）：被动 EBCE 在未观测混杂下会出两类错——
    (a) 被混杂的源节点 j（残差自相关 ac_j 高）把潜变量相关性泄漏到其他被混杂节点，伪造出边；
    (b) 被混杂的目标被「内生滞后项 + 潜变量」压住，外来真边被漏掉（被动结构里这些源列看起来"干净"甚至空白）。
预算只有 B 个干预回合（每个回合 do(x_j(t) ← ±1) 持续 200 步）时，00.8 按残差自相关选 top-B 源节点，
结果在「伪边列」和「漏边列」之间顾此失彼。RCS-0.1 给每个**源列** j 打两个分，取 max：

    风险项 risk_j = (Σ_{被接受的交叉出边 (d,i,j), i≠j} exp(−margin/10)) · (1 + ac_j / AC_TAU)
        - margin = BIC(去掉该边) − BIC(当前结构)：余量越小，这条被接受的边越可能是伪边；
        - ac_j 高（节点 j 被潜变量驱动）→ 它的滞后列与潜变量相关 → 更容易伪造出边；
        - 自环 j→j 不计入：干预 do(x_j) 会覆盖 j 自身方程，探测不到自环，没有收益。

    覆盖项 cov_j = COV_BONUS · 1[列 j 没有任何被接受的交叉出边] · 1[ac_j < AC_TAU]
        - 列 j 空白 = 「j 对系统没有影响」这一结论从未被正面确认；在混杂下真边会被压掉（漏边）；
        - 但只对「干净节点」(ac_j 低) 给覆盖分：被混杂节点自身列空，不能说明什么；
        - 典型受益者：被混杂目标的上游干净源节点——它只出现在漏边里，风险项永远看不到它。

    总分 score_j = max(risk_j, cov_j)
    贪心选 B 次：每次取 argmax（并列取节点号小者），选过的节点分数置 −inf。

只用被动模型能给出的量（结构 S、边余量、残差自相关），不接触真值图、潜变量或干预数据。
"""
from __future__ import annotations

import math

import numpy as np

AC_TAU = 0.2        # 残差自相关阈值：≥0.2 判为「被混杂」（开发集实测被混杂节点 0.34–0.39，干净节点 ≤0.03）
COV_BONUS = 2.0     # 覆盖项常数
TEMP = 10.0         # 边余量的温度（与 00.8 SUSPICION_TEMP 一致）


def column_evidence(learner, margins, temp: float = TEMP):
    """由被动结构 S 与边余量 margins 算每个源列 j 的 (sus, cov)。

    sus_j = Σ_{被接受的交叉出边 (d,i,j), i≠j} exp(−margin/10)；自环不计（探测不到）。
    cov_j = True 当且仅当列 j 没有任何被接受的交叉出边。
    """
    D = learner.D
    sus = np.zeros(D, dtype=float)
    cov = np.ones(D, dtype=bool)
    for d, i, j in zip(*np.nonzero(learner.S)):
        if i == j:
            continue                      # 自环：do(x_j) 覆盖自身方程，无法审计 → 不计风险、不算覆盖
        sus[j] += math.exp(-float(margins[d, i, j]) / float(temp))
        cov[j] = False
    return sus, cov


def risk_coverage_scores(learner, ac, margins, ac_tau: float = AC_TAU,
                         cov_bonus: float = COV_BONUS, temp: float = TEMP,
                         use_risk: bool = True, use_ac: bool = True,
                         use_cov: bool = True) -> np.ndarray:
    """RCS 总分：score_j = max(risk_j, cov_j)。use_* 开关只给消融实验用。"""
    ac = np.asarray(ac, dtype=float)
    sus, cov = column_evidence(learner, margins, temp)
    risk = sus * (1.0 + ac / float(ac_tau)) if use_ac else sus.copy()
    if not use_risk:
        risk = np.zeros_like(risk)
    if use_cov:
        clean = (ac < float(ac_tau)).astype(float)
        cov_term = float(cov_bonus) * cov.astype(float) * clean
    else:
        cov_term = np.zeros_like(risk)
    return np.maximum(risk, cov_term)


def select_probes(score, budget: int) -> list[int]:
    """贪心选 budget 个探针节点：每步 argmax，并列取节点号小者（确定性）；选过的置 −inf。"""
    s = np.array(score, dtype=float).copy()
    out: list[int] = []
    for _ in range(int(budget)):
        j = int(np.argmax(s))
        out.append(j)
        s[j] = -np.inf
    return out