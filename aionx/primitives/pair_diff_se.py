"""AX-MATH-00.24-STATCAL：共因子对差分回归（pair-difference）的误差估计量 + max-T sign-flip 置换工具。

与 adaptive_budget_v9.pair_diff_lag_t 同一回归设计：
    y(t) = x_a(t) − x_b(t);  X = [d(t−1), x_j(t−1), x_j(t−2), 其他干净节点各滞后, 1]
同一行抽取/目标列（lag2 的 x_j(t−2)）与 v9 逐位一致（method="A" 与 pair_diff_lag_t 完全相同）。

四种方差（协议 v1.0 §4）：
    A: IID-OLS  V = sig2 * inv(X'X)
    B: Newey-West HAC，band=2*L=4，Bartlett 权重，协方差只在 **同一 episode 内** 跨时刻累加
    C: episode-cluster sandwich（CR0，cluster=episode，无小样本修正）
    D: episode block bootstrap（见 pair_diff_boot_t；B=2000）

置换工具（协议 v1.0 §5）：按 episode 块对残差做 sign-flip 置换（同一全局 episode 的符号在所有
检验间共享），用每 episode 充分统计量批量算 t*，取 |t*| 的 family 最大值分布。
"""
from __future__ import annotations

import numpy as np


def _design(episodes, gids, a, b, j, ctrl_nodes, lags=(1, 2)):
    """返回 (X, y, eid)。X 列顺序: [d(t-1), x_j(t-d1..), ctrl nodes 各 lag..., 1]。"""
    a, b, j = int(a), int(b), int(j)
    lags = tuple(int(d) for d in lags)
    ctrl_nodes = [int(k) for k in ctrl_nodes]
    mx = max(max(lags), 2)
    Xs, ys, es = [], [], []
    for e, gid in zip(episodes, gids):
        e = np.asarray(e, dtype=float)
        Tm = len(e)
        if Tm <= mx:
            continue
        n = Tm - mx
        cols = [e[mx - 1:Tm - 1, a] - e[mx - 1:Tm - 1, b]]
        for d in lags:
            cols.append(e[mx - d:Tm - d, j])
        for k in ctrl_nodes:
            for d in lags:
                cols.append(e[mx - d:Tm - d, k])
        cols.append(np.ones(n))
        Xs.append(np.column_stack(cols))
        ys.append(e[mx:Tm, a] - e[mx:Tm, b])
        es.append(np.full(n, int(gid), dtype=int))
    if not Xs:
        return np.zeros((0, 0)), np.zeros(0), np.zeros(0, dtype=int)
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(es)


def _ols_beta(X, y):
    XtX = X.T @ X
    B = np.linalg.pinv(XtX)
    beta = B @ (X.T @ y)
    return beta, B


def t_iid(X, y, k):
    n, p = X.shape
    beta, B = _ols_beta(X, y)
    r = y - X @ beta
    sig2 = float(r @ r) / max(n - p, 1)
    se = float(np.sqrt(max(sig2 * float(B[k, k]), 1e-24)))
    return float(beta[k]), float(beta[k] / se)


def t_hac(X, y, eid, k, band=4):
    n, p = X.shape
    beta, B = _ols_beta(X, y)
    r = y - X @ beta
    U = X * r[:, None]
    S = U.T @ U
    for h in range(1, int(band) + 1):
        w = 1.0 - h / (band + 1.0)
        if h >= n:
            break
        same = eid[h:] == eid[:-h]
        if np.any(same):
            G = U[h:][same].T @ U[:-h][same]
            S = S + w * (G + G.T)
    V = B @ S @ B
    se = float(np.sqrt(max(float(V[k, k]), 1e-24)))
    return float(beta[k]), float(beta[k] / se)


def t_cluster(X, y, eid, k):
    n, p = X.shape
    beta, B = _ols_beta(X, y)
    r = y - X @ beta
    U = X * r[:, None]
    S = np.zeros((p, p))
    for g in np.unique(eid):
        ug = U[eid == g].sum(axis=0)
        S += np.outer(ug, ug)
    V = B @ S @ B
    se = float(np.sqrt(max(float(V[k, k]), 1e-24)))
    return float(beta[k]), float(beta[k] / se)


def pair_diff_t(episodes, gids, a, b, j, ctrl_nodes, lags=(1, 2), method="A", boot=2000, seed=0):
    """返回 (beta, t)。method ∈ {"A","B","C","D"}。行数不足/奇异 → None。"""
    a, b, j = int(a), int(b), int(j)
    lags = tuple(int(d) for d in lags)
    kmax = max(max(lags), 2)
    X, y, eid = _design(episodes, gids, a, b, j, ctrl_nodes, lags)
    p_extra = 2 + len(lags) + len(ctrl_nodes) * len(lags)
    if X.shape[0] < p_extra + 8:
        return None
    k = 1 + lags.index(lags[-1])
    if method == "A":
        return t_iid(X, y, k)
    if method == "B":
        return t_hac(X, y, eid, k, band=2 * len(lags))
    if method == "C":
        return t_cluster(X, y, eid, k)
    if method == "D":
        return pair_diff_boot_t(episodes, gids, a, b, j, ctrl_nodes, lags, boot=boot, seed=seed)
    raise ValueError(method)


def pair_diff_boot_t(episodes, gids, a, b, j, ctrl_nodes, lags=(1, 2), boot=2000, seed=0):
    """episode 块 bootstrap：按 episode 重采样 B 次，IID-OLS 重算 t；返回 (beta, t_orig 的 percentile 阈值)？
    协议规定 D 的阈值取 bootstrap 分布 95% 分位（单侧）；这里返回 (beta_orig, t_gen_z)，
    其中 t_gen_z = (t_orig − mean_boot)/std_boot 不便于解释；按协议直接返回 (beta, q95)：
    q95 = 95th percentile of |t_boot|；判决规则 t_event >= q95 由调用方做。"""
    # 这里直接返回一次完整 bootstrap 样本的 |t_boot| 数组由调用方聚合（避免重复计算）
    raise NotImplementedError("use pair_diff_boot_samples")


def pair_diff_boot_samples(episodes, gids, a, b, j, ctrl_nodes, lags=(1, 2), boot=2000, seed=0):
    """返回 |t_boot| 数组（长度 boot）——按 episode 重采样后用 IID-OLS 计算。"""
    a, b, j = int(a), int(b), int(j)
    lags = tuple(int(d) for d in lags)
    k = 1 + lags.index(lags[-1])
    gids_u = sorted(set(int(g) for g in gids))
    stats = {}
    for g in gids_u:
        eps_g = [ep for ep, gg in zip(episodes, gids) if int(gg) == g]
        X, y, _ = _design(eps_g, [g], a, b, j, ctrl_nodes, lags)
        if X.shape[0] == 0:
            continue
        stats[g] = (X.T @ X, X.T @ y, float(y @ y), X.shape[0], X.shape[1])
    if not stats:
        return None
    keys = list(stats.keys())
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(keys), size=(int(boot), len(keys)))
    ts = np.zeros(int(boot))
    for bi in range(int(boot)):
        A = np.zeros((stats[keys[0]][4], stats[keys[0]][4]))
        bvec = np.zeros(stats[keys[0]][4])
        yy = 0.0
        n = 0
        for chosen in idx[bi]:
            Ag, bvg, yyg, ng, pg = stats[keys[int(chosen)]]
            A = A + Ag
            bvec = bvec + bvg
            yy += yyg
            n += ng
        Bm = np.linalg.pinv(A)
        beta = Bm @ bvec
        p = A.shape[0]
        rss = max(yy - float(beta @ bvec), 1e-12)
        sig2 = rss / max(n - p, 1)
        se = float(np.sqrt(max(sig2 * float(Bm[k, k]), 1e-24)))
        ts[bi] = beta[k] / se
    return np.abs(ts)


def _sufficient_stats(episodes, gids, a, b, j, ctrl_nodes, lags):
    a, b, j = int(a), int(b), int(j)
    lags = tuple(int(d) for d in lags)
    gids_u = sorted(set(int(g) for g in gids))
    A_list, xy_list, yy_list, ng_list, Xs, ys = [], [], [], [], [], []
    for g in gids_u:
        eg = [ep for ep, gg in zip(episodes, gids) if int(gg) == g]
        Xg, yg, _ = _design(eg, [g] * len(eg), a, b, j, ctrl_nodes, lags)
        if Xg.shape[0] == 0:
            continue
        A_list.append(Xg.T @ Xg); xy_list.append(Xg.T @ yg); yy_list.append(float(yg @ yg))
        ng_list.append(Xg.shape[0]); Xs.append(Xg); ys.append(yg)
    if not A_list:
        return None
    p = A_list[0].shape[0]
    A = np.sum(A_list, axis=0); xty = np.sum(xy_list, axis=0); yy = float(np.sum(yy_list))
    n = int(np.sum(ng_list))
    Bm = np.linalg.pinv(A)
    beta = Bm @ xty
    p_extra = 2 + len(lags) + len(ctrl_nodes) * len(lags)
    if n < p_extra + 8:
        return None
    Cs, Ds, F2, R2 = [], [], 0.0, 0.0
    for Xg, yg in zip(Xs, ys):
        fg = Xg @ beta
        rg = yg - fg
        Cs.append(Xg.T @ rg)
        Ds.append(float(fg @ rg))
        F2 += float(fg @ fg); R2 += float(rg @ rg)
    return {"A": A, "Ainv": Bm, "beta": beta, "n": n, "p": p,
            "C": np.stack(Cs, axis=0), "d": np.array(Ds), "F2": F2, "R2": R2,
            "k": 1 + lags.index(lags[-1])}


def perm_max_abs_t(passive_eps, do_eps, susp, clean_nodes, lags=(1, 2), n_perm=2000, seed=0):
    """按 episode 块 sign-flip 置换，返回每次置换的 family max |t*|（长度 n_perm）。

    passive_eps: list（全局 episode id 0..P-1）；do_eps: dict j→list（全局 episode id P+j）。
    检验家族：j ∈ clean_nodes，每源每个无序对 (a<b) ∈ susp。
    """
    susp = sorted(int(x) for x in susp)
    clean_nodes = sorted(int(x) for x in clean_nodes)
    P = len(passive_eps)
    G = P + max(clean_nodes) + 1 if clean_nodes else P
    regs = []
    for j in clean_nodes:
        ctrl = [k for k in clean_nodes if k != j]
        eps = list(passive_eps) + list(do_eps[j])
        gids = list(range(P)) + [P + j] * len(do_eps[j])
        for x in range(len(susp)):
            for y in range(x + 1, len(susp)):
                st = _sufficient_stats(eps, gids, susp[x], susp[y], j, ctrl, lags)
                if st is None:
                    continue
                # 记录该回归用到的全局 gids（与 Cs 行对齐）
                used = sorted(set(int(g) for g in gids))
                # 过滤掉无行 episode 后实际顺序：_sufficient_stats 按 used 顺序；若某 g 无行会被跳过
                st["gids"] = used
                regs.append(st)
    if not regs:
        return np.zeros(0)
    rng = np.random.default_rng(int(seed))
    S = rng.integers(0, 2, size=(G, int(n_perm))) * 2 - 1   # G × B, ±1
    S = S.astype(float)
    Tmax = np.zeros(int(n_perm))
    for st in regs:
        s = S[st["gids"], :]                   # g_used × B
        A, Bm, beta, k = st["A"], st["Ainv"], st["beta"], st["k"]
        Pterm = st["C"].T @ s                  # p × B
        Ab = A @ beta
        beta_b = beta[:, None] + Bm @ Pterm
        n, p = st["n"], st["p"]
        Pstar = Ab[:, None] + Pterm
        rss = st["F2"] + st["R2"] + 2.0 * (st["d"] @ s) - 2.0 * np.sum(beta_b * Pstar, axis=0) \
            + np.sum(beta_b * (A @ beta_b), axis=0)
        rss = np.maximum(rss, 1e-12)
        sig2 = rss / max(n - p, 1)
        se = np.sqrt(np.maximum(sig2 * float(Bm[k, k]), 1e-24))
        t_b = beta_b[k] / se
        Tmax = np.maximum(Tmax, np.abs(t_b))
    return Tmax
