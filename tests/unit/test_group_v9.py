"""AX-MATH-00.23 单元测试：压力族 C4（m=4 共因子组）与审计器 v6（`adaptive_budget_v9`，对差分泛化到 m≥2）。

覆盖：
    - C4 环境：D=8、lags=(1,2)、pairs=((4,5,6,7),)、rho=[0.7,0,0.7]、三阶段 lag2 边、谱半径 <1、
      `_loadings` 组加载（4 个节点都加载 0.7，其他节点 0）；`SPEC_NAMES` 不变（C1,C2,C3）；
    - v9 L=1（C2、C1 canon 101 P1）：与 v8 逐字段一致、pair 通道不启用；
    - v9 C3 canon 101/201/301 × P1/P3：与 v8 的 S 判决/关键字段逐位一致（m=2 与 v5 等价）；
    - v9 C4 canon 9/9 全完美；P1/P3 启用组对差分通道（pair_nodes=[4,5,6,7]、n_pair_tests=24、max_abs_pair_t ≥ 3.9）；P2 被动相位不启用；
    - 自环通道保留（C4 canon lag2 对角全 False、n_self_added=0）；
    - `audit_edges_v6` 合成 probe：
        * m=3、(0.25, 0.25, 0) → 只接受有边的两个成员，证据符号正确（带方向 signed t）；
        * m=3、全等系数 (0.25,0.25,0.25) → 识别极限：全不报边（H23d 负结果 probe）；
        * m=1（单节点高可疑）→ 通道不启用（pair_nodes=[]、n_pair_tests=0）；
        * 签名是纯观测量。
"""
import inspect
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from aionx.envs import stress_confounded as sc  # noqa: E402
from aionx.primitives import adaptive_budget_v4 as v4  # noqa: E402
from aionx.primitives import adaptive_budget_v6 as v6  # noqa: E402
from aionx.primitives import adaptive_budget_v8 as v8  # noqa: E402
from aionx.primitives import adaptive_budget_v9 as v9  # noqa: E402
from aionx.primitives.ebce import EBCELearner  # noqa: E402

NOISE, T_EP = 0.1, 200
KW = dict(audit_threshold=v6.AUDIT_THRESHOLD, audit_t=v6.AUDIT_T, budget=2,
          ac_tau=0.2, cov_bonus=2.0, temp=10.0, prune_delta=10.0, cc_threshold=v4.CC_THRESHOLD)


def _inter(nm, pi, base=1500):
    D = sc.obs_dim(nm)
    return {j: [sc.sample_interventional(nm, pi, j, T_EP, NOISE, seed=base + 100 * pi + j)[0]]
            for j in range(D)}


def _adapt(fn, nm, pi, seed):
    eps = sc.sample_passive(nm, pi, 24, T_EP, NOISE, seed=seed)
    return fn(None, eps[:16], eps[16:], _inter(nm, pi), sc.obs_dim(nm),
              lags=sc.lags_of(nm), **KW)


def _f1_stats(S, T):
    S = np.asarray(S, bool); T = np.asarray(T, bool)
    tp = int((S & T).sum()); fp = int((S & ~T).sum()); fn = int((~S & T).sum())
    return tp, fp, fn


# ---------------- C4 环境 ----------------

def test_c4_env_spec():
    sp = sc.spec("C4")
    assert sc.obs_dim("C4") == 8
    assert sc.lags_of("C4") == (1, 2)
    assert tuple(sp["pairs"]) == ((4, 5, 6, 7),)
    assert [sc.phase_rho("C4", p) for p in sc.phase_names("C4")] == [0.7, 0.0, 0.7]
    assert sc.phase_names("C4") == ("P1", "P2", "P3")
    # SPEC_NAMES 不变（00.20–00.22 口径）
    assert sc.SPEC_NAMES == ("C1", "C2", "C3")
    assert sc.SPEC_NAMES_23 == ("C1", "C2", "C3", "C4")
    # 三阶段 lag2 边与谱半径
    exp_l2 = {0: [(4, 1), (6, 0), (7, 2)],
              1: [(4, 1), (5, 2), (6, 0), (7, 2)],
              2: [(4, 1), (5, 2), (6, 1), (7, 2)]}
    for pi in range(3):
        mats = sc.phase_matrices("C4", pi)
        l2 = sorted((int(i), int(j)) for i, j in zip(*np.nonzero(mats[1])))
        assert l2 == sorted(exp_l2[pi]), (pi, l2)
        assert sc.spectral_radius("C4", pi) < 1.0
    # 组加载：4 个节点都加载 0.7，其他节点 0
    Lm = sc._loadings(8, sp["pairs"], 0.7)
    assert Lm.shape == (8, 1)
    for k in range(8):
        assert (Lm[k, 0] == 0.7) if k in (4, 5, 6, 7) else (Lm[k, 0] == 0.0)
    # 2-tuple 组加载与旧版语义一致（C3 的 (6,7)）
    L2 = sc._loadings(8, sc.spec("C3")["pairs"], 0.7)
    assert [float(L2[k, 0]) for k in range(8)] == [0.0] * 6 + [0.7, 0.7]
    # truth_mask 形状 (L, D, D)，lag2 真值计数
    assert sc.truth_mask("C4", 0).shape == (2, 8, 8)
    assert int(sc.truth_mask("C4", 0)[1].sum()) == 3
    assert int(sc.truth_mask("C4", 1)[1].sum()) == 4
    assert int(sc.truth_mask("C4", 2)[1].sum()) == 4


# ---------------- v9 回归等价 ----------------

def test_v9_l1_matches_v8():
    for nm in ("C2", "C1"):
        r8 = _adapt(v8.adapt_triggered_adaptive_v8, nm, 0, 101)
        r9 = _adapt(v9.adapt_triggered_adaptive_v9, nm, 0, 101)
        assert np.array_equal(np.array(r8["S"], bool), np.array(r9["S"], bool))
        for k in ("stage", "picks", "picks_round1", "picks_expanded", "n_pruned", "n_intervention",
                  "max_s", "audit", "n_self_removed", "n_self_added", "coverage_forced"):
            assert r8[k] == r9[k], (nm, k)
        assert int(r9["n_pair_tests"]) == 0 and r9["pair_nodes"] == []
        assert r9["audit_log"] == r8["audit_log"]


def test_v9_m2_equivalent_to_v8_on_c3():
    for seed in (101, 201, 301):
        for pi in (0, 2):
            r8 = _adapt(v8.adapt_triggered_adaptive_v8, "C3", pi, seed)
            r9 = _adapt(v9.adapt_triggered_adaptive_v9, "C3", pi, seed)
            assert np.array_equal(np.array(r8["S"], bool), np.array(r9["S"], bool)), (seed, pi)
            for k in ("stage", "picks", "picks_round1", "picks_expanded", "n_pruned",
                      "n_intervention", "n_pair_tests", "max_abs_pair_t", "pair_nodes",
                      "n_self_removed", "n_self_added", "audit"):
                assert r8[k] == r9[k], (seed, pi, k)
            # 判决一致：v6 证据的符号与 v8 的 S 判决一致（log>=3.9 ⇔ S[1,i,j]）
            for key, val in r9["audit_log"].items():
                d, i, j = (int(x) for x in key.split(","))
                if d == 1 and i in (6, 7) and j not in (6, 7) and r9["audit"]:
                    assert bool(val >= float(v6.AUDIT_T)) == bool(r9["S"][1, i, j]), (seed, pi, key, val)


def test_v9_c4_canon_all_perfect_and_group_channel():
    for seed in (101, 201, 301):
        for pi in range(3):
            r9 = _adapt(v9.adapt_triggered_adaptive_v9, "C4", pi, seed)
            T = sc.truth_mask("C4", pi)
            tp, fp, fn = _f1_stats(r9["S"], T)
            assert fp == 0 and fn == 0 and tp == int(T.sum()), (seed, pi, tp, fp, fn)
            if pi in (0, 2):
                assert r9["pair_nodes"] == [4, 5, 6, 7], (seed, pi)
                assert int(r9["n_pair_tests"]) == 24, (seed, pi)
                assert float(r9["max_abs_pair_t"]) >= float(v6.AUDIT_T), (seed, pi)
            else:
                assert r9["stage"] == "passive" and r9["audit"] is False, (seed, pi)
                assert int(r9["n_pair_tests"]) == 0 and r9["pair_nodes"] == [], (seed, pi)


def test_v9_selfloop_channel_preserved_c4():
    for seed in (101, 201, 301):
        for pi in (0, 2):
            r9 = _adapt(v9.adapt_triggered_adaptive_v9, "C4", pi, seed)
            S = np.array(r9["S"], bool)
            assert not S[1].diagonal().any(), (seed, pi)
            assert int(r9["n_self_added"]) == 0, (seed, pi)


def test_v9_signature_is_pure_observables():
    sig = inspect.signature(v9.adapt_triggered_adaptive_v9)
    names = set(sig.parameters)
    for bad in ("truth", "truth_mask", "u_true", "latent", "rho"):
        assert bad not in names
    assert names == set(inspect.signature(v8.adapt_triggered_adaptive_v8).parameters)
    s6 = set(inspect.signature(v9.audit_edges_v6).parameters)
    assert s6 == set(inspect.signature(v8.audit_edges_v5).parameters)


# ---------------- 合成 probe（m=3，识别极限） ----------------

def _synth_m3(Ws, seed=7):
    """合成 m=3 共因子组：节点 0、1 干净（1←0 lag1），组 {2,3,4} 同载荷 0.7·u(t)，
    组员 lag2 系数 Ws[k] 作用于 x_1(t−2)。返回 (passive 回合列表, do(1) 回合)。"""
    rng = np.random.default_rng(seed)
    D, grp = 5, (2, 3, 4)
    T = T_EP

    def _step(x, t, u, x1_val=None):
        xn = np.zeros(D)
        xn[0] = 0.5 * x[t - 1, 0] + 0.1 * rng.normal()
        if x1_val is None:
            xn[1] = 0.5 * x[t - 1, 1] + 0.4 * x[t - 1, 0] + 0.1 * rng.normal()
        else:
            xn[1] = x1_val
        for k, i in enumerate(grp):
            xn[i] = 0.5 * x[t - 1, i] + Ws[k] * x[t - 2, 1] + 0.7 * u + 0.1 * rng.normal()
        return xn

    passive = []
    for _ in range(16):
        x = np.zeros((T + 60, D)); u = 0.0
        x[:2] = rng.normal(0.0, 0.5, (2, D))
        for t in range(2, T + 60):
            u = 0.8 * u + rng.normal()
            x[t] = _step(x, t, u)
        passive.append(x[60:].copy())
    do = np.zeros((T + 2, D)); u = 0.0
    s = rng.choice([-1.0, 1.0], size=T)
    for t in range(2, T + 2):
        u = 0.8 * u + rng.normal()
        do[t] = _step(do, t, u, x1_val=s[t - 2])
    return passive, do[2:].copy()


def _learn_and_audit(Ws, s_vec, seed=7):
    passive, do = _synth_m3(Ws, seed=seed)
    lr = EBCELearner(5, lags=(1, 2))
    lr.fit(passive)
    return v9.audit_edges_v6(lr, {1: [do]}, s=np.asarray(s_vec, float), ac_tau=0.2,
                             t_threshold=float(v6.AUDIT_T), passive_eps=passive)


def test_v6_m3_partial_edges_and_signed_evidence():
    S, log, info = _learn_and_audit((0.25, 0.25, 0.0), [0.0, 0.0, 0.9, 0.9, 0.9])
    assert info["pair_nodes"] == [2, 3, 4]
    assert int(info["n_pair_tests"]) == 3          # C(3,2) 个无序对 × 1 个干净源列
    assert float(info["max_abs_pair_t"]) >= float(v6.AUDIT_T)
    # 有边的两个成员（2、3）接受，没边的 4 拒绝
    assert bool(S[1, 2, 1]) is True and bool(S[1, 3, 1]) is True and bool(S[1, 4, 1]) is False
    # 带方向证据：2、3 为正且 ≥ 阈值；4 为负（成员 4 低于别人）
    assert float(log[(1, 2, 1)]) >= float(v6.AUDIT_T)
    assert float(log[(1, 3, 1)]) >= float(v6.AUDIT_T)
    assert float(log[(1, 4, 1)]) <= -float(v6.AUDIT_T)


def test_v6_m3_equal_coefficients_identification_limit():
    # H23d 识别极限 probe：三个成员对同一源 j 的 lag2 系数完全相同 → 对差分对比恒为 0 → 谁都不报
    S, log, info = _learn_and_audit((0.25, 0.25, 0.25), [0.0, 0.0, 0.9, 0.9, 0.9])
    assert info["pair_nodes"] == [2, 3, 4] and int(info["n_pair_tests"]) == 3
    for i in (2, 3, 4):
        assert bool(S[1, i, 1]) is False, i
        assert abs(float(log[(1, i, 1)])) < float(v6.AUDIT_T), (i, log[(1, i, 1)])


def test_v6_m1_channel_disabled():
    S, log, info = _learn_and_audit((0.25, 0.0, 0.0), [0.0, 0.0, 0.9, 0.0, 0.0])
    assert info["pair_nodes"] == [] and int(info["n_pair_tests"]) == 0
    assert float(info["max_abs_pair_t"]) == 0.0
    # 通道未启用：结果与 v3 原判逐位相同
    passive, do = _synth_m3((0.25, 0.0, 0.0), seed=7)
    lr = EBCELearner(5, lags=(1, 2)); lr.fit(passive)
    S3, _, _ = v6.audit_edges_v3(lr, {1: [do]}, s=np.array([0.0, 0.0, 0.9, 0.0, 0.0]),
                                 ac_tau=0.2, t_threshold=float(v6.AUDIT_T))
    assert np.array_equal(S, S3)


def test_v6_m0_channel_disabled():
    S, log, info = _learn_and_audit((0.25, 0.0, 0.0), [0.0, 0.0, 0.0, 0.0, 0.0])
    assert info["pair_nodes"] == [] and int(info["n_pair_tests"]) == 0