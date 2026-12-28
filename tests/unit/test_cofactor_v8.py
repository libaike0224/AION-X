"""AX-MATH-00.22 单元测试：审计器 v5（v4 + 共因子对差分通道，`adaptive_budget_v8`）。

覆盖：
    - L=1（C2、C1 canon 101 P1）：v8 与 v7 逐字段一致（S / stage / picks / n_pruned / n_intervention 等），
      pair 通道不启用（n_pair_tests == 0、pair_nodes == []）；
    - C3 canon 101/201/301 × P1/P2/P3：v8 全部 F1=1.0（FP=0、FN=0）；P1/P3 启用 pair 通道（pair_nodes=[6,7]，
      n_pair_tests=6，max_abs_pair_t ≥ 3.9）；P2 被动相位不启用；
    - 自环通道保留（v8 在 C3 canon 101/201 仍清 6←6、7←7，lag2 对角全 False）；
    - `pair_diff_lag_t`：符号定向正确（真边进 a → β>0；真边进 b → β<0）且 |t| 大；
    - `audit_edges_v5` 的启用条件与证据：仅 L=2 且 |susp|==2 且 j 为干净列才启用；被动池并入前后 t 的差别（1.61 → >3.9）；
      j ∈ {a,b} 或 |susp|≠2 → 不启用；
    - 签名是纯观测量（不接收真值/潜变量/环境参数）。
"""
import inspect
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from aionx.envs import stress_confounded as sc  # noqa: E402
from aionx.primitives import adaptive_budget_v4 as v4  # noqa: E402
from aionx.primitives import adaptive_budget_v5 as v5  # noqa: E402
from aionx.primitives import adaptive_budget_v6 as v6  # noqa: E402
from aionx.primitives import adaptive_budget_v7 as v7  # noqa: E402
from aionx.primitives import adaptive_budget_v8 as v8  # noqa: E402
from aionx.primitives.ebce import EBCELearner  # noqa: E402

NOISE, T_EP = 0.1, 200
KW = dict(audit_threshold=v5.AUDIT_THRESHOLD, audit_t=v6.AUDIT_T, budget=2,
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


def test_v8_l1_c2_matches_v7():
    r7 = _adapt(v7.adapt_triggered_adaptive_v7, "C2", 0, 101)
    r8 = _adapt(v8.adapt_triggered_adaptive_v8, "C2", 0, 101)
    assert np.array_equal(np.array(r7["S"], bool), np.array(r8["S"], bool))
    for k in ("stage", "picks", "picks_round1", "picks_expanded", "n_pruned", "n_intervention",
              "max_s", "audit", "certified_round1", "n_self_removed", "n_self_added",
              "coverage_forced", "max_t_iv", "n_iv_tests"):
        assert r7[k] == r8[k], k
    assert int(r8["n_pair_tests"]) == 0 and r8["pair_nodes"] == []


def test_v8_l1_c1_matches_v7():
    r7 = _adapt(v7.adapt_triggered_adaptive_v7, "C1", 0, 101)
    r8 = _adapt(v8.adapt_triggered_adaptive_v8, "C1", 0, 101)
    assert np.array_equal(np.array(r7["S"], bool), np.array(r8["S"], bool))
    for k in ("stage", "picks", "n_pruned", "n_intervention", "audit"):
        assert r7[k] == r8[k], k
    assert int(r8["n_pair_tests"]) == 0 and r8["pair_nodes"] == []


def test_v8_c3_canon_all_perfect_and_pair_enabled():
    for seed in (101, 201, 301):
        for pi in range(3):
            r8 = _adapt(v8.adapt_triggered_adaptive_v8, "C3", pi, seed)
            T = sc.truth_mask("C3", pi)
            tp, fp, fn = _f1_stats(r8["S"], T)
            assert fp == 0 and fn == 0 and tp == int(T.sum()), (seed, pi, tp, fp, fn)
            if pi in (0, 2):
                assert r8["pair_nodes"] == [6, 7], (seed, pi)
                assert int(r8["n_pair_tests"]) == 6, (seed, pi)
                assert float(r8["max_abs_pair_t"]) >= float(v6.AUDIT_T), (seed, pi)
            else:
                assert int(r8["n_pair_tests"]) == 0 and r8["pair_nodes"] == [], (seed, pi)


def test_v8_selfloop_channel_preserved_c3():
    for seed in (101, 201, 301):
        for pi in (0, 2):
            r8 = _adapt(v8.adapt_triggered_adaptive_v8, "C3", pi, seed)
            S = np.array(r8["S"], bool)
            assert not S[1].diagonal().any(), (seed, pi)
            assert int(r8["n_self_added"]) == 0, (seed, pi)
            assert int(r8["n_self_removed"]) >= 1, (seed, pi)


def test_v8_passive_phase_pair_disabled():
    for pi in (1, 3):
        r8 = _adapt(v8.adapt_triggered_adaptive_v8, "C2", pi, 101)
        assert r8["audit"] is False and r8["stage"] == "passive"
        assert int(r8["n_pair_tests"]) == 0 and r8["pair_nodes"] == []


def test_v8_signature_is_pure_observables():
    sig = inspect.signature(v8.adapt_triggered_adaptive_v8)
    names = set(sig.parameters)
    for bad in ("truth", "truth_mask", "u_true", "latent", "rho"):
        assert bad not in names
    assert names == set(inspect.signature(v7.adapt_triggered_adaptive_v7).parameters)


def test_pair_diff_lag_t_sign_and_magnitude():
    rng = np.random.default_rng(0)
    Tlen = 3000
    W = 0.25
    for into_a in (True, False):   # 真 lag2 边进 a → d 系数 +W；进 b → d 系数 −W
        xa = np.zeros(Tlen); xb = np.zeros(Tlen); xj = rng.normal(size=Tlen)
        u = np.zeros(Tlen)
        for t in range(1, Tlen):
            u[t] = 0.8 * u[t - 1] + rng.normal(scale=0.6)
        for t in range(2, Tlen):
            xa[t] = 0.5 * xa[t - 1] + (W if into_a else 0.0) * xj[t - 2] + 0.7 * u[t] + 0.1 * rng.normal()
            xb[t] = 0.5 * xb[t - 1] + (0.0 if into_a else W) * xj[t - 2] + 0.7 * u[t] + 0.1 * rng.normal()
        ep = np.column_stack([xa, xb, xj])
        beta, tstat = v8.pair_diff_lag_t([ep], 0, 1, 2, [], (1, 2))
        expect = W if into_a else -W
        assert abs(beta - expect) < 0.05, (into_a, beta)
        assert tstat * expect > 0 and abs(tstat) > 10.0, (into_a, tstat)


def _learner_and_eps(seed=101, pi=2):
    eps = sc.sample_passive("C3", pi, 24, T_EP, NOISE, seed=seed)
    lr = EBCELearner(8, lags=(1, 2))
    lr.fit(eps[:16])
    return lr, eps


def test_audit_edges_v5_enable_conditions_and_evidence():
    lr, eps = _learner_and_eps(101, 2)
    inter = {4: [sc.sample_interventional("C3", 2, 4, T_EP, NOISE, seed=1500 + 200 + 4)[0]]}
    s_on = np.array([0.0] * 6 + [0.9, 0.9])

    # 启用 + 被动池并入：6←4 判 True、7←4 判 False，log 带方向证据
    S, log, info = v8.audit_edges_v5(lr, inter, s=s_on, ac_tau=0.2, t_threshold=3.9, passive_eps=eps[:16])
    assert info["pair_nodes"] == [6, 7] and int(info["n_pair_tests"]) == 1
    assert bool(S[1, 6, 4]) is True and bool(S[1, 7, 4]) is False
    assert float(log[(1, 6, 4)]) > 3.9 and float(log[(1, 7, 4)]) == -float(log[(1, 6, 4)])
    assert float(info["max_abs_pair_t"]) >= 3.9

    # 不并入被动池（仅 do 回合）：t 塌缩到 3.9 以下 → 判 False（如实保留负结果）
    S_do, log_do, info_do = v8.audit_edges_v5(lr, inter, s=s_on, ac_tau=0.2, t_threshold=3.9, passive_eps=None)
    assert bool(S_do[1, 6, 4]) is False and abs(float(log_do[(1, 6, 4)])) < 3.9

    # |susp| != 2（全干净 / 3 个可疑）→ 不启用
    S0, _, info0 = v8.audit_edges_v5(lr, inter, s=np.zeros(8), ac_tau=0.2, t_threshold=3.9, passive_eps=eps[:16])
    assert int(info0["n_pair_tests"]) == 0 and info0["pair_nodes"] == []
    s3 = np.array([0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.9])
    _, _, info3 = v8.audit_edges_v5(lr, inter, s=s3, ac_tau=0.2, t_threshold=3.9, passive_eps=eps[:16])
    assert int(info3["n_pair_tests"]) == 0 and info3["pair_nodes"] == []

    # j ∈ {a,b}（源列本身高可疑）→ 该列不启用
    inter_ab = {6: [sc.sample_interventional("C3", 2, 6, T_EP, NOISE, seed=1500 + 200 + 6)[0]]}
    _, _, info_ab = v8.audit_edges_v5(lr, inter_ab, s=s_on, ac_tau=0.2, t_threshold=3.9, passive_eps=eps[:16])
    assert int(info_ab["n_pair_tests"]) == 0 and info_ab["pair_nodes"] == [6, 7]


def test_pair_diff_lag_t_returns_none_on_short_data():
    ep = np.zeros((6, 3))
    assert v8.pair_diff_lag_t([ep], 0, 1, 2, [], (1, 2)) is None