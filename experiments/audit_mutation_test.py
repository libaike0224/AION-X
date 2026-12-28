#!/usr/bin/env python3
"""AX-MATH-00.1 真伪审计：变异测试（mutation testing）。

做法：
    1. 把项目复制到临时目录，原样跑一遍 pytest → 必须通过（基线）；
    2. 逐个注入 10 种真实缺陷，每个缺陷单独复制一份 → 跑 pytest → 必须失败（被捕获）；
    3. 记录每个变异被哪些测试捕获，写入 runs/audit_mutation_report.{json,md}。

如果某个变异没有被任何测试捕获，说明测试套件存在漏洞（假通过）。
用法：python experiments/audit_mutation_test.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CST = timezone(timedelta(hours=8))

IGNORE = shutil.ignore_patterns("__pycache__", ".pytest_cache", "runs", "docs", "*.zip")

MUTATIONS = [
    {
        "id": "M01",
        "file": "aionx/envs/env.py",
        "desc": "时间切换判断差一步（>= 改成 >）",
        "old": "fire = self._step >= int(rule.at_step)",
        "new": "fire = self._step > int(rule.at_step)",
    },
    {
        "id": "M02",
        "file": "aionx/envs/env.py",
        "desc": "切换时把状态重置回初值（破坏状态连续性）",
        "old": "self._active_name = rule.target_system",
        "new": "self._active_name = rule.target_system\n                self._x = self._x0.copy()",
    },
    {
        "id": "M03",
        "file": "aionx/envs/env.py",
        "desc": "噪声 RNG 不再用种子初始化（破坏可重复性）",
        "old": "self._rng = np.random.default_rng(self._initial_seed)",
        "new": "self._rng = np.random.default_rng()",
    },
    {
        "id": "M04",
        "file": "aionx/envs/env.py",
        "desc": "把隐藏参数塞进 public_spec（泄漏）",
        "old": '"integrator": "rk4",',
        "new": '"integrator": "rk4",\n            "params": self._active_params.tolist(),',
    },
    {
        "id": "M05",
        "file": "aionx/envs/env.py",
        "desc": "观测返回全部真实状态（破坏部分可观测）",
        "old": "idx = list(self._observe_dims)",
        "new": "idx = list(range(self._x.shape[0]))",
    },
    {
        "id": "M06",
        "file": "aionx/envs/env.py",
        "desc": "do-干预被静默忽略",
        "old": "x_next[dim_i] = float(val)",
        "new": "pass  # mutated: do ignored",
    },
    {
        "id": "M07",
        "file": "aionx/envs/integrators.py",
        "desc": "RK4 权重写错（k4 系数 1 改 2）",
        "old": "return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)",
        "new": "return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + 2.0 * k4)",
    },
    {
        "id": "M08",
        "file": "aionx/envs/systems.py",
        "desc": "阻尼振子恢复力符号写反（动力学错误）",
        "old": "return np.array([x[1], -omega * omega * x[0] - 2.0 * gamma * x[1]])",
        "new": "return np.array([x[1], omega * omega * x[0] - 2.0 * gamma * x[1]])",
    },
    {
        "id": "M09",
        "file": "aionx/envs/generator.py",
        "desc": "阈值切换的期望步数差一步（off-by-one）",
        "old": "expected_switch_step = int(hits[0]) + 1     # xs[i] 是第 i+1 步之后的状态",
        "new": "expected_switch_step = int(hits[0])     # mutated: off by one",
    },
    {
        "id": "M10",
        "file": "aionx/envs/env.py",
        "desc": "观测噪声不再注入",
        "old": "if self._noise_std > 0:",
        "new": "if False:  # mutated: noise disabled",
    },
    # ---------------- AX-MATH-00.2 基线新增变异 ----------------
    {
        "id": "M11",
        "file": "aionx/baselines/linear_ar.py",
        "desc": "AR 滞后窗口错位一格（用未来/错位数据当特征）",
        "old": "lags = [Y[p - 1 - i: len(Y) - 1 - i] for i in range(p)]",
        "new": "lags = [Y[p - i: len(Y) - i] for i in range(p)]",
    },
    {
        "id": "M12",
        "file": "aionx/baselines/persistence.py",
        "desc": "persistence 偷看真值：P[1:] = Y[1:]（look-ahead 泄漏）",
        "old": "P[1:] = Y[:-1]",
        "new": "P[1:] = Y[1:]",
    },
    {
        "id": "M13",
        "file": "aionx/baselines/metrics.py",
        "desc": "NMSE 被伪造缩小一半（虚报成绩）",
        "old": "nmse = float(np.mean(per)) / (noise_std ** 2)",
        "new": "nmse = float(np.mean(per)) / (noise_std ** 2) * 0.5",
    },
    {
        "id": "M14",
        "file": "aionx/baselines/gru.py",
        "desc": "GRU 忽略传入的 seed（写死 0）",
        "old": "torch.manual_seed(self.seed)",
        "new": "torch.manual_seed(0)",
    },
    # ---------------- AX-MATH-00.3 RGC-0.1 原语新增变异 ----------------
    {
        "id": "M15",
        "file": "aionx/primitives/relational_cell.py",
        "desc": "掩码不生效：_sync_mask 被架空，递归权重不受关系图约束",
        "old": "self.gru.weight_hh_l0.mul_(self.expanded_mask())",
        "new": "pass  # mutated: mask not enforced",
    },
    {
        "id": "M16",
        "file": "aionx/primitives/relational_cell.py",
        "desc": "grow 不经验证门控：无条件接受",
        "old": "accepted = bool(new_val < cur_val * (1.0 - grow_margin))",
        "new": "accepted = True  # mutated: grow accepted without gate",
    },
    {
        "id": "M17",
        "file": "aionx/primitives/relational_cell.py",
        "desc": "prune 不经验证门控：无条件接受",
        "old": "accepted = bool(new_val <= cur_val * (1.0 + prune_tol))",
        "new": "accepted = True  # mutated: prune accepted without gate",
    },
    {
        "id": "M18",
        "file": "aionx/primitives/relational_cell.py",
        "desc": "回滚不恢复 mask：被拒编辑留在关系图里",
        "old": "self.cell.mask.copy_(snap[1])",
        "new": "pass  # mutated: mask not restored",
    },
    # ---------------- AX-MATH-00.4 主动实验机制新增变异 ----------------
    {
        "id": "M19",
        "file": "aionx/active/probing.py",
        "desc": "主动策略从不施加干预（choose_action 被绕过，等同 passive）",
        "old": "act = learner.choose_action(y)",
        "new": "act = None  # mutated: active never probes",
    },
    {
        "id": "M20",
        "file": "aionx/active/hypothesis.py",
        "desc": "似然更新符号写反（残差越大反而越可信）",
        "old": "return -0.5 * resid / (float(noise_std) ** 2)",
        "new": "return 0.5 * resid / (float(noise_std) ** 2)",
    },
    {
        "id": "M21",
        "file": "aionx/active/hypothesis.py",
        "desc": "预测丢弃 do 覆盖语义（与 env.step 的 do 不一致）",
        "old": "yn[int(action[0])] = float(action[1])",
        "new": "pass  # mutated: do override dropped",
    },
    {
        "id": "M22",
        "file": "aionx/active/hypothesis.py",
        "desc": "MAP 取后验最小而不是最大",
        "old": "return int(np.argmax(self.posterior(logw)))",
        "new": "return int(np.argmin(self.posterior(logw)))",
    },
    # ---------------- AX-MATH-00.5 混淆对照策略新增变异 ----------------
    {
        "id": "M23",
        "file": "aionx/active/probing.py",
        "desc": "always_probe 退化成 passive（不干预）",
        "old": "act = (0, -1.0)",
        "new": "act = None  # mutated: always_probe becomes passive",
    },
    {
        "id": "M24",
        "file": "aionx/active/probing.py",
        "desc": "fixed_cycle_pm 不再交替（恒定 −1.0）",
        "old": "act = (0, -1.0 if t % 2 == 0 else 1.0)",
        "new": "act = (0, -1.0)  # mutated: cycle becomes constant",
    },
    {
        "id": "M25",
        "file": "aionx/primitives/dce.py",
        "desc": "延迟环错位：ring = [h] + ring[1:]（丢旧状态，延迟支路失效）",
        "old": "ring = [h] + ring[:-1]",
        "new": "ring = [h] + ring[1:]  # mutated: delay ring broken",
    },
    {
        "id": "M26",
        "file": "aionx/primitives/dce.py",
        "desc": "稀疏惩罚恒为 0（门控不再被压）",
        "old": "            return self.gates().mean()",
        "new": "            return torch.zeros((), dtype=torch.float32)  # mutated: no penalty",
    },
    {
        "id": "M27",
        "file": "aionx/primitives/dce.py",
        "desc": "forward 里忽略门控：W = self.A（g 不参与计算）",
        "old": "W = self.A * self.gates()                   # (D,H,H)",
        "new": "W = self.A  # mutated: gates ignored",
    },
    {
        "id": "M28",
        "file": "aionx/primitives/ebce.py",
        "desc": "BIC 去掉复杂度惩罚（k·log n → 0，纯噪声也会长出边）",
        "old": "return n * math.log(rss / n + 1e-300) + k * math.log(n)",
        "new": "return n * math.log(rss / n + 1e-300)  # mutated: no complexity penalty",
    },
    {
        "id": "M29",
        "file": "aionx/primitives/ebce.py",
        "desc": "结构搜索只能加边、不能删边（反例检验失效）",
        "old": "cand = list(range(self.n_cand))          # 加边和删边都是候选",
        "new": "cand = np.flatnonzero(~act).tolist()  # mutated: additions only",
    },
    {
        "id": "M30",
        "file": "aionx/primitives/ebce.py",
        "desc": "重估权重时忽略结构掩码（全连接权重泄漏进预测）",
        "old": "cols = np.flatnonzero(self._act_of(i).astype(bool)).tolist()",
        "new": "cols = list(range(self.n_cand))  # mutated: ignore structure mask",
    },
    {
        "id": "M31",
        "file": "aionx/primitives/ebce_active.py",
        "desc": "干预审计不跳过目标==源（自环方程被 do 覆盖破坏后被错误清掉）",
        "old": "            if i == j:\n                continue",
        "new": "            if False:\n                continue  # mutated: audit self equations too",
    },
    {
        "id": "M32",
        "file": "aionx/primitives/ebce_active.py",
        "desc": "审计判定恒为支持（ΔBIC 阈值被忽略，伪边删不掉）",
        "old": "S_new[d_idx, i, j] = bool(delta >= threshold)",
        "new": "S_new[d_idx, i, j] = True  # mutated: accept every edge",
    },
    {
        "id": "M33",
        "file": "aionx/primitives/ebce_active.py",
        "desc": "残差自相关退化成自相关（恒 1，节点排序失效）",
        "old": "ac[i] = abs(float(np.corrcoef(r[1:], r[:-1])[0, 1]))",
        "new": "ac[i] = abs(float(np.corrcoef(r[1:], r[1:])[0, 1]))  # mutated: self-corr = 1",
    },
    {
        "id": "M34",
        "file": "aionx/primitives/budget_ledger.py",
        "desc": "预算账本步数多算一步（len(ep) 当步数，+1）",
        "old": "return max(int(len(ep)) - 1, 0)",
        "new": "return max(int(len(ep)), 0)  # mutated: off by one",
    },
    {
        "id": "M35",
        "file": "aionx/primitives/budget_ledger.py",
        "desc": "总步数只取第一条回合（忽略其余回合）",
        "old": "return sum(episode_steps(ep) for ep in episodes)",
        "new": "return episode_steps(episodes[0]) if episodes else 0  # mutated: first only",
    },
    {
        "id": "M36",
        "file": "aionx/primitives/budget_ledger.py",
        "desc": "账本把回合数当步数记账",
        "old": "self._steps[arm] = count_steps(eps)",
        "new": "self._steps[arm] = len(eps)  # mutated: episodes as steps",
    },
    {
        "id": "M37",
        "file": "experiments/ax_math_00_9_budget.py",
        "desc": "P24 臂退化成只有 16 条被动回合（等预算对照失真）",
        "old": "p24 = sample_confounded_episodes(A1, N_TRAIN + EXTRA_EQUAL, T_EP, NOISE, seed=seed)",
        "new": "p24 = sample_confounded_episodes(A1, N_TRAIN, T_EP, NOISE, seed=seed)  # mutated: 16 only",
    },
    {
        "id": "M38",
        "file": "aionx/primitives/change_audit.py",
        "desc": "触发门判断写反（≥ 改成 <，该审的不审、不该审的乱审）",
        "old": "audit = bool(max_ac >= float(ac_threshold))",
        "new": "audit = bool(max_ac < float(ac_threshold))  # mutated: inverted trigger",
    },
    {
        "id": "M39",
        "file": "aionx/primitives/change_audit.py",
        "desc": "触发门永不审计（audit 分支被禁用，退化成纯被动）",
        "old": "    if audit:\n        S_new, log = audit_edges",
        "new": "    if False:  # mutated: never audit\n        S_new, log = audit_edges",
    },
    {
        "id": "M40",
        "file": "aionx/primitives/change_audit.py",
        "desc": "触发后忽略审计结果（直接沿用被动临时结构）",
        "old": "S_new, log = audit_edges(learner, inter_by_node, threshold=audit_threshold)",
        "new": "S_new, log = learner.S.copy(), None  # mutated: ignore audit result",
    },
    {
        "id": "M41",
        "file": "aionx/envs/switching_confounded.py",
        "desc": "P3 的混杂被关掉（ρ 设 0，切换流失去混杂重开）",
        "old": "PHASE_RHO = {\"P1\": RHO_ON, \"P2\": RHO_OFF, \"P3\": RHO_ON}",
        "new": "PHASE_RHO = {\"P1\": RHO_ON, \"P2\": RHO_OFF, \"P3\": RHO_OFF}  # mutated: P3 confound off",
    },
    {
        "id": "M42",
        "file": "aionx/primitives/online_change.py",
        "desc": "切换检测只用单侧上升（z > h，漏掉 P1→P2 下降型切换）",
        "old": "if abs(z) > self.log_threshold:",
        "new": "if z > self.log_threshold:  # mutated: one-sided only",
    },
    {
        "id": "M43",
        "file": "aionx/primitives/online_change.py",
        "desc": "检测统计量恒为 0（EWMA 比值被架空，切换永远检测不到）",
        "old": "z = math.log((max(self.s, 0.0) + self.eps) / (self.s0 + self.eps))",
        "new": "z = 0.0  # mutated: statistic disabled",
    },
    {
        "id": "M44",
        "file": "aionx/primitives/online_change.py",
        "desc": "EWMA 不再平滑（直接用当前一步损失，平稳期误报）",
        "old": "self.s = (1.0 - self.alpha) * self.s + self.alpha * max(l, 0.0)",
        "new": "self.s = max(l, 0.0)  # mutated: no smoothing",
    },
    {
        "id": "M45",
        "file": "experiments/ax_math_00_11_stream.py",
        "desc": "流式切换步数账忘算检测所在回合（虚报 0 检测开销）",
        "old": "post_switch_steps[pname] = int((start + N_WINDOW + N_EXTRA) * T_EP)",
        "new": "post_switch_steps[pname] = int((N_WINDOW + N_EXTRA) * T_EP)  # mutated: forget detection episode",
    },
    {
        "id": "M46",
        "file": "aionx/primitives/rcs.py",
        "desc": "RCS 去掉覆盖项（只留风险项 → 漏边列永远选不到）",
        "old": "    return np.maximum(risk, cov_term)",
        "new": "    return risk  # mutated: coverage term disabled",
    },
    {
        "id": "M47",
        "file": "aionx/primitives/rcs.py",
        "desc": "覆盖项不再要求源节点干净（被混杂节点的空列也拿覆盖分，挤掉漏边列）",
        "old": "        clean = (ac < float(ac_tau)).astype(float)",
        "new": "        clean = np.ones_like(ac)  # mutated: confounded nodes counted as clean",
    },
    {
        "id": "M48",
        "file": "aionx/primitives/rcs.py",
        "desc": "风险项去掉混杂加权（1 + ac/AC_TAU 退化为 1）",
        "old": "    risk = sus * (1.0 + ac / float(ac_tau)) if use_ac else sus.copy()",
        "new": "    risk = sus.copy()  # mutated: confound weight dropped",
    },
    {
        "id": "M49",
        "file": "aionx/primitives/rcs.py",
        "desc": "选题不排除已选节点（同一条列可被重复探测，预算作废）",
        "old": "        s[j] = -np.inf\n    return out",
        "new": "        pass  # mutated: already-chosen probe can be picked again\n    return out",
    },
    {
        "id": "M50",
        "file": "aionx/primitives/rcs.py",
        "desc": "自环被当成交叉出边计入风险与覆盖（探测不到的自环占掉预算）",
        "old": "        if i == j:\n            continue                      # 自环：do(x_j) 覆盖自身方程，无法审计 → 不计风险、不算覆盖",
        "new": "        if i == j:\n            pass  # mutated: self-loops treated as cross edges",
    },

{
        "id": "M51",
        "file": "aionx/primitives/change_audit_budget.py",
        "desc": "RCS 选题方向反了：选最低分而不是最高分的源列（预算 2 选到无信息列）",
        "old": "            raw_picks = select_probes(score, budget)",
        "new": "            raw_picks = list(np.argsort(score, kind=\"stable\")[:int(budget)])  # mutated: lowest scores picked",
    },
    {
        "id": "M52",
        "file": "aionx/primitives/change_audit_budget.py",
        "desc": "残差自相关门取反（门开走被动分支、门关走干预分支）",
        "old": "    if audit:\n        margins = edge_margins(learner, plist)",
        "new": "    if not audit:  # mutated: gate inverted\n        margins = edge_margins(learner, plist)",
    },
    {
        "id": "M53",
        "file": "aionx/primitives/change_audit_budget.py",
        "desc": "门关时忽略追加的 8 条被动回合（只拟合 16 条窗口）",
        "old": "        extended = plist + list(extra_passive)",
        "new": "        extended = plist  # mutated: extra passive episodes ignored",
    },
    {
        "id": "M54",
        "file": "aionx/primitives/change_audit_budget.py",
        "desc": "门开后无视 picks，仍然把全部 D 个源列都审计（预算名存实亡）",
        "old": "        sub = {int(j): list(inter_by_node[int(j)]) for j in picks}",
        "new": "        sub = {int(j): list(inter_by_node[int(j)]) for j in range(int(obs_dim))}  # mutated: audits all nodes",
    },
    {
        "id": "M55",
        "file": "aionx/primitives/change_audit_budget.py",
        "desc": "n_intervention 记账谎报成全量节点数（成本账本失真）",
        "old": "        n_inter = int(len(picks))",
        "new": "        n_inter = int(len(inter_by_node))  # mutated: reports full budget",
    },
    {
        "id": "M56",
        "file": "aionx/primitives/change_audit_budget.py",
        "desc": "全节点审计对照臂退化：只看前 2 列（预算 D 的等价性破坏）",
        "old": "    return list(range(len(ac)))",
        "new": "    return list(range(min(2, len(ac))))  # mutated: full-audit arm degraded",
    },
    {
        "id": "M57",
        "file": "aionx/primitives/adaptive_budget.py",
        "desc": "ABP 停止判据恒真：第一轮之后永远不复核、不扩张（退化成 00.13 的固定 B=2，G3 缺边不恢复）",
        "old": "        if certified:\n            stage = \"round1\"",
        "new": "        if True:  # mutated: never expands even when round1 is silent\n            stage = \"round1\"",
    },
    {
        "id": "M58",
        "file": "aionx/primitives/adaptive_budget.py",
        "desc": "ABP 停止判据恒假：认证通过也一律扩张（H8 上多花钱、退化成全干净列审计）",
        "old": "        if certified:",
        "new": "        if False:  # mutated: always expands even when certified",
    },
    {
        "id": "M59",
        "file": "aionx/primitives/adaptive_budget.py",
        "desc": "扩张集合不再过滤干净源列（把被潜变量混杂的 6/7 列也补审，预算与'只审干净列'语义被破坏）",
        "old": "            picks_exp = [int(j) for j in range(int(obs_dim))\n                         if float(ac[j]) < float(ac_tau) and int(j) not in picks_r1]",
        "new": "            picks_exp = [int(j) for j in range(int(obs_dim))\n                         if int(j) not in picks_r1]  # mutated: confounded columns included",
    },
    {
        "id": "M60",
        "file": "aionx/primitives/adaptive_budget.py",
        "desc": "扩张轮审计结果不合并回结构（S_final 停留在第一轮 S1，扩张白花钱）",
        "old": "            S_final = np.array(S1, dtype=bool)\n            for j in picks_exp:\n                S_final[:, :, j] = S2[:, :, j]",
        "new": "            S_final = np.array(S1, dtype=bool)\n            for j in picks_exp:\n                pass  # mutated: expanded audit results not merged",
    },
    {
        "id": "M61",
        "file": "aionx/primitives/adaptive_budget.py",
        "desc": "扩张轮的补审列不计入 picks/账本（n_intervention 只报第一轮 2 条，成本失真）",
        "old": "        picks = picks_r1 + picks_exp",
        "new": "        picks = list(picks_r1)  # mutated: expanded probes not accounted",
    },
    {
        "id": "M62",
        "file": "aionx/primitives/adaptive_budget.py",
        "desc": "停止判据只看第一个混杂目标（其余 T_high 目标没有干净父边也算认证通过 → 提前停）",
        "old": "    for i in high_ac_targets(ac, hi_threshold):",
        "new": "    for i in high_ac_targets(ac, hi_threshold)[:1]:  # mutated: only first high-ac target checked",
    },
    {
        "id": "M63",
        "file": "aionx/primitives/adaptive_budget_v2.py",
        "desc": "ABP-0.2 停止判据去掉条件 (ii)：T_high 有未审计源列的已接受入边（如 7←6 伪边）也算认证通过 → 425/424 类种子 round1 提前停、伪边残留",
        "old": "        certified = bool(parents_ok and not unverified)",
        "new": "        certified = bool(parents_ok)  # mutated: condition (ii) dropped",
    },
    {
        "id": "M64",
        "file": "aionx/primitives/adaptive_budget_v2.py",
        "desc": "扩张集合去掉「疑点列」：只审剩余干净列，混杂列上带着未审计入边（如 7←6）的源列不被补审 → 伪边残留",
        "old": "                         if int(j) not in audited and (float(ac[j]) < float(ac_tau) or int(j) in doubt_cols)]",
        "new": "                         if int(j) not in audited and float(ac[j]) < float(ac_tau)]  # mutated: doubt cols dropped",
    },
    {
        "id": "M65",
        "file": "aionx/primitives/adaptive_budget_v2.py",
        "desc": "门关被动分支关闭 EFP-0.1：被动拟合后的弱伪边（余量 < δ）不被剪 → P2 被动路径退化回 00.14",
        "old": "        if prune_delta > 0.0:\n            S_final, remp = prune_passive_columns(learner, S_final, extended, set(), prune_delta)",
        "new": "        if False:  # mutated: passive-branch EFP disabled\n            S_final, remp = prune_passive_columns(learner, S_final, extended, set(), prune_delta)",
    },
    {
        "id": "M66",
        "file": "aionx/primitives/adaptive_budget_v2.py",
        "desc": "EFP 忽略 protected_cols：被审计列（有干预证据的边）也纳入剪枝 → 已确认的边被误删",
        "old": "    protected = {int(j) for j in protected_cols}",
        "new": "    protected = set()  # mutated: protected columns ignored",
    },
    {
        "id": "M67",
        "file": "aionx/primitives/adaptive_budget_v2.py",
        "desc": "EFP 剪枝方向反了（余量 < δ 改成余量 > δ）：先删强证据边、弱伪边留下 → 剪枝变成破坏",
        "old": "            if m < float(delta) and (worst is None or m < worst[0]):",
        "new": "            if m > float(delta) and (worst is None or m > worst[0]):  # mutated: prune direction inverted",
    },
    {
        "id": "M68",
        "file": "aionx/primitives/adaptive_budget_v2.py",
        "desc": "unverified_high_ac_edges 不排除已审计源列：已审过的干净父边也被当成「未验证」→ ABP-0.2 永远不认证、第一轮就退化成全扩张",
        "old": "            if j != i and j not in audited and bool(S[0, i, j]):",
        "new": "            if j != i and bool(S[0, i, j]):  # mutated: audited columns not excluded",
    },    {
        "id": "M69",
        "file": "aionx/primitives/adaptive_budget_v3.py",
        "desc": "ABP-0.2L 的 any_lag 只看滞后1（S[0]）：L=2 时滞后2上的边被忽略 → 停止判据/未审计判断漏看二阶边",
        "old": "    return bool(np.any(S[:, int(i), int(j)]))",
        "new": "    return bool(S[0, int(i), int(j)])  # mutated: only lag-1 checked",
    },
    {
        "id": "M70",
        "file": "aionx/primitives/adaptive_budget_v3.py",
        "desc": "v3 的 unverified_high_ac_edges 不排除已审计源列：审过的干净父边也被当成未验证 → 永远不认证、第一轮退化成全扩张",
        "old": "            if j != i and j not in audited and any_lag(S, i, j):",
        "new": "            if j != i and any_lag(S, i, j):  # mutated: audited columns not excluded",
    },
    {
        "id": "M71",
        "file": "aionx/primitives/adaptive_budget_v3.py",
        "desc": "v3 的 clean_parents_ok 丢掉 ac_tau 条件：任何来源（包括高 ac 混杂列）的父边都算干净父边 → 条件 (i) 虚真",
        "old": "            if j != i and float(ac[j]) < float(ac_tau) and any_lag(S, i, j):",
        "new": "            if j != i and any_lag(S, i, j):  # mutated: ac_tau condition dropped",
    },
    {
        "id": "M72",
        "file": "aionx/primitives/adaptive_budget_v3.py",
        "desc": "v3 的 count_high_ac_additions 不筛高 ac 目标：低 ac 节点上的新边也算成「高 ac 新增」→ additions_high_ac 计数失真",
        "old": "        if float(ac[i]) < float(hi_threshold):\n            continue",
        "new": "        if False:  # mutated: high-ac target filter dropped\n            continue",
    },
    {
        "id": "M73",
        "file": "aionx/primitives/adaptive_budget_v3.py",
        "desc": "v3 认证判据去掉条件 (ii)（unverified 为空）：T_high 有未审计源列的已接受入边也算认证 → round1 提前停、C1 P3 伪边残留",
        "old": "        certified = bool(parents_ok and not unverified)",
        "new": "        certified = bool(parents_ok)  # mutated: condition (ii) dropped",
    },
    {
        "id": "M74",
        "file": "aionx/primitives/adaptive_budget_v3.py",
        "desc": "v3 门关被动分支关闭 EFP-0.1：被动重拟合后的弱伪边不被剪 → C3 P2（L=2 被动路径）F1 下降",
        "old": "        if prune_delta > 0.0:\n            S_final, remp = prune_passive_columns(learner, S_final, extended, set(), prune_delta)",
        "new": "        if False:  # mutated: passive-branch EFP disabled\n            S_final, remp = prune_passive_columns(learner, S_final, extended, set(), prune_delta)",
    },
    {
        "id": "M75",
        "file": "aionx/envs/stress_confounded.py",
        "desc": "压力族生成器给每个滞后都加自环（lag2 也有 0.5 自环）→ C3 伴随矩阵谱半径越界（>1），动力学失稳",
        "old": "        if lag == 1:\n            for i in range(D):\n                A[i, i] = SELF_W",
        "new": "        if True:  # mutated: self-loop added to every lag\n            for i in range(D):\n                A[i, i] = SELF_W",
    },
    {
        "id": "M76",
        "file": "aionx/envs/stress_confounded.py",
        "desc": "压力族生成器丢掉滞后2交叉边（权重写 0）：C3 退化成纯滞后1 环境，真值掩码缺 lag2 边",
        "old": "        elif lag == 2:\n            for (i, j) in ph[\"edges_l2\"]:\n                A[i, j] = LAG2_W",
        "new": "        elif lag == 2:\n            for (i, j) in ph[\"edges_l2\"]:\n                A[i, j] = 0.0  # mutated: lag-2 edges dropped",
    },
    {
        "id": "M77",
        "file": "experiments/ax_math_00_16_topology_stress.py",
        "desc": "00.16 实验脚本的滞后感知损失退化为 m=1（按 lag=1 取 pred[1:]）：L=2 时 L=2 部分预测为 NaN → 检测器/基线损失非有限",
        "old": "    m = max(int(d) for d in learner.lags)\n    return np.mean((e[m:] - pred[m:]) ** 2, axis=1)",
        "new": "    m = 1  # mutated: lag-unaware loss\n    return np.mean((e[m:] - pred[m:]) ** 2, axis=1)",
    },
    {
        "id": "M78",
        "file": "experiments/ax_math_00_16_topology_stress.py",
        "desc": "00.16 实验脚本的切换检测扫描永不触发（detector.step 结果被忽略）：阶段切换全部记成未检测（假阴性）",
        "old": "            if detector.step(l):\n                return {\"detected\": True,",
        "new": "            if False:  # mutated: detection scan disabled\n                return {\"detected\": True,",
    },    {
        "id": "M79",
        "file": "aionx/primitives/adaptive_budget_v4.py",
        "desc": "门 v2 的残差可疑度退化成旧门 ac（cc 被丢掉）：L=2 下 C3 混杂相门关、主臂退回零干预被动（00.16 边界回归）",
        "old": "    return np.maximum(ac, cc), ac, cc",
        "new": "    return ac, ac, cc  # mutated: cross-residual correlation dropped",
    },
    {
        "id": "M80",
        "file": "aionx/primitives/adaptive_budget_v4.py",
        "desc": "门 v2 判据阈值失效（max_s >= cc_threshold 改成 max_s > 1.5）：门永远关 → C3 混杂相也不审计",
        "old": "    return bool(max_s >= float(cc_threshold)), s, ac, cc",
        "new": "    return bool(max_s > 1.5), s, ac, cc  # mutated: gate threshold broken",
    },
    {
        "id": "M81",
        "file": "aionx/primitives/adaptive_budget_v4.py",
        "desc": "residual_cross_corr 直接返回全 0（跨节点残差相关未计算）→ 门 v2 看不到同期共享成分",
        "old": "    cc = np.zeros(D, dtype=float)\n    if R.shape[0] < 3:",
        "new": "    cc = np.zeros(D, dtype=float)\n    return cc  # mutated: cross-correlation disabled\n    if R.shape[0] < 3:",
    },
    {
        "id": "M82",
        "file": "aionx/primitives/adaptive_budget_v4.py",
        "desc": "v4 扩张集合丢掉疑点列（只看 s_j < ac_tau）：带未审计入边的源列不被补审 → C1 P1 扩张集缺 [6,9]",
        "old": "                         if int(j) not in audited and (float(s[j]) < float(ac_tau) or int(j) in doubt_cols)]",
        "new": "                         if int(j) not in audited and float(s[j]) < float(ac_tau)]  # mutated: doubt cols dropped",
    },
    {
        "id": "M83",
        "file": "aionx/primitives/adaptive_budget_v4.py",
        "desc": "v4 认证判据去掉条件 (ii)（unverified 为空）：C2 P3 第一轮就认证通过、不再扩张 → 伪边残留",
        "old": "        certified = bool(parents_ok and not unverified)",
        "new": "        certified = bool(parents_ok)  # mutated: condition (ii) dropped",
    },
    {
        "id": "M84",
        "file": "aionx/primitives/adaptive_budget_v4.py",
        "desc": "v4 门关被动分支关闭 EFP-0.1：C3 P2 被动路径的 4 条弱伪边不被剪",
        "old": "        if prune_delta > 0.0:\n            S_final, remp = prune_passive_columns(learner, S_final, extended, set(), prune_delta)",
        "new": "        if False:  # mutated: passive-branch EFP disabled\n            S_final, remp = prune_passive_columns(learner, S_final, extended, set(), prune_delta)",
    },
    {
        "id": "M85",
        "file": "aionx/primitives/adaptive_budget_v4.py",
        "desc": "门 v2 阈值常数被改（CC_THRESHOLD 0.15 → 1.5）：与预注册冻结值不一致",
        "old": "CC_THRESHOLD = 0.15       # 门 v2 阈值（与 AC_THRESHOLD 同值，冻结）",
        "new": "CC_THRESHOLD = 1.5       # mutated: threshold changed",
    },
    {
        "id": "M86",
        "file": "experiments/ax_math_00_17_gate_v2.py",
        "desc": "00.17 实验脚本把主臂的门 v2 阈值传成 1.5（强制关门）：主臂在 C3/C1/C2 都退化成被动",
        "old": "                                           ac_threshold=AC_THRESHOLD, cc_threshold=CC_THRESHOLD,",
        "new": "                                           ac_threshold=AC_THRESHOLD, cc_threshold=1.5,  # mutated: gate v2 forced closed",
    },
    {
        "id": "M87",
        "file": "aionx/primitives/adaptive_budget_v5.py",
        "desc": "审计器 v2 深滞后阈值被改（AUDIT_T 3.9 → 30.0）：DO(x4)→7 真 lag2 边被拒、伪边不再被接受",
        "old": "AUDIT_T = 3.9             # 审计器 v2 深滞后 2SLS 的 |t| 阈值（冻结；与 ΔBIC_drop=10, n=200 等价）",
        "new": "AUDIT_T = 30.0            # mutated: threshold raised",
    },
    {
        "id": "M88",
        "file": "aionx/primitives/adaptive_budget_v5.py",
        "desc": "审计器 v2 仪器滞后集被清空（z_lags=()）：L=2 时深滞后 IV 块被跳过、退回旧审计",
        "old": "    z_lags = tuple(range(1, 3 * L + 1)) if L >= 2 else ()",
        "new": "    z_lags = ()  # mutated: no instruments",
    },
    {
        "id": "M89",
        "file": "aionx/primitives/adaptive_budget_v5.py",
        "desc": "审计器 v2 2SLS 判据门槛被置零（|t|≥0.0）：所有 lag2 边一律接受",
        "old": "                    S_new[d_idx, i, j] = bool(abs(td) >= float(t_threshold))",
        "new": "                    S_new[d_idx, i, j] = bool(abs(td) >= 0.0)  # mutated: accept all",
    },
    {
        "id": "M90",
        "file": "aionx/primitives/adaptive_budget_v5.py",
        "desc": "审计器 v2 去掉干净中介控制（ctrl=[]）：经干净中介的间接路径变成伪 lag2 边",
        "old": "                ctrl = _clean_ctrl_cols(learner, i, j, s, ac_tau)",
        "new": "                ctrl = []  # mutated: no clean controls",
    },
    {
        "id": "M91",
        "file": "aionx/primitives/adaptive_budget_v5.py",
        "desc": "干净控制集规则被放宽（去掉 s_k<ac_tau 的干净性检查）：把可疑节点也当控制，功率崩",
        "old": "        if bool(learner.S[0, i, k]) and (s is None or float(s[k]) < float(ac_tau)):",
        "new": "        if bool(learner.S[0, i, k]):  # mutated: no clean filter",
    },
    {
        "id": "M92",
        "file": "aionx/primitives/adaptive_budget_v5.py",
        "desc": "2SLS 的 t 统计量退化成点估计（t=beta）：|beta|≈0.36 < 3.9 使全部深滞后边被拒",
        "old": "    t = beta / se",
        "new": "    t = beta  # mutated: no standardization",
    },
    {
        "id": "M93",
        "file": "aionx/primitives/adaptive_budget_v5.py",
        "desc": "2SLS 结构方程丢掉 s 的各滞后列（填 0）：工具与回归元脱钩、t 全乱",
        "old": "            r += [s[t - d] for d in lags]",
        "new": "            r += [0.0 for d in lags]  # mutated: drop s lags from X",
    },
    {
        "id": "M94",
        "file": "aionx/primitives/adaptive_budget_v5.py",
        "desc": "2SLS 退化成 OLS（Xhat=X）：被混杂目标滞后与 u(t) 共线、伪 lag2 6←5/7←5 复活",
        "old": "    Xhat = Pz @ X",
        "new": "    Xhat = X  # mutated: OLS instead of 2SLS",
    },
    {
        "id": "M95",
        "file": "aionx/primitives/adaptive_budget_v5.py",
        "desc": "审计器 v2 深滞后块被整块跳过（if False）：S_new 的 lag≥2 行保留被动结构",
        "old": "        if L >= 2 and z_lags:",
        "new": "        if False:  # mutated: skip IV block",
    },
    {
        "id": "M96",
        "file": "aionx/primitives/adaptive_budget_v5.py",
        "desc": "审计器 v2 的 lag1 审计门槛被置零（delta≥0.0）：lag1 结构变成全接受",
        "old": "            S_new[0, i, j] = bool(delta >= threshold)",
        "new": "            S_new[0, i, j] = bool(delta >= 0.0)  # mutated: accept all lag1",
    },
    {
        "id": "M97",
        "file": "aionx/primitives/adaptive_budget_v5.py",
        "desc": "仪器滞后窗口被缩成 z∈{1..L}（L=2 时只有 1..2）：工具与原方程内生列重合、2SLS 失效",
        "old": "    z_lags = tuple(range(1, 3 * L + 1)) if L >= 2 else ()",
        "new": "    z_lags = tuple(range(1, L + 1)) if L >= 2 else ()  # mutated: short instrument window",
    },
    {
        "id": "M98",
        "file": "aionx/primitives/adaptive_budget_v6.py",
        "desc": "自环判决门槛被置零（|t_own|≥0.0）：所有 lag2 自环一律接受，6←6/7←7 留在结构里",
        "old": "            new_val = bool(float(abst) >= float(audit_t))",
        "new": "            new_val = bool(float(abst) >= 0.0)  # mutated: accept all self loops",
    },
    {
        "id": "M99",
        "file": "aionx/primitives/adaptive_budget_v6.py",
        "desc": "自环判决结果写不回去（S_final 赋值被删）：自环通道形同虚设",
        "old": "            S_final[d_idx, i_, i_] = new_val",
        "new": "            pass  # mutated: decision not written back",
    },
    {
        "id": "M100",
        "file": "aionx/primitives/adaptive_budget_v6.py",
        "desc": "自环判决循环被清空：两轮收集的 own-lag 证据从不落地",
        "old": "        for (d_idx, i_), (abst, st, jj) in sorted(own_all.items()):",
        "new": "        for (d_idx, i_), (abst, st, jj) in []:  # mutated: self-loop loop emptied",
    },
    {
        "id": "M101",
        "file": "aionx/primitives/adaptive_budget_v6.py",
        "desc": "自环证据错用交叉边 t（t_own 换成 t_s）：把 s_j 的显著 t 当自身滞后证据 → 自环被误接受",
        "old": "                    to = float(town[d_idx])",
        "new": "                    to = float(ts[d_idx])  # mutated: cross t used as own evidence",
    },
    {
        "id": "M102",
        "file": "aionx/primitives/adaptive_budget_v6.py",
        "desc": "_iv_lag_t_both 返回值顺序写反（t_own 与 t_s 对调）：交叉边与自环证据串位",
        "old": "    return [float(t[L + d]) for d in range(L)], [float(t[d]) for d in range(L)]",
        "new": "    return [float(t[d]) for d in range(L)], [float(t[L + d]) for d in range(L)]  # mutated: swapped",
    },
    {
        "id": "M103",
        "file": "aionx/primitives/adaptive_budget_v6.py",
        "desc": "2SLS 的 t 统计量退化成点估计（t=beta）：全部深滞后/自环 |t| 塌到 <3.9 → 一律拒绝",
        "old": "    t = beta / se",
        "new": "    t = beta  # mutated: no standardization",
    },
    {
        "id": "M104",
        "file": "aionx/primitives/adaptive_budget_v6.py",
        "desc": "审计器 v3 的深滞后块被整块跳过（if False）：own_t 为空，自环通道不触发",
        "old": "        if L >= 2 and z_lags:",
        "new": "        if False:  # mutated: skip deep-lag block",
    },
    {
        "id": "M105",
        "file": "aionx/primitives/adaptive_budget_v6.py",
        "desc": "审计器 v3 的仪器滞后集被清空（z_lags=()）：L=2 时深滞后块不执行、自环证据为空",
        "old": "    z_lags = tuple(range(1, 3 * L + 1)) if L >= 2 else ()",
        "new": "    z_lags = ()  # mutated: no instruments",
    },
    {
        "id": "M106",
        "file": "aionx/primitives/adaptive_budget_v6.py",
        "desc": "自环删除计数被条件屏蔽（if False）：n_self_removed 恒 0，成本账本谎报",
        "old": "            if old_val and not new_val:",
        "new": "            if False:  # mutated: removal counter disabled",
    },
    {
        "id": "M107",
        "file": "aionx/primitives/adaptive_budget_v6.py",
        "desc": "返回字典里 n_self_removed / n_self_added 硬编码成 0（自环判决账本失真）",
        "old": "            \"n_self_removed\": int(n_self_removed), \"n_self_added\": int(n_self_added),",
        "new": "            \"n_self_removed\": 0, \"n_self_added\": 0,  # mutated: ledger falsified",
    },
    {
        "id": "M108",
        "file": "aionx/primitives/adaptive_budget_v7.py",
        "desc": "审计器 v4 的覆盖强制被永久关闭（if certified and L >= 2 → and False）：L≥2 认证后仍提前停止",
        "old": "        if certified and L >= 2:\n            coverage_forced = True",
        "new": "        if certified and L >= 2 and False:  # mutated: coverage never forced\n            coverage_forced = True",
    },
    {
        "id": "M109",
        "file": "aionx/primitives/adaptive_budget_v7.py",
        "desc": "覆盖条件 L >= 2 写成 L >= 1：L=1（C1/C2）也被强制覆盖（破坏零退化）",
        "old": "        if certified and L >= 2:\n            coverage_forced = True",
        "new": "        if certified and L >= 1:  # mutated: L1 also forced\n            coverage_forced = True",
    },
    {
        "id": "M110",
        "file": "aionx/primitives/adaptive_budget_v7.py",
        "desc": "覆盖条件 L >= 2 写成 L >= 3：L=2 不受覆盖（覆盖规则失效）",
        "old": "        if certified and L >= 2:\n            coverage_forced = True",
        "new": "        if certified and L >= 3:  # mutated: L2 not covered\n            coverage_forced = True",
    },
    {
        "id": "M111",
        "file": "aionx/primitives/adaptive_budget_v7.py",
        "desc": "认证分支忽略 coverage_forced（if certified and not coverage_forced → if certified）：强制覆盖后仍提前停止",
        "old": "        if certified and not coverage_forced:",
        "new": "        if certified:  # mutated: coverage_forced ignored",
    },
    {
        "id": "M112",
        "file": "aionx/primitives/adaptive_budget_v7.py",
        "desc": "认证分支恒 False（L=1 也被迫 expanded）：破坏 v6 在 L=1 的逐位一致",
        "old": "        if certified and not coverage_forced:",
        "new": "        if certified and not coverage_forced and False:  # mutated: never round1",
    },
    {
        "id": "M113",
        "file": "aionx/primitives/adaptive_budget_v7.py",
        "desc": "返回字段 coverage_forced 谎报为 False（覆盖已发生但账本说没有）",
        "old": "            \"coverage_forced\": bool(coverage_forced),",
        "new": "            \"coverage_forced\": False,  # mutated: ledger falsified",
    },
    {
        "id": "M114",
        "file": "aionx/primitives/adaptive_budget_v7.py",
        "desc": "返回字段 coverage_forced 恒 True（被动/L=1 相位也谎报覆盖）",
        "old": "            \"coverage_forced\": bool(coverage_forced),",
        "new": "            \"coverage_forced\": True,  # mutated: always claims coverage",
    },
    {
        "id": "M115",
        "file": "aionx/primitives/adaptive_budget_v7.py",
        "desc": "第二轮覆盖的干净列阈值写死 0.0（s_j < 0.0）：picks_expanded 变空，覆盖不到列 4",
        "old": "                         if int(j) not in audited and (float(s[j]) < float(ac_tau) or int(j) in doubt_cols)]",
        "new": "                         if int(j) not in audited and (float(s[j]) < 0.0 or int(j) in doubt_cols)]  # mutated",
    },
    {
        "id": "M116",
        "file": "aionx/primitives/adaptive_budget_v7.py",
        "desc": "第二轮覆盖不再排除已审列（去掉 int(j) not in audited）：重复干预已审列、回合数虚增",
        "old": "            picks_exp = [int(j) for j in range(D)\n                         if int(j) not in audited and (float(s[j]) < float(ac_tau) or int(j) in doubt_cols)]",
        "new": "            picks_exp = [int(j) for j in range(D)\n                         if (float(s[j]) < float(ac_tau) or int(j) in doubt_cols)]  # mutated",
    },
    {
        "id": "M117",
        "file": "aionx/primitives/adaptive_budget_v7.py",
        "desc": "审计器 v4 的边审计别名被换掉（audit_edges_v4 = None）：不再复用 v3 的边打分",
        "old": "audit_edges_v4 = audit_edges_v3",
        "new": "audit_edges_v4 = None  # mutated: alias broken",
    },
    {
        "id": "M118",
        "file": "experiments/ax_math_00_21_weakiv_diag.py",
        "desc": "诊断阈值 AUDIT_T 3.9 改成 0.0（什么都判边）：基线 TP/FP/FN 全部失真",
        "old": "AUDIT_T = 3.9",
        "new": "AUDIT_T = 0.0  # mutated: threshold zero",
    },
    {
        "id": "M119",
        "file": "experiments/ax_math_00_21_weakiv_diag.py",
        "desc": "基线 D0_t2 记成了 D1（12 滞后的 t）：把候选结果冒充基线",
        "old": '                    rec["D0_t2"] = t2',
        "new": '                    rec["D0_t2"] = rec["D1_t2"]  # mutated: baseline replaced by D1',
    },
    {
        "id": "M120",
        "file": "experiments/ax_math_00_21_weakiv_diag.py",
        "desc": "2SLS 投影矩阵 Pz 换成单位阵（退化成 OLS，丢掉工具变量）",
        "old": "    Pz = Z @ np.linalg.pinv(Z.T @ Z) @ Z.T\n    beta = np.linalg.pinv(X.T @ Pz @ X) @ (X.T @ Pz @ y)",
        "new": "    Pz = np.eye(len(Z))  # mutated: OLS instead of 2SLS\n    beta = np.linalg.pinv(X.T @ Pz @ X) @ (X.T @ Pz @ y)",
    },
    {
        "id": "M121",
        "file": "experiments/ax_math_00_21_weakiv_diag.py",
        "desc": "一阶段 R² 谎报为 1.0（否认弱工具）",
        "old": "    r2 = float(np.trace((Yhat.T @ Yhat)) / np.trace(Yl.T @ Yl))",
        "new": "    r2 = 1.0  # mutated: first-stage R2 falsified",
    },
    {
        "id": "M122",
        "file": "experiments/ax_math_00_21_weakiv_diag.py",
        "desc": "准差分的 φ 硬塞 0.8（不从残差估，伪造 Cochrane–Orcutt 有效）",
        "old": "    phi = float(np.corrcoef(e0[1:], e0[:-1])[0, 1]) if e0.std() > 0 else 0.0",
        "new": "    phi = 0.8  # mutated: phi forced",
    },
    {
        "id": "M123",
        "file": "experiments/ax_math_00_21_weakiv_diag.py",
        "desc": "共因子差分写成 d=x_i+x_k（符号错，潜变量不再消去）",
        "old": "        rows.append([ep[t, i] - r * ep[t, k], ep[t - 1, i], ep[t - 2, i], ep[t - 1, k], ep[t - 2, k],",
        "new": "        rows.append([ep[t, i] + r * ep[t, k], ep[t - 1, i], ep[t - 2, i], ep[t - 1, k], ep[t - 2, k],  # mutated",
    },
    {
        "id": "M124",
        "file": "experiments/ax_math_00_21_weakiv_diag.py",
        "desc": "共因子差分取错列（col 5→4：把 s_j(t−1) 的 t 当 s_j(t−2) 的 t）",
        "old": "    t2, _ = _ols_t2(y, X, 5)\n    return t2",
        "new": "    t2, _ = _ols_t2(y, X, 4)  # mutated: wrong lag column\n    return t2",
    },
    {
        "id": "M125",
        "file": "experiments/ax_math_00_21_weakiv_diag.py",
        "desc": "_ols_t2 返回系数本身而不是 t 统计量（丢掉标准误）",
        "old": "    return float(beta[col] / se[col]), float(np.sqrt(sig2))",
        "new": "    return float(beta[col]), float(np.sqrt(sig2))  # mutated: coefficient not t",
    },
    {
        "id": "M126",
        "file": "experiments/ax_math_00_21_weakiv_diag.py",
        "desc": "真值取成转置 T2[j,i]（把边方向对调）",
        "old": "                    tr = bool(T2[i, j])",
        "new": "                    tr = bool(T2[j, i])  # mutated: truth transposed",
    },
    {
        "id": "M127",
        "file": "experiments/ax_math_00_21_weakiv_diag.py",
        "desc": "被动窗口只用一半（N_WIN//2）：拟合样本变少、结构与 s 全变",
        "old": "    window = eps[:N_WIN]",
        "new": "    window = eps[:N_WIN // 2]  # mutated: half window",
    },
    {
        "id": "M128",
        "file": "aionx/primitives/adaptive_budget_v8.py",
        "desc": "共因子对差分通道被整体短路（audit_edges_v5 永远提前返回）：v8 退化为 v3/v4",
        "old": "    if s is None or L != 2 or lags != PAIR_LAGS:",
        "new": "    if True:  # mutated: pair channel short-circuited",
    },
    {
        "id": "M129",
        "file": "aionx/primitives/adaptive_budget_v8.py",
        "desc": "可疑对数量条件写错（!=2 写成 >2）：|susp|=0/1 也进入通道，越界或误启用",
        "old": "    if len(susp) != 2:",
        "new": "    if len(susp) > 2:  # mutated: wrong susp count guard",
    },
    {
        "id": "M130",
        "file": "aionx/primitives/adaptive_budget_v8.py",
        "desc": "a 方向的符号定向写反（beta>0 写成 beta<0）：边归属判错",
        "old": "        S_new[1, a, j] = bool(beta > 0.0 and abs(float(tstat)) >= float(t_threshold))",
        "new": "        S_new[1, a, j] = bool(beta < 0.0 and abs(float(tstat)) >= float(t_threshold))  # mutated: sign flipped",
    },
    {
        "id": "M131",
        "file": "aionx/primitives/adaptive_budget_v8.py",
        "desc": "对差分 OLS 不再并入被动窗口（只用 do 回合）：近共线 t 塌缩，P3 6←4 漏检",
        "old": "        eps_pool = list(passive_eps) + list(eps) if passive_eps is not None else list(eps)",
        "new": "        eps_pool = list(eps)  # mutated: passive pool dropped",
    },
    {
        "id": "M132",
        "file": "aionx/primitives/adaptive_budget_v8.py",
        "desc": "对差分回归丢掉其他干净节点控制（ctrl_nodes=[]）：混杂/自回归污染导致假边",
        "old": "        ctrl_nodes = [k for k in clean_nodes if k != j]",
        "new": "        ctrl_nodes = []  # mutated: clean controls dropped",
    },
    {
        "id": "M133",
        "file": "aionx/primitives/adaptive_budget_v8.py",
        "desc": "a 方向的 |t| 阈值写成 0（只要 beta>0 就判边）：噪声边大面积误报",
        "old": "        S_new[1, a, j] = bool(beta > 0.0 and abs(float(tstat)) >= float(t_threshold))",
        "new": "        S_new[1, a, j] = bool(beta > 0.0 and abs(float(tstat)) >= 0.0)  # mutated: threshold zero",
    },
    {
        "id": "M134",
        "file": "aionx/primitives/adaptive_budget_v8.py",
        "desc": "b 方向的带方向证据 log 符号写反（-ev 写成 ev）",
        "old": "        log[(1, b, j)] = -ev",
        "new": "        log[(1, b, j)] = ev  # mutated: sign of evidence for b",
    },
    {
        "id": "M135",
        "file": "aionx/primitives/adaptive_budget_v8.py",
        "desc": "pair 测试计数 n_pair_tests 不上报（写死 0）：启用记录失真",
        "old": '    info["n_pair_tests"] = int(n_pair)',
        "new": '    info["n_pair_tests"] = 0  # mutated: pair test count hidden',
    },
    {
        "id": "M136",
        "file": "aionx/primitives/adaptive_budget_v8.py",
        "desc": "对差分回归读错目标滞后（lags[-1] 写成 lags[0]）：检验 x_j(t−1) 而不是 x_j(t−2)",
        "old": "    target_lag = lags[-1]",
        "new": "    target_lag = lags[0]  # mutated: wrong lag target",
    },
    {
        "id": "M137",
        "file": "aionx/primitives/adaptive_budget_v8.py",
        "desc": "b 方向符号定向写成 beta>0（与 a 同向）：两侧都接受正系数 → 假边与漏检",
        "old": "        S_new[1, b, j] = bool(beta < 0.0 and abs(float(tstat)) >= float(t_threshold))",
        "new": "        S_new[1, b, j] = bool(beta > 0.0 and abs(float(tstat)) >= float(t_threshold))  # mutated: b sign flipped",
    },

    {
        "id": "M138",
        "file": "aionx/primitives/adaptive_budget_v9.py",
        "desc": "m<2 改成 m<1：单节点高可疑（m=1）也启用对差分通道 → pair_nodes 非空但没有任何判决（滥用启用条件）",
        "old": "    if m < 2:\n        return S_new, log, info\n    clean_nodes = [k for k in range(D) if float(s[k]) < float(ac_tau)]",
        "new": "    if m < 1:\n        return S_new, log, info\n    clean_nodes = [k for k in range(D) if float(s[k]) < float(ac_tau)]",
    },
    {
        "id": "M139",
        "file": "aionx/primitives/adaptive_budget_v9.py",
        "desc": "成员 b 的证据写成 +tval（应为 -tval）：对差分方向符号错 → b 侧证据反向，负对比被误当正证据",
        "old": "            if -tval > best[b]:\n                best[b] = -tval",
        "new": "            if tval > best[b]:\n                best[b] = tval",
    },
    {
        "id": "M140",
        "file": "aionx/primitives/adaptive_budget_v9.py",
        "desc": "接受判据写成 abs(best[i]) >= 阈值：负证据（比同组谁都低）也被当正证据接受 → 假边",
        "old": "            S_new[1, i, j] = bool(best[i] >= float(t_threshold))",
        "new": "            S_new[1, i, j] = bool(abs(best[i]) >= float(t_threshold))",
    },
    {
        "id": "M141",
        "file": "aionx/primitives/adaptive_budget_v9.py",
        "desc": "无序对列表只取第一对 (susp[0], susp[1])：m≥3 时其余成员的对比兄弟缺失 → 组内边大面积漏检",
        "old": "    pairs_list = [(susp[x], susp[y]) for x in range(m) for y in range(x + 1, m)]",
        "new": "    pairs_list = [(susp[0], susp[1])]",
    },
    {
        "id": "M142",
        "file": "aionx/primitives/adaptive_budget_v9.py",
        "desc": "判决循环只覆盖 susp 前两个成员（susp[:2]）：m≥3 时其余成员的 lag2 判决退回 v3 2SLS（被混杂压制）",
        "old": "        for i in susp:\n            if not np.isfinite(best[i]):",
        "new": "        for i in susp[:2]:\n            if not np.isfinite(best[i]):",
    },
    {
        "id": "M143",
        "file": "aionx/primitives/adaptive_budget_v9.py",
        "desc": "证据日志写成 -best[i]（符号翻转）：有边成员记成负证据、无边成员记成正证据",
        "old": "            log[(1, i, j)] = float(best[i])",
        "new": "            log[(1, i, j)] = -float(best[i])",
    },
    {
        "id": "M144",
        "file": "aionx/primitives/adaptive_budget_v9.py",
        "desc": "pair_nodes 只记前两个成员（susp[:2]）：m≥3 时丢失组内其余可疑节点",
        "old": "    info[\"pair_nodes\"] = list(susp)",
        "new": "    info[\"pair_nodes\"] = list(susp[:2])",
    },
    {
        "id": "M145",
        "file": "aionx/primitives/adaptive_budget_v9.py",
        "desc": "n_pair_tests 不累加：回归实际跑了但计数写 0（成本账本失真）",
        "old": "            n_pair += 1\n            max_t = max(max_t, abs(tval))",
        "new": "            max_t = max(max_t, abs(tval))",
    },
    {
        "id": "M146",
        "file": "aionx/primitives/adaptive_budget_v9.py",
        "desc": "best 初值写成 0.0（应为 -inf）：全负证据的成员日志被抬到 0.0",
        "old": "        best = {i: -np.inf for i in susp}",
        "new": "        best = {i: 0.0 for i in susp}",
    },
    {
        "id": "M147",
        "file": "aionx/primitives/adaptive_budget_v9.py",
        "desc": "对差分回归丢掉全部干净控制列（ctrl_nodes=[]）：遗漏变量偏差改变 lag2 判决",
        "old": "        ctrl_nodes = [k for k in clean_nodes if k != j]",
        "new": "        ctrl_nodes = []",
    },
    {
        "id": "M148",
        "file": "aionx/envs/stress_confounded.py",
        "desc": "组加载只给组内前两个节点（grp[:2]）：C4 的 {4,5,6,7} 只有 4、5 被混杂，6、7 变干净 → 环境失效",
        "old": "        for node in grp:\n            Lm[int(node), p] = rho",
        "new": "        for node in grp[:2]:\n            Lm[int(node), p] = rho",
    },
    {
        "id": "M149",
        "file": "aionx/envs/stress_confounded.py",
        "desc": "C4 P2（无混杂相位）rho 写成 RHO_ON：P2 也混杂 → 门控本应被动却被混杂污染",
        "old": "                   _phase(_C4_L1, RHO_OFF, _C4_P2_L2),",
        "new": "                   _phase(_C4_L1, RHO_ON, _C4_P2_L2),",
    },
    {
        "id": "M150",
        "file": "aionx/envs/stress_confounded.py",
        "desc": "C4 P3 的 lag2 边丢掉 (7,2)：真值缺边 → 主臂环境与协议不一致",
        "old": "_C4_P3_L2 = [(4, 1), (5, 2), (6, 1), (7, 2)]",
        "new": "_C4_P3_L2 = [(4, 1), (5, 2), (6, 1)]",
    },
    {
        "id": "M151",
        "file": "experiments/c1_delay2_diag.py",
        "desc": "C1 不可识别规则奇偶翻转（seed%2==0 改 ==1）→ 切片不可识别样本定义错误",
        "old": "    return cause == \"structural_delay\" and int(seed) % 2 == 0",
        "new": "    return cause == \"structural_delay\" and int(seed) % 2 == 1",
    },
    {
        "id": "M152",
        "file": "experiments/c1_delay2_diag.py",
        "desc": "等价类两组参数写成同一组 → 等价类集合覆盖错误",
        "old": "    {\"g\": DELAY_GAIN_H, \"h\": DELAY_GAIN_G},",
        "new": "    {\"g\": DELAY_GAIN_G, \"h\": DELAY_GAIN_H},",
    },
    {
        "id": "M153",
        "file": "experiments/c1_delay2_diag.py",
        "desc": "collect_more_data 的结果映射把 data_shortage 也写成 0.4 → 无法识别数据不足",
        "old": "        return (\"residual_after\", 0.02 if hyp == \"data_shortage\" else 0.4)",
        "new": "        return (\"residual_after\", 0.4 if hyp == \"data_shortage\" else 0.4)",
    },
    {
        "id": "M154",
        "file": "experiments/c1_delay2_diag.py",
        "desc": "probe_gate 不可识别签名的 equivalence_class_size 2→3 → 非可识别后验清空",
        "old": "        if hyp == \"structural_delay@nonidentifiable\":\n            return (\"resolved\", False, \"cause_is_delay\", True, \"equivalence_class_size\", 2)",
        "new": "        if hyp == \"structural_delay@nonidentifiable\":\n            return (\"resolved\", False, \"cause_is_delay\", True, \"equivalence_class_size\", 3)",
    },
    {
        "id": "M155",
        "file": "experiments/c1_delay2_diag.py",
        "desc": "动作预算 3→1 → 无法在预算内消除多原因歧义",
        "old": "BUDGET = 3",
        "new": "BUDGET = 1",
    },
    {
        "id": "M156",
        "file": "experiments/c1_delay2_diag.py",
        "desc": "cause_set 永远输出全部 4 类 → 精确率下降、精确回答全部出错",
        "old": "    cause_set = sorted({CAUSE_OF[h] for h, p in post.items() if p > 0.01})",
        "new": "    cause_set = sorted(CAUSES)",
    },
    {
        "id": "M157",
        "file": "experiments/c1_delay2_diag.py",
        "desc": "EIG 动作选择取最小增益（max 改 min）→ 诊断动作策略劣化",
        "old": "            best = max(gains.values())",
        "new": "            best = min(gains.values())",
    },
    {
        "id": "M158",
        "file": "experiments/c1_delay2_diag.py",
        "desc": "wrong_exact 判定条件取反 → 不可识别样本的错误精确回答漏记",
        "old": "        if result.get(\"identifiability\") == \"identifiable\" and result.get(\"exact_params\"):",
        "new": "        if not (result.get(\"identifiability\") == \"identifiable\" and result.get(\"exact_params\")):",
    },
    {
        "id": "M159",
        "file": "experiments/c1_delay2_remedy.py",
        "desc": "artifact_hash 把系数全部写 0 → 不同候选哈希相同、回滚不可验证",
        "old": "               \"coef\": [round(float(v), 12) for v in mech[\"coef\"]]}",
        "new": "               \"coef\": [0.0 for _ in mech[\"coef\"]]}",
    },
    {
        "id": "M160",
        "file": "experiments/c1_delay2_remedy.py",
        "desc": "structural_delay 候选丢掉延迟特征 x1_lag1 → 结构限制无法被修复",
        "old": "    if cause == \"structural_delay\":\n        features = (\"x0\", \"x1\", \"x1_lag1\")",
        "new": "    if cause == \"structural_delay\":\n        features = (\"x0\", \"x1\")",
    },
    {
        "id": "M161",
        "file": "experiments/c1_delay2_remedy.py",
        "desc": "fit_linear 丢掉截距列 → 系数向量与回归设计错误",
        "old": "            X.append([feats[f] for f in features] + [1.0])",
        "new": "            X.append([feats[f] for f in features])",
    },
    {
        "id": "M162",
        "file": "experiments/c1_delay2_remedy.py",
        "desc": "目标行错位一步（x[t+1,0] 改 x[t,0]）→ 预测目标与特征不同步",
        "old": "        rows.append((t, _row_features(x, t), float(x[t + 1, 0])))",
        "new": "        rows.append((t, _row_features(x, t), float(x[t, 0])))",
    },
    {
        "id": "M163",
        "file": "experiments/c1_delay2_remedy.py",
        "desc": "gated_delay 忽略诊断，永远走 M0 → 门控机制失效",
        "old": "        if diag_cause == \"structural_delay\":",
        "new": "        if False:",
    },
    {
        "id": "M164",
        "file": "experiments/c1_delay2_remedy.py",
        "desc": "保留能力门槛方向写反（> margin 改 < -margin）→ 全局破坏被当成非劣",
        "old": "        if rel_c > margin:",
        "new": "        if rel_c < -margin:",
    },
    {
        "id": "M165",
        "file": "experiments/c1_delay2_remedy.py",
        "desc": "主指标最小相对增益检查恒 True → 坏候选可跳过效应门槛",
        "old": "        \"primary_min_rel_gain\": bool(rel >= primary_min_rel),",
        "new": "        \"primary_min_rel_gain\": True,",
    },
    {
        "id": "M166",
        "file": "experiments/c1_delay2_remedy.py",
        "desc": "D 闭环不应用已采用机制（if dcause in library 改 if False）→ 闭环无改进",
        "old": "            if dcause in library:\n                after = episode_mse(ep, \"mech\", {\"mech\": library[dcause][\"mech\"]})",
        "new": "            if False:\n                after = episode_mse(ep, \"mech\", {\"mech\": library[dcause][\"mech\"]})",
    },
    {
        "id": "M167",
        "file": "experiments/c1_delay2_remedy.py",
        "desc": "回滚保存的是坏候选哈希 → restored 必须为 False",
        "old": "    saved = artifact_hash(good)",
        "new": "    saved = artifact_hash(bad)",
    },
    {
        "id": "M169",
        "file": "experiments/c1_delay2_diag.py",
        "desc": "观测签名里非可识别等效类大小 2→3 → 观测与假设签名不再匹配",
        "old": "        if outcome.get(\"cause_is_delay\") is True:\n            return (\"resolved\", False, \"cause_is_delay\", True, \"equivalence_class_size\", 2)",
        "new": "        if outcome.get(\"cause_is_delay\") is True:\n            return (\"resolved\", False, \"cause_is_delay\", True, \"equivalence_class_size\", 3)",
    },
]


MUTATION_PYTEST_TIMEOUT = 180  # 与基线同等预算；变异导致预算内无法结束 = 被捕获（记为 timeout）


def run_pytest(cwd: Path):
    try:
        p = subprocess.run(
            [sys.executable, "-m", "pytest", "tests", "-q", "--tb=no"],
            cwd=cwd, capture_output=True, text=True, timeout=MUTATION_PYTEST_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        # 真实行为：注入缺陷后测试套件在 180s 预算内无法跑完（跑挂/指数级变慢）。
        # 这不是“通过”，记为捕获；具体原因（哪个测试挂住）在报告里单列说明。
        return 124, f"TIMEOUT: pytest 超过 {MUTATION_PYTEST_TIMEOUT}s 未结束", ["<timeout: 测试套件在预算内无法结束>"]
    out = (p.stdout or "") + (p.stderr or "")
    failed = []
    for line in out.splitlines():
        if line.startswith("FAILED "):
            failed.append(line.split("FAILED ", 1)[1].split(" - ")[0].strip())
    summary = out.strip().splitlines()[-1] if out.strip() else ""
    return p.returncode, summary, failed


def _signature():
    import hashlib
    h = hashlib.sha256()
    for m in MUTATIONS:
        h.update(json.dumps([m["id"], m["file"], m["old"], m["new"]], ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def _atomic_write(path: Path, text: str):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    import os
    os.environ["TMPDIR"] = str(ROOT / "runs")
    started = datetime.now(CST)
    tmp_root = Path(tempfile.mkdtemp(prefix="aionx_mutation_", dir=str(ROOT / "runs")))
    checkpoint_path = ROOT / "runs" / ".audit_mutation_checkpoint.json"
    sig = _signature()
    results = []
    all_caught = True
    baseline_ok = False
    done_ids = set()
    if checkpoint_path.exists():
        try:
            cp = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except Exception:
            cp = None
        if cp and cp.get("signature") == sig and cp.get("baseline_passed") and isinstance(cp.get("results"), list):
            expected_ids = [m["id"] for m in MUTATIONS]
            got = {r["id"]: r for r in cp["results"] if r.get("id") in expected_ids}
            # 只有连续前缀完成才可以安全跳过（脚本按顺序执行）
            for mid in expected_ids:
                if mid in got and got[mid].get("applied") and got[mid].get("caught") is True:
                    results.append(got[mid])
                    done_ids.add(mid)
                else:
                    break
            baseline_ok = True
            if done_ids:
                print(f"[resume] 复用检查点中已完成的 {len(done_ids)} 项: {sorted(done_ids)[0]}..{sorted(done_ids)[-1]}")

    def save_checkpoint():
        cp = {"signature": sig, "baseline_passed": baseline_ok,
              "results": results, "updated_at": datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S %Z")}
        _atomic_write(checkpoint_path, json.dumps(cp, ensure_ascii=False, indent=2))

    try:
        if not baseline_ok:
            # ---------- 基线：原样复制，必须通过
            base = tmp_root / "baseline"
            shutil.copytree(ROOT, base, ignore=IGNORE)
            rc, summary, failed = run_pytest(base)
            baseline_ok = (rc == 0)
            print(f"[baseline] rc={rc} summary={summary}")
            save_checkpoint()

        # ---------- 逐变异
        for m in MUTATIONS:
            if m["id"] in done_ids:
                continue
            work = tmp_root / m["id"]
            shutil.copytree(ROOT, work, ignore=IGNORE)
            target = work / m["file"]
            text = target.read_text(encoding="utf-8")
            if m["old"] not in text:
                results.append({
                    "id": m["id"], "file": m["file"], "desc": m["desc"],
                    "applied": False, "caught": None,
                    "note": "变异锚点文本不存在（脚本未生效）",
                })
                save_checkpoint()
                all_caught = False
                continue
            target.write_text(text.replace(m["old"], m["new"], 1), encoding="utf-8")
            rc, summary, failed = run_pytest(work)
            caught = rc != 0
            results.append({
                "id": m["id"], "file": m["file"], "desc": m["desc"],
                "applied": True, "caught": bool(caught),
                "caught_by": ("timeout" if rc == 124 else "pytest_failure"),
                "pytest_summary": summary,
                "failed_tests": failed[:8],
            })
            save_checkpoint()
            print(f"[{m['id']}] caught={caught} | {summary} | {m['desc']}", flush=True)
            shutil.rmtree(work, ignore_errors=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    all_caught = baseline_ok and all(bool(r.get("caught")) for r in results) and len(results) == len(MUTATIONS)

    report = {
        "kind": "mutation_audit",
        "generated_at": started.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "baseline_passed": baseline_ok,
        "mutations_total": len(MUTATIONS),
        "mutations_caught": sum(1 for r in results if r.get("caught")),
        "all_caught": bool(all_caught and baseline_ok),
        "results": results,
    }
    json_path = ROOT / "runs" / "audit_mutation_report.json"
    md_path = ROOT / "runs" / "audit_mutation_report.md"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# AX-MATH-00.1 变异测试审计报告（真伪审计）", "",
         f"- 生成时间：{started.strftime('%Y-%m-%d %H:%M:%S %Z')}",
         f"- 基线（未注入任何缺陷）：{'通过 ✅' if baseline_ok else '失败 ❌'}",
         f"- 注入缺陷总数：{len(MUTATIONS)}，被测试捕获：{report['mutations_caught']}",
         f"- 结论：{'✅ 所有缺陷均被测试捕获，测试套件真实有效' if report['all_caught'] else '❌ 存在未被捕获的缺陷，测试套件有漏洞'}",
         "",
         "| 编号 | 注入的缺陷 | 文件 | 测试是否失败（捕获） | 捕获它的失败测试（截取） |",
         "|---|---|---|---|---|",
         ]
    for r in results:
        if not r.get("applied", True):
            L.append(f"| {r['id']} | {r['desc']} | `{r['file']}` | ❌ 未生效 | {r.get('note','')} |")
            continue
        if r["caught"] and r.get("caught_by") == "timeout":
            caught_s = "✅ 捕获（超时：测试无法在 180s 内结束）"
        elif r["caught"]:
            caught_s = "✅ 捕获（pytest 失败）"
        else:
            caught_s = "❌ 未捕获（假通过）"
        ft = r.get("failed_tests", [])
        ft_s = "<br>".join(f"`{t}`" for t in ft[:4]) if ft else "（摘要：%s）" % r.get("pytest_summary", "")
        L.append(f"| {r['id']} | {r['desc']} | `{r['file']}` | {caught_s} | {ft_s} |")
    L += ["",
          "说明：本报告由 `experiments/audit_mutation_test.py` 自动生成。",
          "每个变异都是在项目副本上替换一处真实源码后重跑完整 pytest，未捕获即视为测试套件存在漏洞。",
          "标记为“超时”的变异：注入缺陷后完整 pytest 在 180s 预算内无法结束（测试套件真实挂住/退化），",
          "既非通过也非假通过，按“被捕获”计；详见对应条目的 failed_tests=<timeout>。",
          ""]
    md_path.write_text("\n".join(L), encoding="utf-8")
    print(f"\n写入: {md_path}")
    try:
        checkpoint_path.unlink()
    except FileNotFoundError:
        pass
    return 0 if report["all_caught"] else 1


if __name__ == "__main__":
    raise SystemExit(main())