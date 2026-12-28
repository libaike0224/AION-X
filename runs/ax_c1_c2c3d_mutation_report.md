# C1-DELAY-2/C2/C3/D 新代码变异审计

- baseline_ok: True
- caught: 18/18
- all_caught: True

| ID | 文件 | 说明 | 捕获 | 捕获测试 |
|---|---|---|---|---|
| M151 | experiments/c1_delay2_diag.py | C1 不可识别规则奇偶翻转（seed%2==0 改 ==1）→ 切片不可识别样本定义错误 | YES | tests/unit/test_c1_delay2_eval.py::test_nonidentifiable_rule_frozen, tests/unit/test_c1_delay2_eval.py::test_agent_handles_nonidentifiable_as_equivalence_class, tests/unit/test_c1_delay2_eval.py::test_agent_outputs_exact_gate_when_identifiable |
| M152 | experiments/c1_delay2_diag.py | 等价类两组参数写成同一组 → 等价类集合覆盖错误 | YES | tests/unit/test_c1_delay2_eval.py::test_equivalence_class_contents_exact |
| M153 | experiments/c1_delay2_diag.py | collect_more_data 的结果映射把 data_shortage 也写成 0.4 → 无法识别数据不足 | YES | tests/unit/test_c1_delay2_eval.py::test_action_signatures_match_the_declared_world_semantics |
| M154 | experiments/c1_delay2_diag.py | probe_gate 不可识别签名的 equivalence_class_size 2→3 → 非可识别后验清空 | YES | tests/unit/test_c1_delay2_eval.py::test_agent_identifies_all_causes_on_validation, tests/unit/test_c1_delay2_eval.py::test_agent_handles_nonidentifiable_as_equivalence_class, tests/unit/test_c1_delay2_eval.py::test_equivalence_class_contents_exact |
| M155 | experiments/c1_delay2_diag.py | 动作预算 3→1 → 无法在预算内消除多原因歧义 | YES | tests/unit/test_c1_delay2_eval.py::test_agent_identifies_all_causes_on_validation, tests/unit/test_c1_delay2_remedy.py::test_d_loop_adopts_all_four_scoped_remedies |
| M156 | experiments/c1_delay2_diag.py | cause_set 永远输出全部 4 类 → 精确率下降、精确回答全部出错 | YES | tests/unit/test_c1_delay2_eval.py::test_agent_identifies_all_causes_on_validation, tests/unit/test_c1_delay2_remedy.py::test_gate_adopted_global_rejected_bad_rejected, tests/unit/test_c1_delay2_remedy.py::test_d_loop_adopts_all_four_scoped_remedies |
| M157 | experiments/c1_delay2_diag.py | EIG 动作选择取最小增益（max 改 min）→ 诊断动作策略劣化 | YES | tests/unit/test_c1_delay2_eval.py::test_agent_identifies_all_causes_on_validation, tests/unit/test_c1_delay2_eval.py::test_agent_handles_nonidentifiable_as_equivalence_class, tests/unit/test_c1_delay2_eval.py::test_agent_outputs_exact_gate_when_identifiable |
| M158 | experiments/c1_delay2_diag.py | wrong_exact 判定条件取反 → 不可识别样本的错误精确回答漏记 | YES | tests/unit/test_c1_delay2_eval.py::test_score_marks_wrong_exact_on_nonidentifiable |
| M159 | experiments/c1_delay2_remedy.py | artifact_hash 把系数全部写 0 → 不同候选哈希相同、回滚不可验证 | YES | tests/unit/test_c1_delay2_remedy.py::test_artifact_hash_depends_on_coefficients_not_only_features |
| M160 | experiments/c1_delay2_remedy.py | structural_delay 候选丢掉延迟特征 x1_lag1 → 结构限制无法被修复 | YES | tests/unit/test_c1_delay2_remedy.py::test_delay_candidate_recovers_exact_coefficients, tests/unit/test_c1_delay2_remedy.py::test_c2_candidate_near_zero_error_on_validation |
| M161 | experiments/c1_delay2_remedy.py | fit_linear 丢掉截距列 → 系数向量与回归设计错误 | YES | tests/unit/test_c1_delay2_remedy.py::test_c2_candidate_near_zero_error_on_validation, tests/unit/test_c1_delay2_remedy.py::test_c2_evaluation_validation_has_strong_reduction, tests/unit/test_c1_delay2_remedy.py::test_gate_adopted_global_rejected_bad_rejected |
| M162 | experiments/c1_delay2_remedy.py | 目标行错位一步（x[t+1,0] 改 x[t,0]）→ 预测目标与特征不同步 | YES | tests/unit/test_c1_delay2_remedy.py::test_delay_candidate_recovers_exact_coefficients, tests/unit/test_c1_delay2_remedy.py::test_gate_adopted_global_rejected_bad_rejected, tests/unit/test_c1_delay2_remedy.py::test_sealed_check_flags_bad_candidate |
| M163 | experiments/c1_delay2_remedy.py | gated_delay 忽略诊断，永远走 M0 → 门控机制失效 | YES | tests/unit/test_c1_delay2_remedy.py::test_gate_adopted_global_rejected_bad_rejected |
| M164 | experiments/c1_delay2_remedy.py | 保留能力门槛方向写反（> margin 改 < -margin）→ 全局破坏被当成非劣 | YES | tests/unit/test_c1_delay2_remedy.py::test_gate_adopted_global_rejected_bad_rejected |
| M165 | experiments/c1_delay2_remedy.py | 主指标最小相对增益检查恒 True → 坏候选可跳过效应门槛 | YES | tests/unit/test_c1_delay2_remedy.py::test_gate_adopted_global_rejected_bad_rejected |
| M166 | experiments/c1_delay2_remedy.py | D 闭环不应用已采用机制（if dcause in library 改 if False）→ 闭环无改进 | YES | tests/unit/test_c1_delay2_remedy.py::test_d_loop_adopts_all_four_scoped_remedies |
| M167 | experiments/c1_delay2_remedy.py | 回滚保存的是坏候选哈希 → restored 必须为 False | YES | tests/unit/test_c1_delay2_remedy.py::test_rollback_drill_restores_hash |
| M169 | experiments/c1_delay2_diag.py | 观测签名里非可识别等效类大小 2→3 → 观测与假设签名不再匹配 | YES | tests/unit/test_c1_delay2_eval.py::test_agent_identifies_all_causes_on_validation, tests/unit/test_c1_delay2_eval.py::test_agent_handles_nonidentifiable_as_equivalence_class, tests/unit/test_c1_delay2_eval.py::test_equivalence_class_contents_exact |
