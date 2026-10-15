# QA 自动校验报告（C-Auto）

> 由 qa_verify_oracle.py 自动生成

## 总览

| 状态 | 数量 |
|------|------|
| PASS | 14 |
| FAIL | 0 |
| SKIP | 9 |

## 逐项结果

| 检查项 | 状态 | 说明 |
|--------|------|------|
| Q1_product_support | SKIP |  |
| Q2_trace_coverage | PASS |  |
| Q3_output_indexes | PASS | 不一致: 0/31 |
| Q4_yaml_domain | PASS |  |
| Q5_existence | SKIP |  |
| Q6_param_value_domain | PASS |  |
| Q7_et_completeness | SKIP |  |
| Q7b_et_completeness_enhanced | SKIP |  |
| Q8_et_var_exist | SKIP |  |
| Q9_bd_boundary | SKIP |  |
| Q9b_bd_boundary_yaml | PASS |  |
| Q10_ex_validity | PASS |  |
| Q11_ex_expected_error | PASS |  |
| Q12_scenario_id_format | PASS |  |
| Q13_et_case_coverage | SKIP |  |
| Q14_bd_case_coverage | PASS | 5 条记录 |
| Q15_ex_case_coverage | PASS | 2 条记录 |
| Q16_rn_ex_coverage | SKIP |  |
| Q17_locked_consistency | PASS |  |
| Q18_et_constraint | SKIP |  |
| Q13b_et_e2e | PASS |  |
| Q14b_bd_e2e | PASS | 5 条记录 |
| Q15b_ex_e2e | PASS | 2 条记录 |

## 详细结果

### Q1_product_support

*跳过（缺少必要输入）*

### Q2_trace_coverage


### Q3_output_indexes

**total:** 31
**mismatches:** 0
**samples:** `[]`

### Q4_yaml_domain


### Q5_existence

*跳过（缺少必要输入）*

### Q6_param_value_domain


### Q7_et_completeness

*跳过（缺少必要输入）*

### Q7b_et_completeness_enhanced

*跳过（缺少必要输入）*

### Q8_et_var_exist

*跳过（缺少必要输入）*

### Q9_bd_boundary

*跳过（缺少必要输入）*

### Q9b_bd_boundary_yaml


### Q10_ex_validity


### Q11_ex_expected_error


### Q12_scenario_id_format


### Q13_et_case_coverage

*跳过（缺少必要输入）*

### Q14_bd_case_coverage

- {'sid': 'BD-S1', 'found': True, 'cells': ['BD-S1', '_rank.value_range=[2,2]', '01 rank 下界', '2 维输入']}
- {'sid': 'BD-S2', 'found': True, 'cells': ['BD-S2', '_rank.value_range=[8,8]', '01 rank 上界', '8 维输入']}
- {'sid': 'BD-S3', 'found': True, 'cells': ['BD-S3', '_seq_mode.value=0', '01 R2 seq_dim=0 下界', 'seq 首轴']}
- {'sid': 'BD-S4', 'found': True, 'cells': ['BD-S4', '_batch_mode.value=0', '01 batch_dim 默认值 0', 'batch 默认轴']}
- {'sid': 'BD-S5', 'found': True, 'cells': ['BD-S5', '_batch_len.value_range=[1,1]', '01 R3 batch 长度下界', '单批次']}

### Q15_ex_case_coverage

- {'sid': 'EX-S1', 'found': True, 'cells': ['EX-S1', '_et_mode.value=8', 'ACL_ERROR_INVALID_PARAM', 'seq_lengths 值超出 [0, seq维长度]']}
- {'sid': 'EX-S2', 'found': True, 'cells': ['EX-S2', '_et_mode.value=9', 'ACL_ERROR_INVALID_PARAM', 'seq_lengths 长度与 batch 维长度不匹配']}

### Q16_rn_ex_coverage

*跳过（缺少必要输入）*

### Q17_locked_consistency


### Q18_et_constraint

*跳过（缺少必要输入）*

### Q13b_et_e2e


### Q14b_bd_e2e

- {'sid': 'BD-S1', 'found': True}
- {'sid': 'BD-S2', 'found': True}
- {'sid': 'BD-S3', 'found': True}
- {'sid': 'BD-S4', 'found': True}
- {'sid': 'BD-S5', 'found': True}

### Q15b_ex_e2e

- {'sid': 'EX-S1', 'found': True}
- {'sid': 'EX-S2', 'found': True}
