# QA 自动校验报告（C-Auto）

> 由 qa_verify_oracle.py 自动生成

## 总览

| 状态 | 数量 |
|------|------|
| PASS | 18 |
| FAIL | 0 |
| SKIP | 14 |

## 逐项结果

| 检查项 | 状态 | 说明 |
|--------|------|------|
| Q1_product_support | SKIP |  |
| Q2_trace_coverage | PASS | 1 条记录 |
| Q3_output_indexes | PASS | 不一致: 0/42 |
| Q4_yaml_domain | PASS |  |
| Q5_existence | SKIP |  |
| Q6_param_value_domain | SKIP |  |
| Q7_param_coverage | PASS | 全部必选入参已覆盖 |
| Q7_et_completeness | SKIP |  |
| Q7b_et_completeness_enhanced | PASS |  |
| Q8_et_var_exist | SKIP |  |
| Q9_bd_boundary | PASS |  |
| Q9b_bd_boundary_yaml | PASS |  |
| Q10_ex_validity | PASS |  |
| Q11_ex_expected_error | PASS |  |
| Q12_scenario_id_format | PASS |  |
| Q13_et_case_coverage | SKIP |  |
| Q14_bd_case_coverage | PASS | 5 条记录 |
| Q15_ex_case_coverage | SKIP |  |
| Q16_rn_ex_coverage | SKIP |  |
| Q17_locked_consistency | PASS |  |
| Q18_et_constraint | SKIP |  |
| Q20_output_shape_fidelity | SKIP |  |
| Q21_scalar_infnan | SKIP |  |
| Q13b_et_e2e | PASS |  |
| Q14b_bd_e2e | PASS | 5 条记录 |
| Q15b_ex_e2e | PASS | 8 条记录 |
| Q1_product_support_L1 | SKIP |  |
| Q2_trace_coverage_L1 | PASS | 1 条记录 |
| Q3_output_indexes_L1 | PASS | 不一致: 0/549 |
| Q5_existence_L1 | SKIP |  |
| Q6_param_value_domain_L1 | SKIP |  |
| Q7_param_coverage_L1 | PASS | 全部必选入参已覆盖 |

## 详细结果

### Q1_product_support

*跳过（缺少必要输入）*

### Q2_trace_coverage

- {'param': 'alpha', 'unique': 37, 'total': 42, 'is_scalar': True, 'type': 'scalar', 'min': -3.4028235e+38, 'max': 2147483647}

### Q3_output_indexes

**total:** 42
**mismatches:** 0
**samples:** `[]`

### Q4_yaml_domain


### Q5_existence

*跳过（缺少必要输入）*

### Q6_param_value_domain

*跳过（缺少必要输入）*

### Q7_param_coverage

**missing:** `[]`
**optional_absent:** `[]`
**coverage:** `{'alpha': '100%(42/42)'}`

### Q7_et_completeness

*跳过（缺少必要输入）*

### Q7b_et_completeness_enhanced


### Q8_et_var_exist

*跳过（缺少必要输入）*

### Q9_bd_boundary


### Q9b_bd_boundary_yaml


### Q10_ex_validity


### Q11_ex_expected_error


### Q12_scenario_id_format


### Q13_et_case_coverage

*跳过（缺少必要输入）*

### Q14_bd_case_coverage

- {'sid': 'BD-S1', 'found': True, 'cells': ['BD-S1', 'x1.length=1, x1.dimensions=2', 'R9（个数下界 1）', 'TensorList 列表长度下界（单成员列表）']}
- {'sid': 'BD-S2', 'found': True, 'cells': ['BD-S2', 'x1.length=256, x1.dimensions=0', 'R9（950 段个数上限 256）', 'TensorList 列表长度上界 256（0 维成员，控制用例体积）']}
- {'sid': 'BD-S3', 'found': True, 'cells': ['BD-S3', 'x1.length=2, x1.dimensions=8', 'R10（维度上界 8）', '成员 8 维上界']}
- {'sid': 'BD-S4', 'found': True, 'cells': ['BD-S4', 'x1.length=2, x1.dimensions=0', 'R10（维度下界 0）', '成员 0 维（标量 tensor 成员）']}
- {'sid': 'BD-S5', 'found': True, 'cells': ['BD-S5', 'x1.length=2, x1.dimensions=1', '文档示例形态', '调用示例形态（2 成员、低维）']}

### Q15_ex_case_coverage

*跳过（缺少必要输入）*

### Q16_rn_ex_coverage

*跳过（缺少必要输入）*

### Q17_locked_consistency


### Q18_et_constraint

*跳过（缺少必要输入）*

### Q20_output_shape_fidelity

*跳过（缺少必要输入）*

### Q21_scalar_infnan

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
- {'sid': 'EX-S3', 'found': True}
- {'sid': 'EX-S4', 'found': True}
- {'sid': 'EX-S5', 'found': True}
- {'sid': 'EX-S6', 'found': True}
- {'sid': 'EX-S7', 'found': True}
- {'sid': 'EX-S8', 'found': True}

### Q1_product_support_L1

*跳过（缺少必要输入）*

### Q2_trace_coverage_L1

- {'param': 'alpha', 'unique': 347, 'total': 549, 'is_scalar': True, 'type': 'scalar', 'min': -3.4028235e+38, 'max': 3.4028235e+38}

### Q3_output_indexes_L1

**total:** 549
**mismatches:** 0
**samples:** `[]`

### Q5_existence_L1

*跳过（缺少必要输入）*

### Q6_param_value_domain_L1

*跳过（缺少必要输入）*

### Q7_param_coverage_L1

**missing:** `[]`
**optional_absent:** `[]`
**coverage:** `{'alpha': '100%(549/549)'}`
