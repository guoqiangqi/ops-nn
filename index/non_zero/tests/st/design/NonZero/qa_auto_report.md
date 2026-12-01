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
| Q3_output_indexes | PASS | 不一致: 0/50 |
| Q4_yaml_domain | PASS |  |
| Q5_existence | SKIP |  |
| Q6_param_value_domain | SKIP |  |
| Q7_param_coverage | PASS | 全部必选入参已覆盖 |
| Q7_et_completeness | SKIP |  |
| Q7b_et_completeness_enhanced | PASS |  |
| Q8_et_var_exist | PASS |  |
| Q9_bd_boundary | SKIP |  |
| Q9b_bd_boundary_yaml | PASS |  |
| Q10_ex_validity | PASS |  |
| Q11_ex_expected_error | PASS |  |
| Q12_scenario_id_format | PASS |  |
| Q13_et_case_coverage | PASS | 4 条记录 |
| Q14_bd_case_coverage | PASS | 7 条记录 |
| Q15_ex_case_coverage | PASS | 3 条记录 |
| Q16_rn_ex_coverage | SKIP |  |
| Q17_locked_consistency | PASS |  |
| Q18_et_constraint | PASS |  |
| Q20_output_shape_fidelity | SKIP |  |
| Q21_scalar_infnan | SKIP |  |
| Q13b_et_e2e | SKIP |  |
| Q14b_bd_e2e | SKIP |  |
| Q15b_ex_e2e | SKIP |  |
| Q1_product_support_L1 | SKIP |  |
| Q2_trace_coverage_L1 | PASS | 1 条记录 |
| Q3_output_indexes_L1 | PASS | 不一致: 0/1769 |
| Q5_existence_L1 | SKIP |  |
| Q6_param_value_domain_L1 | SKIP |  |
| Q7_param_coverage_L1 | PASS | 全部必选入参已覆盖 |

## 详细结果

### Q1_product_support

*跳过（缺少必要输入）*

### Q2_trace_coverage

- {'param': 'transpose', 'unique': 2, 'total': 50, 'is_scalar': True, 'type': 'scalar', 'min': False, 'max': True}

### Q3_output_indexes

**total:** 50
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
**coverage:** `{'transpose': '100%(50/50)'}`

### Q7_et_completeness

*跳过（缺少必要输入）*

### Q7b_et_completeness_enhanced


### Q8_et_var_exist


### Q9_bd_boundary

*跳过（缺少必要输入）*

### Q9b_bd_boundary_yaml


### Q10_ex_validity


### Q11_ex_expected_error


### Q12_scenario_id_format


### Q13_et_case_coverage

- {'sid': 'ET-S1', 'found': True, 'cells': ['ET-S1', 'x.shape=[0,3], x.dimensions=2, transpose.value=false', 'y 申请 [0,2]；实际 [0,2]', '2 维空输入，行主序']}
- {'sid': 'ET-S2', 'found': True, 'cells': ['ET-S2', 'x.shape=[0,3], x.dimensions=2, transpose.value=true', 'y 申请 [2,0]；实际 [2,0]', '2 维空输入，转置']}
- {'sid': 'ET-S3', 'found': True, 'cells': ['ET-S3', 'x.shape=[2,0,5], x.dimensions=3, transpose.value=false', 'y 申请 [0,3]；实际 [0,3]', '中间轴为 0']}
- {'sid': 'ET-S4', 'found': True, 'cells': ['ET-S4', 'x.shape=[], x.dimensions=0, transpose.value=false', 'y 申请 [1,0]；实际 [N,0]', '0 维标量 tensor（探索性覆盖，null/空分支）']}

### Q14_bd_case_coverage

- {'sid': 'BD-S1', 'found': True, 'cells': ['BD-S1', 'x.shape=[1], x.dimensions=1', '默认兜底', '单元素（full load dim1 阈值下）']}
- {'sid': 'BD-S2', 'found': True, 'cells': ['BD-S2', 'x.shape=[1,1,1], x.dimensions=3', '默认兜底', '全 1 维度']}
- {'sid': 'BD-S3', 'found': True, 'cells': ['BD-S3', 'x.shape=[16384], x.dimensions=1', 'R7 full load dim1 阈值 16K', 'full load 边界（恰好 16384）']}
- {'sid': 'BD-S4', 'found': True, 'cells': ['BD-S4', 'x.shape=[8192,2], x.dimensions=2', 'R7 full load dim2 阈值 8K', 'full load 边界（乘积 16384）']}
- {'sid': 'BD-S5', 'found': True, 'cells': ['BD-S5', 'x.shape=[1024,1024], x.dimensions=2', 'R7', '中 shape 1M 元素（大 mask 候选）']}
- {'sid': 'BD-S6', 'found': True, 'cells': ['BD-S6', 'x.shape=[4096,4096], x.dimensions=2', 'R9', '大 shape 16M 元素（输出 256MB ≤ 2GB）']}
- {'sid': 'BD-S7', 'found': True, 'cells': ['BD-S7', 'x.shape=[4096,4096,2], x.dimensions=3', 'R9', '大 shape 3 维']}

### Q15_ex_case_coverage

- {'sid': 'EX-S1', 'found': True, 'cells': ['EX-S1', 'x.dimensions=9', '161002 (ACLNN_ERR_PARAM_INVALID)', 'Rank > 8 维度溢出（R2 违反）']}
- {'sid': 'EX-S2', 'found': True, 'cells': ['EX-S2', 'x.dtype=complex64', '161002 (ACLNN_ERR_PARAM_INVALID)', 'dtype 不支持']}
- {'sid': 'EX-S3', 'found': True, 'cells': ['EX-S3', 'x.dtype=string', '161002 (ACLNN_ERR_PARAM_INVALID)', 'dtype 不支持（非法类型）']}

### Q16_rn_ex_coverage

*跳过（缺少必要输入）*

### Q17_locked_consistency


### Q18_et_constraint


### Q20_output_shape_fidelity

*跳过（缺少必要输入）*

### Q21_scalar_infnan

*跳过（缺少必要输入）*

### Q13b_et_e2e

*跳过（缺少必要输入）*

### Q14b_bd_e2e

*跳过（缺少必要输入）*

### Q15b_ex_e2e

*跳过（缺少必要输入）*

### Q1_product_support_L1

*跳过（缺少必要输入）*

### Q2_trace_coverage_L1

- {'param': 'transpose', 'unique': 2, 'total': 1769, 'is_scalar': True, 'type': 'scalar', 'min': False, 'max': True}

### Q3_output_indexes_L1

**total:** 1769
**mismatches:** 0
**samples:** `[]`

### Q5_existence_L1

*跳过（缺少必要输入）*

### Q6_param_value_domain_L1

*跳过（缺少必要输入）*

### Q7_param_coverage_L1

**missing:** `[]`
**optional_absent:** `[]`
**coverage:** `{'transpose': '100%(1769/1769)'}`
