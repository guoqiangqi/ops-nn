# QA 自动校验报告（C-Auto）

> 由 qa_verify_oracle.py 自动生成

## 总览

| 状态 | 数量 |
|------|------|
| PASS | 16 |
| FAIL | 0 |
| SKIP | 16 |

## 逐项结果

| 检查项 | 状态 | 说明 |
|--------|------|------|
| Q1_product_support | SKIP |  |
| Q2_trace_coverage | PASS |  |
| Q3_output_indexes | PASS | 不一致: 0/44 |
| Q4_yaml_domain | PASS |  |
| Q5_existence | SKIP |  |
| Q6_param_value_domain | SKIP |  |
| Q7_param_coverage | SKIP |  |
| Q7_et_completeness | SKIP |  |
| Q7b_et_completeness_enhanced | PASS |  |
| Q8_et_var_exist | PASS |  |
| Q9_bd_boundary | SKIP |  |
| Q9b_bd_boundary_yaml | PASS |  |
| Q10_ex_validity | PASS |  |
| Q11_ex_expected_error | PASS |  |
| Q12_scenario_id_format | PASS |  |
| Q13_et_case_coverage | PASS | 4 条记录 |
| Q14_bd_case_coverage | PASS | 5 条记录 |
| Q15_ex_case_coverage | PASS | 5 条记录 |
| Q16_rn_ex_coverage | SKIP |  |
| Q17_locked_consistency | PASS |  |
| Q18_et_constraint | PASS |  |
| Q20_output_shape_fidelity | SKIP |  |
| Q21_scalar_infnan | SKIP |  |
| Q13b_et_e2e | SKIP |  |
| Q14b_bd_e2e | SKIP |  |
| Q15b_ex_e2e | SKIP |  |
| Q1_product_support_L1 | SKIP |  |
| Q2_trace_coverage_L1 | PASS |  |
| Q3_output_indexes_L1 | PASS | 不一致: 0/1743 |
| Q5_existence_L1 | SKIP |  |
| Q6_param_value_domain_L1 | SKIP |  |
| Q7_param_coverage_L1 | SKIP |  |

## 详细结果

### Q1_product_support

*跳过（缺少必要输入）*

### Q2_trace_coverage


### Q3_output_indexes

**total:** 44
**mismatches:** 0
**samples:** `[]`

### Q4_yaml_domain


### Q5_existence

*跳过（缺少必要输入）*

### Q6_param_value_domain

*跳过（缺少必要输入）*

### Q7_param_coverage

*跳过（缺少必要输入）*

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

- {'sid': 'ET-S1', 'found': True, 'cells': ['ET-S1', 'self.shape=[0,3], self.dimensions=2', 'out 申请 [0,2]；实际 [0,2]（空输入，workspaceSize=0 直接成功）', '2 维空输入']}
- {'sid': 'ET-S2', 'found': True, 'cells': ['ET-S2', 'self.shape=[0], self.dimensions=1', 'out 申请 [0,1]；实际 [0,1]', '1 维空输入']}
- {'sid': 'ET-S3', 'found': True, 'cells': ['ET-S3', 'self.shape=[2,0,5], self.dimensions=3', 'out 申请 [0,3]；实际 [0,3]', '中间轴为 0']}
- {'sid': 'ET-S4', 'found': True, 'cells': ['ET-S4', 'self.shape=[], self.dimensions=0', 'out 申请 [1,0]；实际 [N,0]（0 维输入，D=0；N 依数据 0 或 1）', '0 维标量 tensor（探索性覆盖，golden: np.transpose(np.nonzero(0-d array))）'...

### Q14_bd_case_coverage

- {'sid': 'BD-S1', 'found': True, 'cells': ['BD-S1', 'self.shape=[1], self.dimensions=1', '默认兜底', '单元素 shape']}
- {'sid': 'BD-S2', 'found': True, 'cells': ['BD-S2', 'self.shape=[1,1,1], self.dimensions=3', '默认兜底', '全 1 维度（最小非空秩 3）']}
- {'sid': 'BD-S3', 'found': True, 'cells': ['BD-S3', 'self.shape=[1024,1024], self.dimensions=2', '默认兜底', '中 shape（1M 元素，触发多核/大 mask 路径）']}
- {'sid': 'BD-S4', 'found': True, 'cells': ['BD-S4', 'self.shape=[4096,4096], self.dimensions=2', 'R4/R7', '大 shape（16M 元素，输出申请 16M×2×8B=256MB ≤ 2GB）']}
- {'sid': 'BD-S5', 'found': True, 'cells': ['BD-S5', 'self.shape=[4096,4096,2], self.dimensions=3', 'R4/R7', '大 shape 3 维（输出 32M×3×8B=768MB ≤ 2GB）']}

### Q15_ex_case_coverage

- {'sid': 'EX-S1', 'found': True, 'cells': ['EX-S1', 'self.dimensions=9', '161002 (ACLNN_ERR_PARAM_INVALID)', 'Rank > 8 维度溢出（R2 违反）']}
- {'sid': 'EX-S2', 'found': True, 'cells': ['EX-S2', 'self.dtype=complex64', '161002 (ACLNN_ERR_PARAM_INVALID)', 'self dtype 不支持（13 种之外）']}
- {'sid': 'EX-S3', 'found': True, 'cells': ['EX-S3', 'self.dtype=string', '161002 (ACLNN_ERR_PARAM_INVALID)', 'self dtype 不支持（非法类型）']}
- {'sid': 'EX-S4', 'found': True, 'cells': ['EX-S4', 'out.dimensions=3', '161002 (ACLNN_ERR_PARAM_INVALID)', 'out 非二维（R3 违反）']}
- {'sid': 'EX-S5', 'found': True, 'cells': ['EX-S5', 'out.dtype=float32', '161002 (ACLNN_ERR_PARAM_INVALID)', 'out dtype 非 INT64（R1 违反；代码 OP_CHECK_DTYPE_NOT_MATCH）']}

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


### Q3_output_indexes_L1

**total:** 1743
**mismatches:** 0
**samples:** `[]`

### Q5_existence_L1

*跳过（缺少必要输入）*

### Q6_param_value_domain_L1

*跳过（缺少必要输入）*

### Q7_param_coverage_L1

*跳过（缺少必要输入）*
