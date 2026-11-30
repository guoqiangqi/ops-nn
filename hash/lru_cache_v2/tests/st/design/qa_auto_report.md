# QA 自动校验报告（C-Auto）

> 由 qa_verify_oracle.py 自动生成

## 总览

| 状态 | 数量 |
|------|------|
| PASS | 19 |
| FAIL | 0 |
| SKIP | 13 |

## 逐项结果

| 检查项 | 状态 | 说明 |
|--------|------|------|
| Q1_product_support | SKIP |  |
| Q2_trace_coverage | PASS | 1 条记录 |
| Q3_output_indexes | PASS | 不一致: 0/36 |
| Q4_yaml_domain | PASS |  |
| Q5_existence | SKIP |  |
| Q6_param_value_domain | PASS |  |
| Q7_param_coverage | PASS | 全部必选入参已覆盖 |
| Q7_et_completeness | SKIP |  |
| Q7b_et_completeness_enhanced | PASS |  |
| Q8_et_var_exist | PASS |  |
| Q9_bd_boundary | SKIP |  |
| Q9b_bd_boundary_yaml | PASS |  |
| Q10_ex_validity | PASS |  |
| Q11_ex_expected_error | PASS |  |
| Q12_scenario_id_format | PASS |  |
| Q13_et_case_coverage | PASS | 1 条记录 |
| Q14_bd_case_coverage | PASS | 7 条记录 |
| Q15_ex_case_coverage | SKIP |  |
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
| Q3_output_indexes_L1 | PASS | 不一致: 0/559 |
| Q5_existence_L1 | SKIP |  |
| Q6_param_value_domain_L1 | PASS |  |
| Q7_param_coverage_L1 | PASS | 全部必选入参已覆盖 |

## 详细结果

### Q1_product_support

*跳过（缺少必要输入）*

### Q2_trace_coverage

- {'param': 'pre_route_count', 'unique': 7, 'total': 36, 'is_scalar': True, 'type': 'scalar', 'min': 1, 'max': 64}

### Q3_output_indexes

**total:** 36
**mismatches:** 0
**samples:** `[]`

### Q4_yaml_domain


### Q5_existence

*跳过（缺少必要输入）*

### Q6_param_value_domain


### Q7_param_coverage

**missing:** `[]`
**optional_absent:** `[]`
**coverage:** `{'pre_route_count': '100%(36/36)'}`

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

- {'sid': 'ET-S1', 'found': True, 'cells': ['ET-S1', 'index_list.shape=[0], index_list.dimensions=1, _last_call_scenario.value=0', 'index_offset_list/not_in_cache_index_list 长度 0，not_in_cache_number=[0]...

### Q14_bd_case_coverage

- {'sid': 'BD-S1', 'found': True, 'cells': ['BD-S1', '_set_num.value_range=[[1,1]]', 'R2 下界：set_num=1（tag_num=64 最小缓存）', '单组 64 路最小缓存拓扑']}
- {'sid': 'BD-S2', 'found': True, 'cells': ['BD-S2', '_set_num.value_range=[[64,64]]', 'R2 上界（测试预算）：set_num=64（tag_num=4096）', '多组竞争与组间分布']}
- {'sid': 'BD-S3', 'found': True, 'cells': ['BD-S3', '_emb.value_range=[[1,1]]', 'R4 下界：embedding_dim=1', '最窄嵌入行（单元素拷贝）']}
- {'sid': 'BD-S4', 'found': True, 'cells': ['BD-S4', '_rows.value_range=[[1,1]]', 'R6/R7 下界：data 单行，index/tag 值域 [0,0]', '全部索引指向同一行']}
- {'sid': 'BD-S5', 'found': True, 'cells': ['BD-S5', 'pre_route_count.value_range_int64=[[1,1]]', 'R5 下界：pre_route_count=1（log2=0 位移）', '组号 = index % set_num 直取']}
- {'sid': 'BD-S6', 'found': True, 'cells': ['BD-S6', 'pre_route_count.value_range_int64=[[64,64]]', 'R5 上界（测试预算）：pre_route_count=64（位移 6）', '高位预路由分组']}
- {'sid': 'BD-S7', 'found': True, 'cells': ['BD-S7', 'index_list.shape=[2147483648], index_list.dimensions=1, _rows.value_range=[[1,1]], _emb.value_range=[[1,1]]', '上边界规范：1 维轴 = INT32_MAX；行数与嵌入锁 1 保证值域合...

### Q15_ex_case_coverage

*跳过（缺少必要输入）*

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

- {'param': 'pre_route_count', 'unique': 7, 'total': 559, 'is_scalar': True, 'type': 'scalar', 'min': 1, 'max': 64}

### Q3_output_indexes_L1

**total:** 559
**mismatches:** 0
**samples:** `[]`

### Q5_existence_L1

*跳过（缺少必要输入）*

### Q6_param_value_domain_L1


### Q7_param_coverage_L1

**missing:** `[]`
**optional_absent:** `[]`
**coverage:** `{'pre_route_count': '100%(559/559)'}`
