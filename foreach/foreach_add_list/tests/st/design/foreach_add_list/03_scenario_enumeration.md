# foreach_add_list 场景枚举（kernel / REG_OP）

## 约束关系清单

| ID | 约束描述 | 涉及参数 | 关键词 | 需要枚举 | @solves target |
|----|---------|---------|--------|---------|---------------|
| C1 | x1 列表内所有 Tensor dtype 一致 | x1.dtype | 一致 | 否 | factor-domain |
| C2 | x2 列表内所有 Tensor dtype 一致 | x2.dtype | 一致 | 否 | factor-domain |
| C3 | x2 dtype/format 与 x1 一致 | x1.dtype → x2.dtype | 一致(等值) | 否 | solve_x2_dtype |
| C4 | x2 shape_list 与 x1 逐元素一致 | x1.shape_list → x2.shape_list | 一致(等值) | 否 | solve_x2_shape_list |
| C5 | x2 列表长度与 x1 一致 | x1.length → x2.length | 一致(等值) | 否 | solve_x2_length |
| C6 | y 列表内所有 Tensor dtype 一致 | y.dtype | 一致 | 否 | factor-domain |
| C7 | y dtype 与 x1 一致 | x1.dtype → y.dtype | 一致(等值) | 否 | solve_y_dtype |
| C8 | y shape_list 与 x1 逐元素一致 | x1.shape_list → y.shape_list | 一致(等值) | 否 | solve_y_shape_list |
| C9 | y 列表长度与 x1 一致 | x1.length → y.length | 一致(等值) | 否 | solve_y_length |
| C10 | alpha dtype 与 x1 dtype 配对（def.cpp 950 段） | x1.dtype → alpha.dtype | 推导/映射 | 是 | solve_alpha_dtype |
| C11 | alpha 元素个数为 1 | alpha.shape | 长度=1 | 是 | solve_alpha_shape |

## 子场景枚举

### C10: alpha dtype 与 x1 dtype 配对（R8，def.cpp 950 段，F16 双候选）

| 子场景 ID | 描述 | @solves 应生成的值示例 |
|----------|------|---------------------|
| C10-S1 | x1=float16 → alpha ∈ {float16, float32} | (float16, float16)、(float16, float32) |
| C10-S2 | x1=float32 → alpha=float32 | (float32, float32) |
| C10-S3 | x1=int32 → alpha=int32 | (int32, int32) |
| C10-S4 | x1=bfloat16 → alpha=float32 | (bfloat16, float32) |
| C10-S5 | x1=int16 → alpha=int32 | (int16, int32) |
| C10-S6 | x1=int8 → alpha=int32 | (int8, int32) |
| C10-S7 | x1=uint8 → alpha=int32 | (uint8, int32) |

### C11: alpha 元素个数为 1（R9）

| 子场景 ID | 描述 | @solves 应生成的值示例 |
|----------|------|---------------------|
| C11-S1 | alpha 1 维单元素 | alpha.shape=[1] |
| C11-S2 | alpha 0 维标量 | alpha.shape=[] |
| C11-S3 | alpha 2 维单元素 | alpha.shape=[1,1] |
| C11-S4 | alpha 3 维单元素 | alpha.shape=[1,1,1] |

### 列表结构维度（隐含场景，由 IMPL-SHAPE-LIST 与 length/dimensions 因子覆盖）

| 子场景 ID | 描述 | shape_list 示例 |
|----------|------|----------------|
| L-S1 | 列表长度 1 | [[2,3]] |
| L-S2 | 列表长度 2，成员 shape 异构 | [[2,3],[1,3]] |
| L-S3 | 列表长度 N（3~128），成员同 rank 异 shape | [[2,3],[4,5],[1,6],...] |
| L-S4 | 成员 rank 覆盖 0-8（dimensions 因子单值覆盖） | rank 0: [[]]；rank 8: [[1,1,1,1,1,1,1,1]] |

## ET 场景（空 Tensor，合法，保存至 L0/L1）

| 子场景 ID | locked因子 | 预期输出 | 测试重点 |
|----------|-----------|---------|---------|
| ET-S1 | x1.shape_list=[[0,3],[2,3]], x1.dimensions=2 | y.shape_list=[[0,3],[2,3]] | 多成员列表部分成员空 Tensor |
| ET-S2 | x1.shape_list=[[0,2],[0,2]], x1.dimensions=2 | y.shape_list=[[0,2],[0,2]] | 列表全部成员均为空 Tensor |
| ET-S3 | x1.shape_list=[[0]], x1.dimensions=1, x1.dtype=float16 | y.shape_list=[[0]] | 1 维空 Tensor + float16 |

alpha 不参与 ET（元素个数=1 约束，空 alpha 属 R9 违反，走引擎 L2 空 tensor 异常）。

## BD 场景（边界值，合法，保存至 L0/L1）

| 子场景 ID | locked因子 | 约束来源 | 测试重点 |
|----------|-----------|---------|---------|
| BD-S1 | x1.length=1, x1.dimensions=2 | 个数下界 1 | TensorList 列表长度下界 |
| BD-S2 | x1.length=128, x1.dimensions=0 | 个数上限（映射默认值 128，见 01 确认项1） | TensorList 列表长度上界（0 维成员） |
| BD-S3 | x1.length=2, x1.dimensions=8 | R10（维度上界 8） | 成员 8 维上界 |
| BD-S4 | x1.length=2, x1.dimensions=0 | R10（维度下界 0） | 成员 0 维（标量 tensor 成员） |
| BD-S5 | x1.length=2, x1.dimensions=1 | 文档示例形态 | 常见低维形态 |
| BD-S6 | alpha.shape=[], alpha.dtype=float32 | R9（0 维 alpha） | 0 维 alpha（numel=1 下边界形态） |
| BD-S7 | alpha.shape=[1,1,1], alpha.dtype=float32 | R9 | 3 维单元素 alpha |

## EX 场景（异常，保存至 L2）

| 子场景 ID | locked因子 | 预期错误码 | 测试重点 |
|----------|-----------|-----------|---------|
| EX-S1 | x1.dtype=float64 | ACL_ERROR_DTYPES_NOT_MATCH | x1 dtype 不在支持范围（float64，def.cpp DataType 外） |
| EX-S2 | x1.dtype=uint16 | ACL_ERROR_DTYPES_NOT_MATCH | x1 dtype 不在支持范围（uint16） |
| EX-S3 | x2.dtype=int64 | ACL_ERROR_DTYPES_NOT_MATCH | x2 dtype 不支持（int64，同时与 x1 不一致） |
| EX-S4 | x1.dimensions=9 | ACL_ERROR_INVALID_DIMENSION | x1 列表成员维度超过 8 维 |
| EX-S5 | x2.shape_list=[[2,3],[1,3],[4,5]], x1.shape_list=[[2,3],[1,3]] | ACL_ERROR_SHAPE_NOT_MATCH | x2 与 x1 列表长度不一致 |
| EX-S6 | x2.shape_list=[[2,3],[1,4]], x1.shape_list=[[2,3],[1,3]] | ACL_ERROR_SHAPE_NOT_MATCH | x2 与 x1 逐元素 shape 不一致 |
| EX-S7 | alpha.shape=[2] | ACL_ERROR_INVALID_PARAM | alpha 元素个数不为 1（R9 违反） |

REG_OP 层无 161001/161002/561002 错误码表（属 aclnn 层）；kernel 通路 L2 用引擎通用 ACL_ERROR_* 标记预期（见 01 确认项3）。

## 场景覆盖验证

（步骤 4 阶段 A/B 执行后回填；基于 foreach_add_list_l0/l1 CSV 实际数据统计）

| 子场景 ID | 是否出现 | 出现次数 | 备注 |
|----------|---------|---------|------|
| C10-S1 | 是 | L0/L1 | x1=float16 → alpha ∈ {float16, float32}（双候选均生成） |
| C10-S2 | 是 | L0/L1 | x1=float32 → alpha=float32 |
| C10-S3 | 是 | L0/L1 | x1=int32 → alpha=int32 |
| C10-S4 | 是 | L0/L1 | x1=bfloat16 → alpha=float32 |
| C10-S5 | 是 | L0/L1 | x1=int16 → alpha=int32 |
| C10-S6 | 是 | L0/L1 | x1=int8 → alpha=int32 |
| C10-S7 | 是 | L0/L1 | x1=uint8 → alpha=int32 |

BD 场景覆盖（引擎 [SCENARIO-COVERAGE] 报告）：L0 与 L1 均已覆盖 BD-S1 ~ BD-S7。
ET 场景覆盖：x1/x2 空成员用例由引擎 L1 自动生成（Path B）；ET-S1~S3 手动场景在 L1 覆盖目标池中。
