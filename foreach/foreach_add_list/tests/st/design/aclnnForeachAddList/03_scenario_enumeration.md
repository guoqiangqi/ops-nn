# aclnnForeachAddList 场景枚举

## 约束关系清单

| ID | 约束描述 | 涉及参数 | 关键词 | 需要枚举 | @solves target |
|----|---------|---------|--------|---------|---------------|
| C1 | x1 列表内所有 Tensor dtype 一致 | x1.dtype | 一致 | 否 | factor-domain（dtype 单值因子自动满足） |
| C2 | x2 列表内所有 Tensor dtype 一致 | x2.dtype | 一致 | 否 | factor-domain |
| C3 | x2 dtype/format 与 x1 一致 | x1.dtype → x2.dtype | 一致(等值) | 否 | solve_x2_dtype |
| C4 | x2 shape_list 与 x1 逐元素一致 | x1.shape_list → x2.shape_list | 一致(等值) | 否 | solve_x2_shape_list |
| C5 | x2 列表长度与 x1 一致 | x1.length → x2.length | 一致(等值) | 否 | solve_x2_length |
| C6 | out 列表内所有 Tensor dtype 一致 | out.dtype | 一致 | 否 | factor-domain |
| C7 | out dtype 与 x1 一致 | x1.dtype → out.dtype | 一致(等值) | 否 | solve_out_dtype |
| C8 | out shape_list 与 x1 逐元素一致 | x1.shape_list → out.shape_list | 一致(等值) | 否 | solve_out_shape_list |
| C9 | out 列表长度与 x1 一致 | x1.length → out.length | 一致(等值) | 否 | solve_out_length |
| C10 | alpha dtype 与 x1 dtype 对应 | x1.dtype → alpha.dtype | 推导/映射 | 是 | solve_alpha_dtype |
| C11 | alpha 元素个数为 1 | alpha.shape | 长度=1 | 是 | solve_alpha_shape |

## 子场景枚举

### C10: alpha dtype 与 x1 dtype 对应（R8）

| 子场景 ID | 描述 | @solves 应生成的值示例 |
|----------|------|---------------------|
| C10-S1 | x1=float32 → alpha=float32 | (float32, float32) |
| C10-S2 | x1=float16 → alpha=float16 | (float16, float16) |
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

说明：x1/x2/out 的单成员含 0 轴 ET 用例由引擎 L1 自动生成（Path B，每 dtype × dim × 轴位置）。以下手动场景补充"多成员列表部分成员为空"与"全成员为空"。

| 子场景 ID | locked因子 | 预期输出 | 测试重点 |
|----------|-----------|---------|---------|
| ET-S1 | x1.shape_list=[[0,3],[2,3]], x1.dimensions=2 | out.shape_list=[[0,3],[2,3]] | 多成员列表部分成员空 Tensor（x1[0] 为空，x1[1] 正常） |
| ET-S2 | x1.shape_list=[[0,2],[0,2]], x1.dimensions=2 | out.shape_list=[[0,2],[0,2]] | 列表全部成员均为空 Tensor |
| ET-S3 | x1.shape_list=[[0]], x1.dimensions=1, x1.dtype=float16 | out.shape_list=[[0]] | 1 维空 Tensor + float16 |

alpha 不参与 ET（support_empty_tensor=false，空 alpha 属异常，见 EX-S1/引擎自动异常）。

## BD 场景（边界值，合法，保存至 L0/L1）

| 子场景 ID | locked因子 | 约束来源 | 测试重点 |
|----------|-----------|---------|---------|
| BD-S1 | x1.length=1, x1.dimensions=2 | R（个数下界 1） | TensorList 列表长度下界（单成员列表） |
| BD-S2 | x1.length=128, x1.dimensions=0 | 个数上限（映射默认值 128，见 01 确认项1） | TensorList 列表长度上界 128（0 维成员，控制用例体积） |
| BD-S3 | x1.length=2, x1.dimensions=8 | R10（维度上界 8） | 成员 8 维上界 |
| BD-S4 | x1.length=2, x1.dimensions=0 | R10（维度下界 0） | 成员 0 维（标量 tensor 成员） |
| BD-S5 | x1.length=2, x1.dimensions=1 | 文档示例形态 | 调用示例形态（2 成员、低维） |
| BD-S6 | alpha.shape=[], alpha.dtype=float32 | R9（0 维 alpha） | 0 维 alpha（numel=1 下边界形态） |
| BD-S7 | alpha.shape=[1,1,1], alpha.dtype=float32 | R9 | 3 维单元素 alpha（numel=1 高维形态） |

## EX 场景（异常，保存至 L2）

| 子场景 ID | locked因子 | 预期错误码 | 测试重点 |
|----------|-----------|-----------|---------|
| EX-S1 | alpha.shape=[2] | ACLNN_ERR_INNER_TILING_ERROR（561002） | alpha 元素个数不为 1（numel=2） |
| EX-S2 | alpha.shape=[2,3] | ACLNN_ERR_INNER_TILING_ERROR（561002） | alpha 元素个数不为 1（多维多元素） |
| EX-S3 | x1.dtype=float64 | ACLNN_ERR_PARAM_INVALID（161002） | x1 dtype 不在支持范围（float64） |
| EX-S4 | x1.dtype=uint16 | ACLNN_ERR_PARAM_INVALID（161002） | x1 dtype 不在支持范围（uint16） |
| EX-S5 | x2.dtype=int64 | ACLNN_ERR_PARAM_INVALID（161002） | x2 dtype 不支持（int64，同时与 x1 不一致） |
| EX-S6 | x1.dimensions=9 | ACLNN_ERR_PARAM_INVALID（161002） | x1 列表成员维度超过 8 维 |
| EX-S7 | x2.shape_list=[[2,3],[1,3],[4,5]], x1.shape_list=[[2,3],[1,3]] | ACLNN_ERR_PARAM_INVALID（161002） | x2 与 x1 列表长度不一致（shape 不满足约束） |
| EX-S8 | x2.shape_list=[[2,3],[1,4]], x1.shape_list=[[2,3],[1,3]] | ACLNN_ERR_PARAM_INVALID（161002） | x2 与 x1 逐元素 shape 不一致 |

空指针（161001）属运行时指针校验，无法以因子组合表达，在 L2 以引擎自动异常说明覆盖（参见 06_review_report.md）。

## 场景覆盖验证

（步骤 4 阶段 A/B 执行后回填；基于 aclnnForeachAddList_l0/l1 CSV 实际数据统计）

| 子场景 ID | 是否出现 | 出现次数 | 备注 |
|----------|---------|---------|------|
| C10-S1 | 是 | L0/L1 全量（x1=float32 组合） | 7 种 dtype 组合在 L0 与 L1 全覆盖（CSV 统计） |
| C10-S2 | 是 | L0/L1 | x1=float16 → alpha=float16 |
| C10-S3 | 是 | L0/L1 | x1=int32 → alpha=int32 |
| C10-S4 | 是 | L0/L1 | x1=bfloat16 → alpha=float32 |
| C10-S5 | 是 | L0/L1 | x1=int16 → alpha=int32 |
| C10-S6 | 是 | L0/L1 | x1=int8 → alpha=int32 |
| C10-S7 | 是 | L0/L1 | x1=uint8 → alpha=int32 |
| C11-S1 | 是 | L0 4/4 形态、L1 6 形态 | alpha.shape ∈ {[], [1], [1,1], [1,1,1]}（CSV 统计） |
| C11-S2 | 是 | L0/L1 | alpha.shape=[]（0 维） |
| C11-S3 | 是 | L0/L1 | alpha.shape=[1,1] |
| C11-S4 | 是 | L0/L1 | alpha.shape=[1,1,1] |

BD 场景覆盖（引擎 [SCENARIO-COVERAGE] 报告）：L0 与 L1 均已覆盖 BD-S1 ~ BD-S7。
ET 场景覆盖：x1/x2 空成员用例由引擎 L1 自动生成（empty_tensor 类别，Path B）；ET-S1~S3 手动场景在 L1 覆盖目标池中。
