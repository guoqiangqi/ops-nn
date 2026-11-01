# addmv 算子文档增量更新报告（aclnnAddmv.md）

## 基本信息

| 项目 | 内容 |
| --- | --- |
| 算子目录 | `matmul/addmv` |
| 算子类型 | 组合类算子（仅 op_host/op_api，无 def.cpp/tiling/kernel） |
| 对比方式 | master 源码 vs master 文档 |
| 对比 commit | `e121f9f27ce551ddfc93d1fd7f783d7a3ee972d9`（master HEAD） |
| 更新日期 | 2026-11-01 |
| 文档范围 | 仅 `docs/aclnnAddmv.md`（用户指定：不关注英文文档 `aclnnAddmv_en.md` 与 `README.md`） |
| 源码真值 | `op_host/op_api/aclnn_addmv.h`、`aclnn_addmv.cpp`；辅助：`matmul/common/op_host/op_api/cube_util.cpp`（CheckCubeMathTypeForMm/CheckCubeMathType/routeCubeMathType4ToCubeMathType0DAV_2201）、`examples/test_aclnn_addmv.cpp`、`tests/ut/op_api/test_aclnn_addmv.cpp` |

## 变更概览

- [ADD]：7 项
- [MOD]：8 项
- [DEL]：0 项
- [EXTRA]：1 项（文档存在但本仓源码无法证实，保留待确认）
- 用户确认项：1 项
- 输出文件：`docs/aclnnAddmv_updated.md`（基于原文档复制后增量修改）

## 变更明细

| # | 类型 | 位置 | 当前文档 | 源码真值（aclnn_addmv.cpp 等） | 原因 | 操作 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | [MOD] | 参数表 self 行 | 描述"需要和后续乘法结果相加的1维向量"，维度(shape)列=1 | `CheckTensorDimAndSize`：`selfShape.GetDimNum() > 1` 才报错，0维（标量）与1维均合法；0维时无 shape 匹配约束（aclnn_addmv.cpp CheckTensorDimAndSize） | self 实际支持 0维标量或1维向量，文档遗漏 0维 | 描述改为"0维标量或1维向量"，维度列改为"0-1" |
| 2 | [MOD] | 参数表 alpha 行 | 数据类型：FLOAT、FLOAT16、DOUBLE、INT8、INT16、INT32、INT64、UINT8（8种） | `OP_CHECK_DTYPE_NOT_SUPPORT(alpha, addmvDtypeSupportList)`，与 Tensor 同一支持列表（10种，含 BFLOAT16、BOOL） | alpha 数据类型列表不完整 | 补全为与 self/mat/vec 一致的 10 种 |
| 3 | [MOD] | 参数表 beta 行 | 同 alpha（8种） | `OP_CHECK_DTYPE_NOT_SUPPORT(beta, addmvDtypeSupportList)` | 同上 | 同上 |
| 4 | [MOD] | 参数表 out 行 | 数据类型缺 BOOL | `OP_CHECK_DTYPE_NOT_SUPPORT(out, addmvDtypeSupportList)`；BOOL 有完整计算链路（LogicalAnd/ReduceAny/LogicalOr），UT `input_alldtype_in_list` 覆盖 | out 数据类型列表缺 BOOL | 补 BOOL |
| 5 | [ADD] | 参数表 cubeMathType 行使用说明 | 仅枚举 0-3 | `CheckCubeMathType` 支持 0-4（4=USE_FP32_ADD，其余取值报错）；同族 `aclnnMatmul`/`aclnnAddmm` 文档均含"4：USE_FP32_ADD，支持使用高精度方式进行计算" | 枚举值 4 缺失 | 新增枚举值 4 说明 |
| 6 | [ADD] | 参数表平台注记（新增 id11 块） | 无 | `routeCubeMathType4ToCubeMathType0DAV_2201`：DAV_2201（A2/A3）上 cubeMathType=4 在入参校验前被路由为 0（KEEP_DTYPE），源码注释"该接口不支持cubeMathType=4的场景" | A2/A3 对 cubeMathType=4 的特殊路由行为未说明 | 新增 `<!-- npu="A3,910b" id11 -->` 注记 |
| 7 | [MOD] | 平台注记 id8（训练/推理系列） | "当输入数据类型为FLOAT32时不支持cubeMathType=0" | `CheckSocSupportDtype(dtype, allowFp32=false)` 对 KEEP_DTYPE(0) 与 USE_FP32_ADD(4) 生效条件相同：非 FP32 Cube 芯片上 FP32 输入 + 取值 0/4 均报 161002 | cubeMathType=4 在训练/推理系列产品上对 FP32 输入同样不支持 | 该行改为"不支持cubeMathType=0、4" |
| 8 | [MOD] | 错误码 161002 第1行 | "self和mat、vec的数据类型和数据格式不在支持的范围之内" | `CheckDtypeValid` 对 self、mat、vec、alpha、beta、out 六个参数逐一校验 | 校验对象不完整（缺 alpha/beta/out）且"数据格式"表述笼统 | 改为"self、mat、vec、alpha、beta或out的数据类型不在支持的范围之内"，数据格式独立成行（见#9） |
| 9 | [ADD] | 错误码 161002 新行 | 无 | `CheckFormat`：任一输入 Tensor 数据格式为 FORMAT_FRACTAL_NZ 时报错 | NZ 格式限制未在错误码表中体现 | 新增"self、mat、vec或out的数据格式为FRACTAL_NZ"行 |
| 10 | [MOD] | 错误码 161002 第2行 | "self和mat、vec无法做数据类型推导" | `CheckPromoteType`：mat/vec 推导；alpha≠1 时 alpha 与 mat@vec 推导；beta≠1 时 beta 与 self 推导；β·self 与 α·(mat@vec) 间推导 | 推导关系描述不完整 | 改为"mat和vec、alpha与mat@vec、beta与self、以及β·self与α·(mat@vec)之间无法做数据类型推导" |
| 11 | [MOD] | 错误码 161002 第3行 | "推导出的数据类型/数据格式无法转换为指定输出out的类型/格式" | `OP_CHECK_RESULT_DTYPE_CAST_FAILED(promoteTypeFinal, out)` 仅校验数据类型 cast，不涉及格式 | 表述与校验逻辑不符 | 改为"推导出的数据类型无法转换为指定输出out的数据类型" |
| 12 | [ADD] | 错误码 161002 新行 | 无 | `CheckTensorDimAndSize`：self 须 0/1 维、mat 须 2 维、vec/out 须 1 维，否则 161002；UT `input_shape_check` 覆盖 | 维度约束未在错误码表中体现 | 新增维度不满足要求行 |
| 13 | [ADD] | 错误码 161002 新行 | 无 | `CheckCubeMathType`：取值非 0-4 报错；`CheckSocSupportDtype`：cubeMathType 与输入 dtype 的组合在当前产品不支持时报错（如训练/推理系列 FP32+0/4） | cubeMathType 非法取值及组合约束未在错误码表中体现 | 新增行 |
| 14 | [ADD] | 约束说明：空Tensor处理 | 无 | ① self 为空 Tensor：`if (self->IsEmpty())` 直接置 workspace=0 返回成功，不执行计算；② mat 或 vec 为空 Tensor 且 alpha≠0：`GetMulResult` 返回 nullptr 跳过 mat@vec，仅计算 β·self（UT `input_empty`/`mat_empty` 覆盖） | 空 Tensor 行为未说明（近期代码新增逻辑） | 约束说明新增"空Tensor处理"分组 |
| 15 | [ADD] | 约束说明：特殊取值 | 无 | alpha=0 且 beta=0 时 `FillZeroOutput` 将 out 填充为 0，不传播输入中的 NaN/Inf（commit `7638fe444` "修复nan处理逻辑"；out 为空 Tensor 时直接成功；UT `alpha_0_beta_0`/`alpha_0_beta_0_empty_output` 覆盖） | α=β=0 时 NaN/Inf 不传播是区别于朴素公式实现的重要行为 | 约束说明新增"特殊取值说明"分组 |
| 16 | [EXTRA] | 约束说明：确定性说明（id9/id10） | 训练/推理系列默认非确定性实现；950 默认确定性实现 | 本算子为组合算子，确定性由底层 L0 算子决定，本仓无对应分支可证实；且 id9/id10 未覆盖 A2/A3 产品 | 无法从本仓源码验证，保留原文；A2/A3 是否需要补充确定性说明待确认 | 保留，标记待确认 |

## 用户确认项

- out 使用说明"数据类型需要是self, mat, vec, alpha, beta推导后的数据类型"：源码实际为 `OP_CHECK_RESULT_DTYPE_CAST_FAILED`（推导类型可 cast 到 out 即可，不要求相等）。该简化表述与同族 `aclnnAddmm` 文档口径一致，本次未修改，待确认是否统一精化。

## 确认无需变更项

- 产品支持情况表（950/A3/A2/310b/310p/910）：组合算子无 def.cpp/tiling，本仓无法直接校验平台支持，保留原表。
- 功能说明与计算公式 `out = β·self + α·(mat@vec)`：与源码一致。
- 第二段接口 `aclnnAddmv` 参数说明：与头文件一致。
- 调用示例：与 `examples/test_aclnn_addmv.cpp` 语义一致（仅空格级格式差异，不改）。
- 错误码 161001 行：仅列输入参数指针校验，与同族文档口径一致（源码中 workspaceSize/executor 判空为框架通用防御，家族文档均未记载，不单独扩展）。

## 修改后文件

- `matmul/addmv/docs/aclnnAddmv.md`（已合入：用户确认后以 `aclnnAddmv_updated.md` 覆盖原文档，二者现一致）
- `matmul/addmv/docs/aclnnAddmv_updated.md`（基于原文档复制后增量修改的产物，保留备查；git diff：+33/-12 行）

## 闭环状态

✅ 已人工审核，问题闭环（2026-11-01，用户选择"确认闭环，合入原文档"；16 项差异全部确认，EXTRA 项#16 确定性说明与确认项 out dtype 表述均确认保留现状）
