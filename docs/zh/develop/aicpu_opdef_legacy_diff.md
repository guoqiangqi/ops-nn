# AICPU OpDef 整改遗留差异清单（8 算子）

本次整改按“冻结真值迁移”执行，`*_aicpu_def.cpp` 中 payload 与原 `op_kernel_aicpu/*.json` 一致。
以下差异为历史口径差异，仅记录，不在本次修复：

| 算子 | 差异类型 | 说明 |
|---|---|---|
| `Assert` | dtype 覆盖差异 | `op_kernel_aicpu` 历史 JSON 中 `dynamic_input1.type` 未覆盖 `DT_FLOAT/DT_FLOAT16/DT_DOUBLE/DT_STRING`，与 `op_graph/assert_proto.h` 口径存在差异。 |
| `Identity` | dtype 覆盖差异 | 历史 JSON 未覆盖 `DT_STRING/DT_BF16`，`op_graph/identity_proto.h` 包含两者。 |
| `GatherV2` | dtype 覆盖差异 | 历史 JSON 的 `input0/output0.type` 与 `op_host/gather_v2_def.cpp` 的扩展类型（如部分 float8/bf16 组合）存在差异。 |
| `ReverseSequence` | dtype 覆盖差异 | 历史 JSON 与 `op_host/reverse_sequence_def.cpp` 的类型集合不完全一致（含 `DT_BF16/DT_COMPLEX64` 等覆盖差异）。 |
| `ScatterElements` | dtype 覆盖差异 | 历史 JSON 覆盖 `DT_COMPLEX128` 等类型；与 `op_host/scatter_elements_def.cpp` 历史类型集合存在不一致。 |
| `TensorScatterUpdate` | dtype 覆盖差异 | 历史 JSON 包含 `QINT/QUINT` 系列；`op_graph/tensor_scatter_update_proto.h` 使用 `BasicType()+DT_BOOL/DT_STRING` 口径，存在表述差异。 |
| `Where` | AICPU 元信息口径 | 历史 JSON 使用 `opKernelLib=AICPUKernel` 且 `userDefined=False`，与其余 7 个算子的 `CUSTAICPUKernel/True` 口径不同。 |
| `Elu` | 属性口径 | AICPU JSON 仅描述 kernel 路径与 I/O；`op_host/elu_def.cpp` 额外存在 AICore 属性（`alpha/scale/input_scale` 与 AICore config）。 |

> 备注：以上为“跨目录/跨链路口径差异记录”，不影响本次 AICPU JSON->OpDef 冻结迁移的一致性验证（before/after 8 算子全覆盖且字段不缺失）。
