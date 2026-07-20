# Tiling 变量含义表

> 算子：dynamic_quant_update_scatter
> 平台：DAV_3510 / ASCEND950（arch35 regbase 路径，core_count=72，ub_size=248KB）
> 数据来源：tiling 源码变量提取（op_host/dynamic_quant_update_scatter_tiling.cpp、op_host/dynamic_quant_update_scatter_tiling_arch35.cpp、op_kernel/arch35/dynamic_quant_update_scatter.cpp）

| tiling_var | semantic_name | category | source | type | desc |
|------------|--------------|----------|--------|------|------|
| `inputs.varShape` | var_shape | input_variable | arch35.cpp:176 | int[] | var（待原地更新的 int8 量化 cache）的原始 shape，rank 须 >= 3 |
| `inputs.varScaleShape` | var_scale_shape | input_variable | arch35.cpp:177 | int[] | var_scale 的原始 shape，rank 与 var 相同且末维为 1 |
| `inputs.indicesShape` | indices_shape | input_variable | arch35.cpp:178 | int[] | indices 的原始 shape，rank 为 1 或 2；rank 为 2 时末维须为 2 |
| `inputs.updatesShape` | updates_shape | input_variable | arch35.cpp:179 | int[] | updates（待量化写入的浮点数据）的原始 shape，rank 与 var 相同 |
| `inputs.smoothScalesShape` | smooth_scales_shape | input_variable | arch35.cpp:204 | int[] | 可选输入 smooth_scales 的原始 shape，须为 rank 1 且元素数等于 originalLastDim |
| `inputs.indicesRank` | indices_shape_rank | input_variable | arch35.cpp:187 | int | indices 的 rank（1 或 2），写入 tiling data 的 indicesShapeRank 字段供 kernel 选择索引解码方式 |
| `inputs.originalLastDim` | updates_shape_last_dim | input_variable | arch35.cpp:201 | int | updates 原始 shape 的最后一维，即每个动态量化行的长度 |
| `varDesc->GetDataType()` | var_dtype | input_variable | arch35.cpp:220 | enum | var 的 dtype，固定须为 int8 |
| `varScaleDesc->GetDataType()` | var_scale_dtype | input_variable | arch35.cpp:220 | enum | var_scale 的 dtype，固定须为 float32 |
| `indicesDtype` | indices_dtype | input_variable | arch35.cpp:218 | enum | indices 的 dtype，取值 int32 或 int64；映射 kernel 模板参数 DTYPE_INDICES |
| `updatesDtype` | updates_dtype | input_variable | arch35.cpp:219 | enum | updates 的 dtype，取值 float16 或 bfloat16；映射 kernel 模板参数 DTYPE_UPDATES |
| `smoothDesc->GetDataType()` | smooth_scales_dtype | input_variable | arch35.cpp:228 | enum | smooth_scales 的 dtype，须与 updates dtype 一致 |
| `axis` | axis_attr | input_variable | arch35.cpp:158 | int | scatter 轴属性，负值按 rank 归一化；归一化后须落在 [1, rank-2] |
| `reduceValue` | reduce_attr | input_variable | arch35.cpp:151 | enum | reduce 属性字符串，取值 "update" / "none" / ""；仅做校验，不驱动分支 |
| `smooth_scales_present` | smooth_scales_present | caller_option | arch35.cpp:202 (GetOptionalInputShape) / kernel:35 | bool | 调用者是否传入可选输入 smooth_scales；tiling 侧编码为 inputs.hasSmoothScales，kernel 侧表现为 smoothScales 指针是否为空，决定模板第三参数 false/true |
| `compileInfo->isRegbase` | is_regbase_soc | internal_variable | tiling.cpp:758（置位于 tiling.cpp:789） | bool | 平台信号：TilingParse 阶段由 IsRegbaseSocVersion 按 soc 版本置位，为真则委派 regbase tiling；目标平台 ASCEND950 代入为 true |
| `inputs.hasSmoothScales` | has_smooth_scales | internal_variable | arch35.cpp:74（置位于 arch35.cpp:207） | bool | smooth_scales 是否存在在 tiling 层的编码，为 caller_option smooth_scales_present 的内部表示；影响 ubBytesPerElement |
| `inputs.coreNum` | platform_core_num | internal_variable | arch35.cpp:134 | int | 平台 AIV 核数，运行时由 PlatformAscendC::GetCoreNumAiv 取得；目标平台为 72 |
| `inputs.ubSize` | platform_ub_size | internal_variable | arch35.cpp:137 | int | 平台 UB 总字节数，目标平台为 248KB；参与 tileElements 计算 |
| `inputs.updateDtypeSize` | updates_dtype_size | internal_variable | arch35.cpp:225 | int | updates dtype 的字节数，由 GetSizeByDataType(updatesDtype) 得出；fp16/bf16 均为 2 |
| `inputs.varElements` | var_element_count | internal_variable | arch35.cpp:194 | int | var 的总元素数，由 ShapeSize(varShape) 累乘得出 |
| `inputs.varScaleElements` | var_scale_element_count | internal_variable | arch35.cpp:195 | int | var_scale 的总元素数，须等于 varElements / originalLastDim |
| `inputs.updatesElements` | updates_element_count | internal_variable | arch35.cpp:197 | int | updates 的总元素数，参与 totalSegments 计算 |
| `inputs.smoothScalesElements` | smooth_scales_element_count | internal_variable | arch35.cpp:205 | int | smooth_scales 的总元素数，须等于 originalLastDim |
| `inputs.var4d` | var_merged_4d | internal_variable | arch35.cpp:62（填充于 arch35.cpp:261） | struct | var 围绕 axis 合并出的 (batch, head, axis, tail) 四维；tail 须 32 元素对齐 |
| `inputs.updates4d` | updates_merged_4d | internal_variable | arch35.cpp:63（填充于 arch35.cpp:262） | struct | updates 围绕 axis 合并出的 (batch, head, axis, tail) 四维 |
| `quantReptNum` | quant_repeat_num | internal_variable | arch35.cpp:297 | int | 每组内的量化段数 = updates4d.tail / originalLastDim |
| `totalSegments` | total_quant_segments | internal_variable | arch35.cpp:298 | int | 总量化段数 = updatesElements / originalLastDim |
| `totalGroups` | total_groups | internal_variable | arch35.cpp:302 | int | 多核切分的总组数 = totalSegments / quantReptNum |
| `eachCoreGroups` | each_core_groups | internal_variable | arch35.cpp:304 | int | 每核处理组数 = CeilDiv(totalGroups, coreNum)，写入 tiling data 的 eachCoreBsNum |
| `usedCoreNum` | used_core_num | internal_variable | arch35.cpp:305 | int | 实际使用核数 = CeilDiv(totalGroups, eachCoreGroups)，用于 SetBlockDim |
| `lastCoreGroups` | last_core_groups | internal_variable | arch35.cpp:306 | int | 尾核处理组数 = totalGroups - eachCoreGroups * (usedCoreNum - 1) |
| `ubBytesPerElement` | ub_bytes_per_element | internal_variable | arch35.cpp:308 | int | 单元素 UB 开销 = updateDtypeSize + 1 + (hasSmoothScales ? updateDtypeSize : 0)，无 smooth 为 3、有 smooth 为 5 |
| `tileElements` | tile_elements | internal_variable | arch35.cpp:310 | int | 单次内循环处理元素数，由 UB 容量算得后 clamp 到 originalLastDim 并 64 对齐，写入 tiling data 的 innerLoopEle |
| `tilingKey` | tiling_key | internal_variable | framework_api（`context->SetTilingKey()` @ arch35.cpp:354） | int | 框架 API 管理的 tiling key，regbase 路径恒为 TILING_KEY_REGBASE=0，kernel 侧无 key dispatch |

## 关键常量

| 常量 | 值 | 定义位置 |
|------|-----|---------|
| `INDICES_RANK_ONE` | 1 | arch35.cpp:41 |
| `INDICES_RANK_TWO` | 2 | arch35.cpp:42 |
| `BYTES_PER_BLOCK` | 32 | arch35.cpp:43 |
| `VECTOR_LENGTH_FP32` | 64 | arch35.cpp:44 |
| `UB_RESERVED_BYTES` | 16 * 1024 | arch35.cpp:45 |
| `WORKSPACE_BYTES` | 32 * 1024 * 1024 | arch35.cpp:46 |
| `TILING_KEY_REGBASE` | 0 | arch35.cpp:47 |

## 说明

- 目标平台 Ascend950 走 regbase tiling：入口 `TilingForDynamicQuantUpdateScatter`(tiling.cpp:752) 在 `compileInfo->isRegbase == true`(tiling.cpp:758) 时委派给 `Tiling4DynamicQuantUpdateScatterRegbase`(arch35.cpp:364)。
- regbase tiling 无 mode 分支，`FillTilingData` 恒 `SetTilingKey(TILING_KEY_REGBASE)`(arch35.cpp:354)，故 tiling 侧只有一个 T 分支。
- kernel `op_kernel/arch35/dynamic_quant_update_scatter.cpp` 为单入口（Scout-K 判定 pattern C，0 条 key），唯一 dispatch 分支是 `smoothScales == nullptr`(kernel:35) 决定 `DynamicQuantUpdateScatterRegbase<DTYPE_INDICES, DTYPE_UPDATES, false/true>` 的模板实例化，对应 K1 / K2 两条路径。
- `inputs.hasSmoothScales`(tiling 侧) 与 `smoothScales`(kernel 侧指针) 是同一 caller_option `smooth_scales_present` 在两层的编码，故两者同时出现在 conditions 中。
