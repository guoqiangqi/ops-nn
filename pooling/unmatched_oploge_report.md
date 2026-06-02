# 无法整改的 OP_LOGE 报告

生成时间: 2026-06-02
整改范围: ops-nn (AvgPool3D, AdaptiveMaxPool3d, AdaptiveAvgPool3d)

## 统计信息

| 指标 | 数量 |
|------|------|
| 扫描总数 | 66 |
| 已整改(可整改) | 35 |
| 无法整改 | 31 |
| 推荐新增错误码 | 4 |

## 各算子统计

| 算子 | 扫描总数 | 可整改 | 无法整改 |
|------|---------|--------|----------|
| avg_pool3_d | 36 | 16 | 20 |
| adaptive_max_pool3d | 22 | 18 | 4 |
| adaptive_avg_pool3d | 8 | 6 | 2 |

## 无法整改列表

### avg_pool3_d

| 文件路径 | 行号 | 原错误消息 | 分类 | 推荐新增错误码 |
|----------|------|------------|------|----------------|
| avg_pool3_d_tiling.cpp | 178 | "json_str is nullptr!" | 空指针检查 | 不推荐新增 |
| avg_pool3_d_tiling.cpp | 681 | "Failed to get core num." | 平台信息错误 | 不推荐新增 |
| avg_pool3_d_tiling.cpp | 685 | "Failed to get ub size." | 平台信息错误 | 不推荐新增 |
| avg_pool_cube_tiling.cpp | 128 | "null compile info" | 空指针检查 | 不推荐新增 |
| avg_pool_cube_tiling.cpp | 133 | "Parse compile value fail" | 配置解析错误 | 不推荐新增 |
| avg_pool_cube_tiling.cpp | 138 | "Parse compile value fail" | 配置解析错误 | 不推荐新增 |
| avg_pool_cube_tiling.cpp | 144 | "get unknown exception, please check compile info json." | 异常处理 | 不推荐新增 |
| avg_pool_cube_tiling.cpp | 254 | "illegal PLATFORM INFO %s: %s" | OP_LOGE_WITHOUT_REPORT | 不在整改范围 |
| avg_pool_cube_tiling.cpp | 473 | "The original range does not meet requirements..." | Tiling匹配错误 | 不推荐新增 |
| avg_pool_cube_tiling.cpp | 479 | "This shape is not covered by any tiling..." | Tiling匹配错误 | 不推荐新增 |
| avg_pool_cube_tiling.cpp | 484 | "failed to get block dim for tiling id %lu" | Tiling内部错误 | 不推荐新增 |
| avg_pool_cube_tiling.cpp | 602 | "compile_info is null" | 空指针检查 | 不推荐新增 |
| avg_pool_cube_tiling.cpp | 606 | "failed to get fmap/out shape" | 空指针检查 | 不推荐新增 |
| avg_pool3_d_infershape.cpp | 106 | "failed to get x shape." | 空指针检查 | 不推荐新增 |
| avg_pool3_d_infershape.cpp | 142 | "failed to get runtime attrs" | 空指针检查 | 不推荐新增 |
| avg_pool3_d_infershape.cpp | 144 | "failed to get pads attrs" | 空指针检查 | 不推荐新增 |
| avg_pool3_d_infershape.cpp | 198 | "failed to get runtime attrs" | 空指针检查 | 不推荐新增 |
| avg_pool3_d_infershape.cpp | 201 | "failed to get strides attrs" | 空指针检查 | 不推荐新增 |
| avg_pool3_d_infershape.cpp | 237 | "failed to get runtime attrs" | 空指针检查 | 不推荐新增 |
| avg_pool3_d_infershape.cpp | 240 | "failed to get ksize attrs" | 空指针检查 | 不推荐新增 |
| avg_pool3_d_infershape.cpp | 328 | "context is null" | 空指针检查 | 不推荐新增 |
| avg_pool3_d_infershape.cpp | 360 | "failed to infer shape for AvgPool3D" | 业务逻辑错误 | 不推荐新增 |
| avgpool_v2.cpp | 146 | "AvgPoolNchw ADD_TO_LAUNCHER_LIST_AICPU failed." | AclNN执行错误 | EZ9903 |
| avgpool_v2.cpp | 194 | "AvgPoolV2 ADD_TO_LAUNCHER_LIST_AICPU failed." | AclNN执行错误 | EZ9903 |
| avgpool_update.cpp | 80 | "InferShape failed." | InferShape错误 | EZ1001 |
| pooling.cpp | 74 | "data type not supports." | AclNN参数错误 | EZ1001 |
| pooling.cpp | 150 | "InferShape failed." | InferShape错误 | EZ1001 |

### adaptive_max_pool3d

| 文件路径 | 行号 | 原错误消息 | 分类 | 推荐新增错误码 |
|----------|------|------------|------|----------------|
| adaptive_max_pool3d_tiling.cpp | 65 | "GetPlatformInfo get corenum <= 0" | 平台信息错误 | 不推荐新增 |
| adaptive_max_pool3d_tiling.cpp | 152 | "Failed to get corenum size" | 平台信息错误 | 不推荐新增 |
| adaptive_max_pool3d_tiling.cpp | 154 | "Failed to get ub size" | 平台信息错误 | 不推荐新增 |
| adaptive_max_pool3d_small_pool_tiling.cpp | 164 | "actual tiling data size %zu > context tiling data size %zu" | Tiling数据错误 | 不推荐新增 |
| adaptive_max_pool3d.cpp | 72 | "outputOut or indicesOut is nullptr." | 空指针检查 | 不推荐新增 |

### adaptive_avg_pool3d

| 文件路径 | 行号 | 原错误消息 | 分类 | 推荐新增错误码 |
|----------|------|------------|------|----------------|
| adaptive_avg_pool3d_tiling.cpp | 321 | "Failed to get core num." | 平台信息错误 | 不推荐新增 |
| adaptive_avg_pool3d_tiling.cpp | 327 | "Failed to get ub size." | 平台信息错误 | 不推荐新增 |
| adaptive_avg_pool3d.cpp | 35 | "AdaptiveAvgPool3dAiCore ADD_TO_LAUNCHER_LIST_AICORE failed." | AclNN执行错误 | EZ9903 |
| adaptive_avg_pool3d.cpp | 58 | "out is nullptr." | 空指针检查 | 不推荐新增 |

## 推荐新增错误码汇总

| 推荐错误码 | 场景 | ErrMessage 建议 | Arglist 建议 | 出现次数 | 优先级 |
|------------|------|-----------------|--------------|----------|--------|
| EZ9903 | AclNN 运行时/执行错误 | "%s" | message | 3 次 | 低 |
| EZ1001 | AclNN 参数错误 | "%s" | message | 2 次 | 低 |
| EZ_TILING_FAIL | Tiling 失败 | "Op [%s] tiling failed. Reason: %s." | op_name, reason | 4 次 | 低 |
| N/A | 空指针检查 | 不推荐新增（不属于参数验证范畴） | - | 10 次 | 不推荐 |
| N/A | 平台信息错误 | 不推荐新增（平台特性） | - | 5 次 | 不推荐 |
| N/A | 业务逻辑错误 | 不推荐新增 | - | 1 次 | 不推荐 |

## 说明

- **空指针检查(10次)**：如"json_str is nullptr"、"failed to get x shape"等，属于内部运行时检查而非用户参数验证，不推荐新增EZ错误码
- **平台信息错误(5次)**：如"Failed to get core num"、"Failed to get ub size"等，属于平台特性获取失败，不推荐新增
- **Tiling匹配/内部错误(4次)**：如"not covered by any tiling"等，属于算子内部Tiling逻辑，不推荐新增
- **AclNN执行错误(3次)**：ADD_TO_LAUNCHER_LIST_AICORE失败，推荐新增EZ9903
- **AclNN参数/InferShape错误(2次)**：推荐新增EZ1001
- **OP_LOGE_WITHOUT_REPORT(1次)**：使用不同宏，不在本次整改范围