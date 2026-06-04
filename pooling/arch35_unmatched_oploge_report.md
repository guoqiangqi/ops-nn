# 无法整改的 OP_LOGE 报告

生成时间: 2026-06-04
整改范围: pooling/pool_3d_common/op_host/arch35, pooling/adaptive_pool3d_common/op_host/arch35

## 统计信息

| 指标 | 数量 |
|------|------|
| 扫描总数 | 35 |
| 已整改 | 15 |
| 无法整改 | 20 |
| 推荐新增错误码 | 0 |

## 无法整改列表

### pool_3d_common/op_host/arch35 (9处，全部无法整改)

| 文件路径 | 行号 | 原错误消息 | 分类 | 推荐新增错误码 |
|----------|------|------------|------|----------------|
| pool_3d_ncdhw_small_kernel_tiling.cpp | 337 | Pool3D outUbFactorH_ is %ld. | Tiling内部UB分块错误 | 不推荐新增 |
| pool_3d_ncdhw_small_kernel_tiling.cpp | 351 | Pool3D minInDepths or minInRows is smaller than 0. | Tiling内部值错误 | 不推荐新增 |
| pool_3d_ncdhw_small_kernel_tiling.cpp | 375 | Pool3D outUbFactorW_ is %ld. | Tiling内部UB分块错误 | 不推荐新增 |
| pool_3d_ncdhw_small_kernel_tiling.cpp | 391 | Pool3D maxInRows or maxInCols is smaller than 1. | Tiling内部值错误 | 不推荐新增 |
| pool_3d_ncdhw_small_kernel_tiling.cpp | 416 | Pool3D outUbFactorD_ is %ld. | Tiling内部UB分块错误 | 不推荐新增 |
| pool_3d_small_kernel_ndhwc_tiling.cpp | 308 | MaxPool outUbFactorD_ is %ld. input bufferSize:%ld | Tiling内部UB分块错误 | 不推荐新增 |
| pool_3d_small_kernel_ndhwc_tiling.cpp | 343 | MaxPool outUbFactorH_ is %ld. | Tiling内部UB分块错误 | 不推荐新增 |
| pool_3d_small_kernel_ndhwc_tiling.cpp | 358 | MaxPool minInRows is 0. | Tiling内部值错误 | 不推荐新增 |
| pool_3d_small_kernel_ndhwc_tiling.cpp | 383 | MaxPool outUbFactorW_ is %ld. | Tiling内部UB分块错误 | 不推荐新增 |

### adaptive_pool3d_common/op_host/arch35 (11处无法整改)

| 文件路径 | 行号 | 原错误消息 | 分类 | 推荐新增错误码 |
|----------|------|------------|------|----------------|
| adaptive_pool3d_tiling.cpp | 178 | compile info is null | 空指针检查 | 不推荐新增 |
| adaptive_max_pool3d_para_tiling.cpp | 226 | AdaptiveMaxPool3dParaPoolTiling init ubfactor failed | Tiling内部错误 | 不推荐新增 |
| adaptive_max_pool3d_para_tiling.cpp | 230 | AdaptiveMaxPool3dParaPoolTiling search ubfactor failed | Tiling内部错误 | 不推荐新增 |
| adaptive_max_pool3d_para_tiling.cpp | 234 | AdaptiveMaxPool3dParaPoolTiling search outer failed | Tiling内部错误 | 不推荐新增 |
| adaptive_avg_pool3d_para_tiling.cpp | 245 | AdaptiveAvgPool3dParaPoolTiling init ubfactor failed | Tiling内部错误 | 不推荐新增 |
| adaptive_avg_pool3d_para_tiling.cpp | 249 | AdaptiveAvgPool3dParaPoolTiling search ubfactor failed | Tiling内部错误 | 不推荐新增 |
| adaptive_avg_pool3d_para_tiling.cpp | 255 | AdaptiveAvgPool3dParaPoolTiling search outer failed | Tiling内部错误 | 不推荐新增 |
| adaptive_avg_pool3d_para_tiling.cpp | 275 | tilingData is null | 空指针检查 | 不推荐新增 |

## 无法整改分类汇总

| 分类 | 数量 | 说明 |
|------|------|------|
| Tiling内部错误（UB分块/搜索/初始化） | 16 | 算子内部Tiling计算逻辑错误，不属于参数验证范畴 |
| 空指针检查 | 2 | OP_CHECK_NULL/OP_CHECK_IF(nullptr) 类检查 |
| Tiling内部值错误（minInRows/outUbFactor等） | 9 | Tiling内部计算的中间值异常，不属于参数验证范畴 |

## 推荐新增错误码汇总

本次整改无需推荐新增错误码。所有无法整改的OP_LOGE均为Tiling内部错误或空指针检查，不属于参数验证范畴。