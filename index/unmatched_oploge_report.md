# 无法整改的 OP_LOGE / VECTOR_INNER_ERR_REPORT_TILIING 报告

生成时间: 2026-06-05
整改范围: ops-nn/index/scatter_add, scatter_sub, sparse_to_dense, linear_index_v2

## 统计信息

| 指标 | scatter_add | scatter_sub | sparse_to_dense | linear_index_v2 | 合计 |
|------|------------|-------------|-----------------|-----------------|------|
| 扫描总数 | 40 | 0 | 19 | 7 | 66 |
| 已整改（可整改） | 13 | 0 | 14 | 2 | 29 |
| 无法整改 | 27 | 0 | 5 | 5 | 37 |
| 推荐新增错误码 | 0 | 0 | 0 | 0 | 0 |

**scatter_sub**: 无 OP_LOGE 或 VECTOR_INNER_ERR_REPORT_TILIING 调用，无需整改。

## 无法整改分类统计

| 分类 | scatter_add | sparse_to_dense | linear_index_v2 | 合计 | 推荐新增错误码 |
|------|------------|----------------|-----------------|------|----------------|
| 平台信息获取失败 | 2 | 2 | 2 | 6 | 不推荐新增 |
| 平台核心数/配置错误 | 1 | 0 | 1 | 2 | 不推荐新增 |
| 平台UB大小限制 | 1 | 1 | 1 | 3 | 不推荐新增 |
| 平台配置值检查（compile info） | 14 | 0 | 0 | 14 | 不推荐新增 |
| 内部数据类型大小计算失败 | 4 | 1 | 0 | 5 | 不推荐新增 |
| Tiling计算失败（业务逻辑） | 6 | 0 | 1 | 7 | 不推荐新增 |
| 系统运行时内存配置失败 | 1 | 1 | 0 | 2 | 不推荐新增 |
| 函数调用包装（内部已有具体错误） | 2 | 2 | 0 | 4 | 不推荐新增 |
| 内部空指针检查 | 0 | 0 | 1 | 1 | 不推荐新增 |
| **合计** | **27** | **5** | **5** | **37** | **不推荐新增** |

## scatter_add 无法整改列表

| 文件路径 | 行号 | 原宏类型 | 原错误消息 | 分类 | 推荐新增错误码 |
|----------|------|----------|------------|------|----------------|
| op_host/arch35/scatter_add_tiling_base.cpp | 132 | OP_LOGE | "get indicesType size fail." | 内部数据类型大小计算失败 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling_base.cpp | 144 | OP_LOGE | "fail to get platform info" | 平台信息获取失败 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling_base.cpp | 148 | OP_LOGE | "fail to get coreNum." | 平台核心数配置错误 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling_base.cpp | 160 | OP_LOGE | "ub size less than Dcache Size. please check" | 平台UB大小限制 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling_base.cpp | 194 | OP_LOGE | "update shape check failed." | 函数调用包装（内部已有具体错误） | 不推荐新增 |
| op_host/arch35/scatter_add_tiling_base.cpp | 197 | OP_LOGE | "input dtype check failed." | 函数调用包装（内部已有具体错误） | 不推荐新增 |
| op_host/arch35/scatter_add_tiling_base.cpp | 233 | OP_LOGE | "get indicesDtype size fail." | 内部数据类型大小计算失败 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling_base.cpp | 243 | OP_LOGE | "get dataType size fail." | 内部数据类型大小计算失败 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling_base.cpp | 570 | OP_LOGE | "get dataType size fail." | 内部数据类型大小计算失败 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling_base.cpp | 834 | OP_LOGE | "ScatterAddDeterministicTiling fail." | Tiling计算失败-业务逻辑 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling_base.cpp | 844 | OP_LOGE | "TilingCopyCompute fail." | Tiling计算失败-业务逻辑 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling_base.cpp | 852 | OP_LOGE | "TilingSimdNotSupportAtomicAddCompute fail." | Tiling计算失败-业务逻辑 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling_base.cpp | 857 | OP_LOGE | "TilingSimdSupportAtomicAddSortCompute fail." | Tiling计算失败-业务逻辑 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling_base.cpp | 861 | OP_LOGE | "TilingSimdSupportAtomicAddCompute fail." | Tiling计算失败-业务逻辑 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling_base.cpp | 868 | OP_LOGE | "TilingSimtSort fail." | Tiling计算失败-业务逻辑 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling_base.cpp | 939 | OP_LOGE | "SetLocalMemorySize ubSize = %lu failed." | 系统运行时内存配置失败 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling.cpp | 57 | OP_LOGE | "half_ub_size = 0 is not support" | 平台配置值检查 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling.cpp | 59 | OP_LOGE | "var_size = 0 is not support" | 平台配置值检查 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling.cpp | 61 | OP_LOGE | "indices_size = 0 is not support" | 平台配置值检查 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling.cpp | 94 | OP_LOGE | "var_size = 0 is not support" | 平台配置值检查 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling.cpp | 96 | OP_LOGE | "indices_size = 0 is not support" | 平台配置值检查 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling.cpp | 98 | OP_LOGE | "var_ub_size = 0 is not support" | 平台配置值检查 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling.cpp | 100 | OP_LOGE | "indices_ub_size = 0 is not support" | 平台配置值检查 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling.cpp | 103 | OP_LOGE | "var_data_each_block = 0 is not support" | 平台配置值检查 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling.cpp | 160 | OP_LOGE | "half_ub_size = 0 is not support" | 平台配置值检查 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling.cpp | 162 | OP_LOGE | "core_num = 0 is not support" | 平台配置值检查 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling.cpp | 164 | OP_LOGE | "indices_size = 0 is not support" | 平台配置值检查 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling.cpp | 166 | OP_LOGE | "var_data_each_block = 0 is not support" | 平台配置值检查 | 不推荐新增 |
| op_host/arch35/scatter_add_tiling.cpp | 246 | OP_LOGE | "core_num, ub_size, var_size, indices_size must be greater to 0..." | 平台配置值检查 | 不推荐新增 |

## sparse_to_dense 无法整改列表

| 文件路径 | 行号 | 原宏类型 | 原错误消息 | 分类 | 推荐新增错误码 |
|----------|------|----------|------------|------|----------------|
| op_host/sparse_to_dense_tiling.cpp | 73 | OP_LOGE | "ub size less than Dcache Size" | 平台UB大小限制 | 不推荐新增 |
| op_host/sparse_to_dense_tiling.cpp | 122 | OP_LOGE | "input dtype check failed." | 函数调用包装（内部已有具体错误） | 不推荐新增 |
| op_host/sparse_to_dense_tiling.cpp | 125 | OP_LOGE | "input shape check failed." | 函数调用包装（内部已有具体错误） | 不推荐新增 |
| op_host/sparse_to_dense_tiling.cpp | 213 | OP_LOGE | "get valuesTypeSize size fail." | 内部数据类型大小计算失败 | 不推荐新增 |
| op_host/sparse_to_dense_tiling.cpp | 297 | OP_LOGE | "SetLocalMemorySize ubSize = %ld failed." | 系统运行时内存配置失败 | 不推荐新增 |
| op_host/sparse_to_dense_tiling.cpp | 341 | OP_LOGE | "Failed to get core num." | 平台信息获取失败 | 不推荐新增 |
| op_host/sparse_to_dense_tiling.cpp | 346 | OP_LOGE | "Failed to get ub size." | 平台信息获取失败 | 不推荐新增 |

## linear_index_v2 无法整改列表

| 文件路径 | 行号 | 原宏类型 | 原错误消息 | 分类 | 推荐新增错误码 |
|----------|------|----------|------------|------|----------------|
| op_host/linear_index_v2_tiling.cpp | 105 | OP_LOGE | "tilingContext is nullptr" | 内部空指针检查 | 不推荐新增 |
| op_host/linear_index_v2_tiling.cpp | 153 | OP_LOGE | "coreNum in common must greater than 0." | 平台核心数配置错误 | 不推荐新增 |
| op_host/linear_index_v2_tiling.cpp | 160 | OP_LOGE | "ub size %lu is less than 1024" | 平台UB大小限制 | 不推荐新增 |
| op_host/linear_index_v2_tiling.cpp | 231 | OP_LOGE | "tiling init fail" | Tiling计算失败-业务逻辑 | 不推荐新增 |
| op_host/linear_index_v2_tiling.cpp | 252 | OP_LOGE | "Failed to get ub size." | 平台信息获取失败 | 不推荐新增 |

## 推荐新增错误码汇总

所有无法整改的OP_LOGE均属于平台特性、内部系统错误或业务逻辑错误，**不推荐新增错误码**。