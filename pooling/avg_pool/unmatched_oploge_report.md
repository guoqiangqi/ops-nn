# 无法整改的 OP_LOGE 报告 - AvgPool

## 统计信息
- 扫描总数: 52
- 已整改（可整改）: 34
- 无法整改: 18
- 推荐新增错误码: 0（均为空指针检查或Tiling内部错误，不推荐新增）

## 无法整改列表

| 文件路径 | 行号 | 原错误消息 | 分类 | 推荐新增错误码 |
|----------|------|------------|------|----------------|
| op_host/avg_pool_infershape.cpp | 84 | fmap is null. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_infershape.cpp | 115 | Get output failed. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_infershape.cpp | 118 | Get output shape failed. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_infershape.cpp | 143 | Get attrs failed. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_infershape.cpp | 147 | Get fmap failed. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_infershape.cpp | 151 | Get output failed. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_infershape.cpp | 155 | Get ksize failed. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_infershape.cpp | 157 | ksize is null | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_infershape.cpp | 168 | Get strides failed. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_infershape.cpp | 170 | Stride is null. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_infershape.cpp | 181 | Get pads failed. | 空指针检查 | 不推荐新增 |
| op_host/arch35/avg_pool_common_nchw_small_kernel_tiling.cpp | 255 | AvgPool outUbFactorH_ is %ld. | Tiling内部错误 | 不推荐新增 |
| op_host/arch35/avg_pool_common_nchw_small_kernel_tiling.cpp | 268 | AvgPool minInRows is 0. | Tiling内部错误 | 不推荐新增 |
| op_host/arch35/avg_pool_common_nchw_small_kernel_tiling.cpp | 293 | AvgPool outUbFactorW_ is %ld. | Tiling内部错误 | 不推荐新增 |
| op_host/arch35/avg_pool_common_nhwc_small_kernel_tiling.cpp | 284 | MaxPool outUbFactorH_ is %ld. | Tiling内部错误 | 不推荐新增 |
| op_host/arch35/avg_pool_common_nhwc_small_kernel_tiling.cpp | 297 | MaxPool minInRows is 0. | Tiling内部错误 | 不推荐新增 |
| op_host/arch35/avg_pool_common_nhwc_small_kernel_tiling.cpp | 322 | MaxPool outUbFactorW_ is %ld. | Tiling内部错误 | 不推荐新增 |

## 推荐新增错误码汇总

无。无法整改的条目均为空指针检查（不属于参数验证范畴，与参考模板中 "context_ is nullptr" 和 "platformInfo is null" 同类）或 Tiling 内部错误（UB分块因子计算失败，与参考模板中 "内存分配错误" 同类）。
