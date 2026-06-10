# 无法整改的 OP_LOGE 报告 - AvgPoolV2

## 统计信息
- 扫描总数: 62
- 已整改（可整改）: 45
- 无法整改: 17
- 推荐新增错误码: 0（均为空指针检查，不推荐新增）

## 无法整改列表

| 文件路径 | 行号 | 原错误消息 | 分类 | 推荐新增错误码 |
|----------|------|------------|------|----------------|
| op_host/avg_pool_v2_infershape.cpp | 118 | fmap is null. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_v2_infershape.cpp | 137 | Get output failed. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_v2_infershape.cpp | 140 | Get shapeOut failed. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_v2_infershape.cpp | 164 | Get attrs failed. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_v2_infershape.cpp | 168 | Get fmap failed. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_v2_infershape.cpp | 172 | Get output failed. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_v2_infershape.cpp | 176 | Get ksize failed. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_v2_infershape.cpp | 178 | ksize is null | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_v2_infershape.cpp | 189 | Get strides failed. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_v2_infershape.cpp | 191 | Stride is null. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_v2_infershape.cpp | 203 | Get data format failed. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_v2_infershape.cpp | 205 | data format is null. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_v2_infershape.cpp | 213 | Get pads failed. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_v2_infershape.cpp | 215 | pads is null. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_v2_infershape.cpp | 229 | Get global pooling failed. | 空指针检查 | 不推荐新增 |
| op_host/avg_pool_v2_infershape.cpp | 233 | Get ceil mode failed. | 空指针检查 | 不推荐新增 |

## 推荐新增错误码汇总

无。无法整改的条目均为空指针检查（不属于参数验证范畴，与参考模板中 "context_ is nullptr" 和 "platformInfo is null" 同类）。
