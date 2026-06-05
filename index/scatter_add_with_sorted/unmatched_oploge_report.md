# 无法整改的 OP_LOGE 报告 - scatter_add_with_sorted

## 统计信息
- 扫描总数: 28
- 已整改: 18
- 无法整改: 10
- 推荐新增错误码: 1

## 无法整改列表

| 文件路径 | 行号 | 原错误消息 | 分类 | 推荐新增错误码 |
|----------|------|------------|------|----------------|
| op_host/scatter_add_with_sorted_tiling.cpp | 95 | "tilingContext is nullptr." | 内部错误（空指针） | 不推荐新增 |
| op_host/scatter_add_with_sorted_tiling.cpp | 115 | "tilingContext inputshape or outputshape is nullptr." | 内部错误（空指针） | 不推荐新增 |
| op_host/scatter_add_with_sorted_tiling.cpp | 355 | "Failed to get ub size." | 系统内部错误 | 不推荐新增 |
| op_host/op_api/scatter_add_with_sorted.cpp | 35 | "only support ASCEND910B, ASCEND910_93 and ASCEND950" | SOC版本不支持 | 不推荐新增 |
| op_host/op_api/scatter_add_with_sorted.cpp | 44 | "ADD_TO_LAUNCHER_LIST_AICORE failed." | AclNN 运行时错误 | EZ9903 |
| op_host/scatter_add_with_sorted_tiling_base.cpp | 60 | "fail to get platform info" | 系统内部错误 | 不推荐新增 |
| op_host/scatter_add_with_sorted_tiling_base.cpp | 63 | "fail to get coreNum." | 系统内部错误 | 不推荐新增 |
| op_host/scatter_add_with_sorted_tiling_base.cpp | 129 | "get indicesDtype size fail." | 系统内部错误 | 不推荐新增 |
| op_host/scatter_add_with_sorted_tiling_base.cpp | 142 | "get posDtype size fail." | 系统内部错误 | 不推荐新增 |
| op_host/scatter_add_with_sorted_tiling_base.cpp | 153 | "get dataType size fail." | 系统内部错误 | 不推荐新增 |

## 推荐新增错误码汇总

| 推荐错误码 | 场景 | ErrMessage 建议 | 出现次数 |
|------------|------|-----------------|----------|
| EZ9903 | ADD_TO_LAUNCHER_LIST_AICORE 失败 | "%s ADD_TO_LAUNCHER_LIST_AICORE failed." | 1 次 |
