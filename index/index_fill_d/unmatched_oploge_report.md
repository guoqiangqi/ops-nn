# 无法整改的 OP_LOGE 报告 - index_fill_d

## 统计信息
- 扫描总数: 13
- 已整改: 9
- 无法整改: 4
- 推荐新增错误码: 3

## 无法整改列表

| 文件路径 | 行号 | 原错误消息 | 分类 | 推荐新增错误码 |
|----------|------|------------|------|----------------|
| op_api/index_fill.cpp | 61 | "IndexFillDAiCore ADD_TO_LAUNCHER_LIST_AICORE failed." | AclNN 运行时错误 | EZ9903 |
| op_api/index_fill.cpp | 85 | "IndexFillAiCore ADD_TO_LAUNCHER_LIST_AICORE failed." | AclNN 运行时错误 | EZ9903 |
| op_api/index_fill.cpp | 98 | "InplaceIndexFillAiCore ADD_TO_LAUNCHER_LIST_AICORE failed." | AclNN 运行时错误 | EZ9903 |
| op_host/arch35/index_fill_d_tiling.cpp | 92 | "Get the size of dtype failed, please check." | 系统内部错误 | 不推荐新增 |

## 推荐新增错误码汇总

| 推荐错误码 | 场景 | ErrMessage 建议 | 出现次数 |
|------------|------|-----------------|----------|
| EZ9903 | ADD_TO_LAUNCHER_LIST_AICORE 失败 | "%s ADD_TO_LAUNCHER_LIST_AICORE failed." | 3 次 |
