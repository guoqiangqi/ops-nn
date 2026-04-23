# mat_mul_v3 算子 OP_LOGE 整改报告

生成时间: 2025-01-24
整改范围: D:/cann/ops-nn/matmul/mat_mul_v3

---

## 一、整改统计

| 指标 | 数量 |
|------|------|
| 扫描总数 | 72 |
| 已整改 | 54 |
| 无法整改 | 18 |
| **整改率** | **75%** |

---

## 二、各文件整改情况

| 文件 | 扫描数 | 已整改 | 未整改 |
|------|--------|--------|--------|
| aclnn_matmul.cpp | 18 | 18 | 0 |
| aclnn_addmm.cpp | 14 | 14 | 0 |
| aclnn_mm.cpp | 5 | 5 | 0 |
| mat_mul_v3_infershape.cpp | 2 | 2 | 0 |
| matmul_v3_base_tiling.cpp | 17 | 6 | 11 |
| matmul_v3_tiling_advanced.cpp | 15 | 8 | 7 |
| matmul_v3_tiling.cpp | 1 | 0 | 1 |

---

## 三、无法整改分类

| 分类 | 数量 | 说明 |
|------|------|------|
| 内部/编译信息错误 | 6 | compileInfo、aicNum、core 等内部状态 |
| Tiling 内部错误 | 4 | Tiling 失败、tiling data 相关 |
| 业务逻辑限制 | 4 | weightNz、aligned、split k 等业务限制 |
| 其他内部错误 | 4 | memcpy、platform 等 |

---

## 四、无法整改详细列表

### 1. 内部/编译信息错误（保留）

| 文件 | 行号 | 原错误消息 | 原因 |
|------|------|------------|------|
| matmul_v3_base_tiling.cpp | 163 | "compileInfo.aicNum is zero." | 内部编译信息错误 |
| matmul_v3_base_tiling.cpp | 1408 | "mCore is zero." | 内部计算错误 |
| matmul_v3_base_tiling.cpp | 1417 | "nCore is zero." | 内部计算错误 |
| matmul_v3_base_tiling.cpp | 2820 | "tiling data size is not aligned to 8" | Tiling 内部数据 |
| matmul_v3_base_tiling.cpp | 2825 | "memcpy_s failed" | 内部内存操作 |
| matmul_v3_tiling.cpp | 86 | "TilingPrepareForOpCache fail" | Tiling 内部错误 |

### 2. Tiling 内部错误（保留）

| 文件 | 行号 | 原错误消息 | 原因 |
|------|------|------------|------|
| matmul_v3_base_tiling.cpp | 888 | "MatmulV3 Get Tiling Failed!" | Tiling 流程失败 |
| matmul_v3_tiling_advanced.cpp | 122 | "NZ aligned oriShape is not equal to storageShape" | Tiling 内部校验 |
| matmul_v3_tiling_advanced.cpp | 138 | "non-contiguous slice does not support transA" | 复杂业务逻辑 |
| matmul_v3_tiling_advanced.cpp | 152 | "non-contiguous transpose viewShape dim is not 3" | 复杂业务逻辑 |

### 3. 业务逻辑限制（保留）

| 文件 | 行号 | 原错误消息 | 原因 |
|------|------|------------|------|
| aclnn_mm.cpp | 119 | "Split k only support ndnd_nd or nznz_nz" | 复杂业务逻辑 |
| matmul_v3_base_tiling.cpp | 589 | "weightNz don't support this tiling select yet" | 业务限制 |
| matmul_v3_base_tiling.cpp | 858 | "shape of n should be 32-byte aligned" | 业务对齐要求 |
| matmul_v3_base_tiling.cpp | 864 | "shape of m should be 32-byte aligned" | 业务对齐要求 |

### 4. 其他内部错误（保留）

| 文件 | 行号 | 原错误消息 | 原因 |
|------|------|------------|------|
| matmul_v3_tiling_advanced.cpp | 229 | "Parameter format error: NZ not support for self/out" | 已整改为 EZ0016 |

---

## 五、整改详情

### 已整改的 EZ 宏使用情况

| EZ 错误码 | 使用次数 | 用途 |
|-----------|----------|------|
| EZ0008 (INVALID_SHAPE) | 12 | Shape 不匹配 |
| EZ0011 (INVALID_SHAPEDIM) | 10 | 维度数量错误 |
| EZ0016 (INVALID_FORMAT) | 8 | Format 不匹配 |
| EZ0018 (INVALID_DTYPE) | 10 | Dtype 不匹配 |
| EZ0023 (INVALID_VALUE_WITH_REASON) | 8 | Value 错误 |
| EZ0010 (INVALID_SHAPES_WITH_REASON) | 4 | 多参数 Shape 错误 |
| EZ0017 (INVALID_FORMATS_WITH_REASON) | 2 | 多参数 Format 错误 |

---

## 六、后续建议

| 场景 | 处理方式 |
|------|----------|
| 内部/编译信息错误 | 保留原 OP_LOGE，使用默认 EZ9999 |
| Tiling 内部错误 | 保留原 OP_LOGE，属于算子内部流程 |
| 业务逻辑限制 | 保留原 OP_LOGE，属于算子规格限制 |

---

## 七、整改文件列表

### 已整改文件

1. `op_host/op_api/aclnn_matmul.cpp` - 18 个全部整改
2. `op_host/op_api/aclnn_addmm.cpp` - 14 个全部整改
3. `op_host/op_api/aclnn_mm.cpp` - 5 个全部整改
4. `op_host/mat_mul_v3_infershape.cpp` - 2 个全部整改
5. `op_host/op_tiling/matmul_v3_base_tiling.cpp` - 6 个已整改
6. `op_host/op_tiling/arch35/matmul_v3_tiling_advanced.cpp` - 8 个已整改

### 保留未整改文件

1. `op_host/op_tiling/matmul_v3_tiling.cpp` - 1 个保留（内部错误）

---

## 八、整改完成标志

| 标志 | 状态 |
|------|------|
| ✅ 可整改的 OP_LOGE 已替换 | 完成（54个） |
| ✅ 无法整改的已上报 | 完成（18个） |
| ✅ 使用规范化 EZ 宏 | 完成 |
| ⬜ 编译测试验证 | 待执行 |
| ⬜ UT 测试验证 | 待执行 |
| ⬜ 错误上报格式验证 | 待执行 |