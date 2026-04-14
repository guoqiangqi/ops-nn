# Relu6 迭代一汇合验证报告

## 验证信息
- 验证时间: 2026-04-14
- 迭代阶段: 迭代一（float16 单核骨架）
- 验证类型: 开发联调
- 算子名称: Relu6
- 目标芯片: Ascend950 (DAV_3510 / arch35)

## 状态: ✅通过

## 检查项

| 检查项 | 结果 | 说明 |
|--------|------|------|
| 代码一致性 | 通过 | TilingData 结构一致；Kernel 参数一致；ACLNN 签名一致；dtype 支持列表一致 |
| CMake 构建链 | 通过 | op_host/op_kernel/op_api CMakeLists.txt 配置完整，arch35 架构选择正确 |
| UT 覆盖 | 通过 (15/15) | UT 编译通过，15 个用例全部通过 |
| ST Mock 验证 | 通过 (7/7) | 7 个 Mock 用例全部通过，CPU Golden 自测正确 |
| Kernel 穿刺 | 代码完成/待 NPU 验证 | 代码已实现，环境无 ASC 编译器和 NPU 设备，仅 Mock 代码完成 |
| P1 Bug 修复 | 已修复 | InitBuffer(outputQueue, 2, ...) |

## 详细检查分析

### 1. 代码一致性检查

#### 1.1 TilingData 结构匹配: ✅通过

| 对比维度 | 来源 | 结果 |
|----------|------|------|
| TilingData 字段定义 | `op_kernel/arch35/relu6_tiling_data.h` | `totalNum`, `blockFactor`, `ubFactor` (3x int64_t) |
| Tiling 代码填充 | `op_host/arch35/relu6_tiling.cpp` | 正确设置 totalNum/blockFactor/ubFactor |
| Kernel 代码读取 | `op_kernel/arch35/relu6.h` | 正确读取全部 3 个字段 |

**Tiling 分发逻辑验证**:
- `blockFactor = CeilDiv(totalNum, coreNum)` -- 正确
- `usedCoreNum = CeilDiv(totalNum, blockFactor)` -- 正确
- `ubFactor = FloorAlign(FloorDiv(ubSize / typeSize, BUFFER_NUM=3), ubBlockSize)` -- 正确

#### 1.2 ACLNN 接口签名: ✅通过

**L2 API (aclnn_relu6.h/cpp)**:
- `aclnnRelu6GetWorkspaceSize(x, y, workspaceSize, executor)` -- 与设计文档完全一致
- `aclnnRelu6(workspace, workspaceSize, executor, stream)` -- 与设计文档完全一致
- 两段式调用流程: CREATE_EXECUTOR -> CheckParams -> HasEmptyTensor -> Contiguous -> l0op::Relu6 -> ViewCopy -> GetWorkspaceSize -- 符合标准流程

**L0 API (relu6.h/cpp)**:
- 实际签名: `Relu6(x, executor)` -- 输出 Tensor 在 L0 内部通过 `executor->AllocTensor` 分配
- L2 调用方式: `l0op::Relu6(xContiguous, uniqueExecutor.get())` -- 与实际签名一致

**L0 Kernel 注册**:
- `ADD_TO_LAUNCHER_LIST_AICORE(Relu6, OP_INPUT(x), OP_OUTPUT(out))` -- 正确
- 与 Kernel 入口函数名 `relu6` 匹配（对应 `ExtendCfgInfo("opFile.value", "relu6_arch35")`）

#### 1.3 Kernel 入口函数参数: ✅通过

```cpp
// op_kernel/relu6_arch35.cpp: 核函数入口
__global__ __aicore__ void relu6(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
```
- 参数顺序: input -> output -> workspace -> tiling -- 符合 registry-invoke 标准
- TilingData 注册: `REGISTER_TILING_DEFAULT(Relu6TilingData)` -- 与 Tiling 代码一致
- TilingKey 模板: `ASCENDC_TPL_SEL_PARAM(context, dType)` -- 与 TilingKey 定义一致

#### 1.4 TilingKey 定义: ✅通过

| 对比项 | 设计文档 | 实际代码 | 结果 |
|--------|---------|---------|------|
| ASCENDC_TPL_ARGS_DECL | `D_T` + 4 种 dtype | `D_T` + 4 种 dtype | 一致 |
| ASCENDC_TPL_SEL | 4 种 dtype 分支 | 4 种 dtype 分支 | 一致 |
| 输入索引 | `ASCENDC_TPL_INPUT(0)` | `ASCENDC_TPL_INPUT(0)` | 一致 |

#### 1.5 Kernel 计算逻辑: ✅通过

**公式验证**: `y = min(max(x, 0), 6)`
- Step 1: `Maxs(tmpLocal, inputLocal, 0, currentNum)` -- 正确（max(x, 0)）
- Step 2: `Mins(outputLocal, tmpLocal, 6, currentNum)` -- 正确（min(tmp, 6)）

**UB Buffer 管理**: ✅已修复（原 P1 问题）
- `pipe.InitBuffer(inputQueue, 1, ubLength_ * sizeof(T))` -- 1 个 buffer，正确
- `pipe.InitBuffer(outputQueue, 2, ubLength_ * sizeof(T))` -- 2 个 buffer，**已修复**
- Compute 中需要同时持有 2 个 LocalTensor（tmpLocal + outputLocal），outputQueue 有 2 个 buffer 槽位，匹配

**UB 容量验证**: 修复后 UB 总使用量 = `ubLength_ * sizeof(T) * 3`（input 1 个 + output 2 个），Tiling 代码中 `BUFFER_NUM = 3` 的计算仍然正确。

#### 1.6 dtype 支持一致性: ✅通过

| 层级 | 文件 | 支持的 dtype |
|------|------|-------------|
| op_def | `relu6_def.cpp` | FLOAT16, FLOAT, INT32, BF16 |
| Tiling | `relu6_tiling.cpp` | FLOAT16, FLOAT, INT32, BF16 |
| L2 API | `aclnn_relu6.cpp` | DT_FLOAT16, DT_FLOAT, DT_INT32, DT_BF16 |
| L0 API | `relu6.cpp` | DT_FLOAT16, DT_FLOAT, DT_INT32, DT_BF16 |

所有层级 dtype 支持列表一致。

### 2. CMake 构建链检查

#### 2.1 op_host/CMakeLists.txt: ✅通过

- 源文件列表: `relu6_def.cpp`, `relu6_infershape.cpp`, `arch35/relu6_tiling.cpp` -- 完整
- 架构选择: `ASCEND_COMPUTE_UNIT STREQUAL "ascend950"` -> arch35，else -> arch22 -- 正确
- 库注册: `npu_op_library(cust_optiling TILING ...)` -- 正确
- ACLNN 库: `npu_op_library(cust_opapi ACLNN ...)` 包含 aclnn_relu6.cpp + relu6.cpp -- 正确
- 图模式库: `npu_op_library(cust_op_proto GRAPH ...)` -- 正确
- 包含路径: op_api、CANN 头文件路径 -- 完整

#### 2.2 op_kernel/CMakeLists.txt: ✅通过

- 核函数注册: `npu_op_kernel_sources(ascendc_kernels OP_TYPE Relu6 KERNEL_DIR . KERNEL_FILE relu6_arch35.cpp)` -- 正确
- 架构选择: ascend950 -> relu6_arch35.cpp，else -> relu6_arch22.cpp -- 正确
- 库注册: `npu_op_kernel_library(ascendc_kernels TILING_LIBRARY cust_optiling)` -- 正确

#### 2.3 ST 测试 CMakeLists.txt: ✅通过

- Mock/Real 模式切换: `USE_MOCK` 选项 -- 正确
- Real 模式: 查找自定义算子头文件和库 -- 路径完整
- 测试二进制: `test_aclnn_relu6` -- 正确

### 3. UT/ST 测试状态

| 测试类型 | 用例数 | 通过数 | 状态 |
|----------|--------|--------|------|
| UT (op_host) | 15 | 15 | ✅通过 |
| ST Mock | 7 | 7 | ✅通过 |
| ST Real (NPU) | 未执行 | - | 待验证 |
| Kernel 穿刺 (NPU) | 未执行 | - | 待验证 |

**ST 用例覆盖**（迭代一 float16）:
1. float16-1D-1024-混合值 -- 基础 1D shape
2. float16-2D-32x32-混合值 -- 基础 2D shape
3. float16-2D-32x32-全0 -- 边界值
4. float16-2D-32x32-全6 -- 边界值
5. float16-2D-32x32-全负数 -- 边界值
6. float16-2D-32x32-全大于6 -- 边界值
7. float16-1D-1-单元素 -- 特殊场景

## 已修复问题

| 序号 | 问题 | 修复方案 | 状态 |
|------|------|----------|------|
| P1 | outputQueue 只有 1 个 buffer 槽位，Compute 中需要同时持有 2 个 LocalTensor | `op_kernel/arch35/relu6.h` 第 93 行改为 `InitBuffer(outputQueue, 2, ...)` | 已修复 ✅ |

## 遗留问题

| 序号 | 问题 | 风险等级 | 说明 |
|------|------|----------|------|
| P2 | 设计文档 L0 API 签名写为 `Relu6(x, y, executor)`，实际为 `Relu6(x, executor)` | 低（仅文档不一致） | 不影响功能，后续迭代更新设计文档 |
| P3 | 设计文档 Tiling 代码使用 `ge::DataTypeSize(dataType)`，实际使用 `ge::GetSizeByDataType(dataType)` | 信息（功能等价） | API 名称差异，功能一致 |
| P4 | A1-P 模板穿刺未在实际 NPU 上运行验证 | 中（已知环境限制） | 在具备 NPU 环境后补充验证 |

## 结论

本次汇合验证 **通过**。P1 Bug（outputQueue buffer 数量不足）已修复，修复后：

1. **代码一致性**: TilingData 结构、ACLNN 接口签名、Kernel 入口参数、TilingKey 定义、dtype 支持列表、计算逻辑均与设计文档一致
2. **CMake 构建链**: op_host/op_kernel/op_api 配置完整，arch35 架构选择正确
3. **UT 覆盖**: 15/15 通过
4. **ST Mock 验证**: 7/7 通过，CPU Golden 自测正确
5. **UB Buffer 管理**: inputQueue(1) + outputQueue(2) = 3 个 LocalTensor，与 Tiling BUFFER_NUM=3 完全匹配

**建议**:
- 在具备 NPU 环境后补充 A1-P 模板穿刺验证和 ST Real 模式验证
- 后续迭代更新设计文档中 L0 API 签名（P2）
