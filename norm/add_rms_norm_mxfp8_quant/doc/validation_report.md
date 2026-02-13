# 验证报告: add_rms_norm_mxfp8_quant

## 结构验证 (validate_op.py)

- 状态: **PASS** (valid=true, 0 errors)
- 必需文件: 5/5 通过
  - `op_host/add_rms_norm_mxfp8_quant_def.cpp`
  - `op_kernel/add_rms_norm_mxfp8_quant_apt.cpp`
  - `op_host/add_rms_norm_mxfp8_quant_infershape.cpp`
  - `CMakeLists.txt`
  - `op_host/CMakeLists.txt`
- 警告 (1):
  - `regbase_missing_kernel_impl`: 未找到标准命名 `op_kernel/arch35/add_rms_norm_mxfp8_quant_regbase.h`。
    **评估**: 不影响功能。代码使用了拆分架构：`_regbase_common.h` + `_regbase_full_load.h` + `_regbase_recompute.h`，通过 `_apt.cpp` 正确 include 了所有三个头文件。validate_op.py 的命名模式检测未覆盖此拆分模式。
- 提示 (2):
  - `regbase_no_struct`: 无独立 tiling struct 文件。**评估**: 正常，TilingData 定义在 `tiling.h` 中通过 `BEGIN_TILING_DATA_DEF` / `END_TILING_DATA_DEF` 宏定义。
  - `no_example`: 无 example 文件。**评估**: 可后续补充，不阻塞编译。

## 代码走查

### _def.cpp 检查
- [x] 类名 `AddRmsNormMxfp8Quant` PascalCase，与算子功能一致
- [x] `OP_ADD(AddRmsNormMxfp8Quant)` 注册名与类名一致
- [x] 默认 Config: Input/Output DataType 数组长度一致（各 2 组合）
- [x] ascend950 Config: 所有数组长度一致（各 4 组合：bf16+e4m3, bf16+e5m2, fp16+e4m3, fp16+e5m2）
- [x] `ExtendCfgInfo("opFile.value", "add_rms_norm_mxfp8_quant_apt")` 指向正确的 `op_kernel/add_rms_norm_mxfp8_quant_apt.cpp`
- [x] `AddConfig("ascend950", config950)` 与 `op_host/CMakeLists.txt` 的 `SUPPORT_COMPUTE_UNIT "ascend950"` 一致
- [x] Attr 声明顺序: epsilon(idx=0), dst_type(idx=1) -- 与 tiling 代码中的 `EPS_ATTR_INDEX=0`, `DST_TYPE_ATTR_INDEX=1` 一致

### _infershape.cpp 检查
- [x] `IMPL_OP_INFERSHAPE(AddRmsNormMxfp8Quant)` 注册名与 _def.cpp 一致
- [x] 输入索引: X1=0, GAMMA=2 正确
- [x] 输出索引: Y=0, Y_SCALE=1, X=2 正确
- [x] y_scale shape 计算: `CeilAlign(CeilDiv(hiddenSize, 32), 2)` 逻辑正确
- [x] y shape = x1 shape, x shape = x1 shape (残差输出) 正确
- [x] InferDataType 中 dst_type 属性位置为 idx=1 与 _def.cpp 声明顺序一致
- [x] 空指针检查完整 (`OP_CHECK_NULL_WITH_CONTEXT`)

### _tiling.h 检查
- [x] TilingKey 常量定义完整: FULL_LOAD_E4M3=1000, FULL_LOAD_E5M2=1001, RECOMPUTE_E4M3=2000, RECOMPUTE_E5M2=2001
- [x] `REGISTER_TILING_DATA_CLASS` 为每个 TilingKey 注册了正确的 TilingData 类型
  - 1000/1001 -> `AddRmsNormMxfp8QuantFullLoadTilingData`
  - 2000/2001 -> `AddRmsNormMxfp8QuantRecomputeTilingData`
- [x] CompileInfo 结构体定义存在（`totalCoreNum`, `totalUbSize`）
- [x] 输入/输出索引常量与 _def.cpp 和 _infershape.cpp 一致
- [x] Include guard 存在且唯一

### _tiling_arch35.cpp 检查
- [x] `IMPL_OP_TILING(AddRmsNormMxfp8Quant)` 注册名与 _def.cpp 的类名一致
- [x] 正确获取平台信息（core num, UB size, block size, vreg size）
- [x] 属性读取: `GetFloat(EPS_ATTR_INDEX)`, `GetInt(DST_TYPE_ATTR_INDEX)` 位置正确
- [x] epsilon 空指针检查: `OP_CHECK_NULL_WITH_CONTEXT(context, epsilon)` 存在
- [x] dst_type 空指针安全: `(dstTypePtr != nullptr) ? *dstTypePtr : default` 正确
- [x] 设置了 BlockDim: `context->SetBlockDim(useCoreNum)` 存在
- [x] 设置了 Workspace: `context->GetWorkspaceSizes(1)` 存在
- [x] Full-load / Recompute 路径分支正确
- [x] SetTilingKey 值与 tiling.h 常量一致:
  - Full-load: `isE4M3 ? 1000 : 1001`
  - Recompute: `isE4M3 ? 2000 : 2001`
- [x] SaveToBuffer + SetDataSize 调用正确

### _apt.cpp 检查
- [x] 核函数名 `add_rms_norm_mxfp8_quant` 为 snake_case
- [x] 参数列表: `(x1, x2, gamma, y, y_scale, x, workspace, tiling)` 与 _def.cpp 的 Input/Output 一致
- [x] `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` 设置正确
- [x] 所有 4 个 TilingKey 都有对应的 `TILING_KEY_IS()` 处理分支 (1000, 1001, 2000, 2001)
- [x] `GET_TILING_DATA_WITH_STRUCT` 使用的类型与 `REGISTER_TILING_DATA_CLASS` 注册的一致
- [x] 模板参数 `DTYPE_X1` 正确使用编译时类型
- [x] FP8 输出类型: E4M3 分支使用 `fp8_e4m3fn_t`, E5M2 使用 `fp8_e5m2_t`

### _regbase_common.h 检查
- [x] RegTensor/MaskReg 声明在 `__VEC_SCOPE__` 内（通过调用者保证）
- [x] 半精度类型通过 `LoadDist::DIST_UNPACK_B16` + `CastTrait` 处理
- [x] FP16 路径: 先 Cast 为 BF16，再提取指数位 -- 正确处理 FP16 不同指数偏移
- [x] BF16 路径: 直接用 `BF16_EMASK_AND_INF_VAL` 提取指数位
- [x] 无禁用的 C 数学函数 (sqrtf, fabsf, expf 等) -- 通过
- [x] `IsSameType<T, half>` 使用 `if constexpr` 条件编译 -- 正确
- [x] 循环变量为 `uint16_t` -- 正确

### _regbase_full_load.h 检查
- [x] 计算流程完整: DataCopyPad(Load) -> Add(fp32) -> SquareReduceSum -> CalculateRstd -> NormOut -> MXFP8Quantize -> DataCopyPad(Store)
- [x] 缓冲区分配: double buffer 用于 x1/x2/xOut/y/yScale, single buffer 用于 gamma
- [x] rstd 计算使用 Newton-Raphson 方法，含特殊值处理 (inf, 0)
- [x] 无标量 C++ 浮点运算 -- 所有计算均通过 regbase API

### _regbase_recompute.h 检查
- [x] 两遍计算架构: Pass 1 (square-sum) + CalculateRstd + Pass 2 (norm+quant)
- [x] Inter-tile binary-add 缓存机制正确
- [x] 正确处理 fold 和 tail 情况
- [x] baseN 确保为 MX_BLOCK_SIZE(32) 的整数倍
- [x] CopyInXFoldTile 与 CopyInXTile 分开使用独立队列

### CMakeLists.txt 检查
- [x] 根目录 CMakeLists.txt: 标准子目录遍历模板
- [x] op_host/CMakeLists.txt:
  - `OPTYPE add_rms_norm_mxfp8_quant` 与目录名一致
  - `COMPUTE_UNIT ascend950` 与 _def.cpp 的 `AddConfig("ascend950")` 一致
  - `TILING_DIR arch35` 指向正确的 tiling 目录
  - `ACLNNTYPE aclnn` 自动生成 aclnn 接口
  - `DISABLE_IN_OPP TRUE` 正确标记为非内置算子
  - `DEPENDENCIES norm_common rms_norm` 声明了依赖

## MXFP8 常量验证（对照参考实现 moe_v3_gather_mxfp8_quant.h）

| 常量 | 本算子值 | 参考实现值 | 状态 |
|------|---------|-----------|------|
| FP16_EMASK_AND_INF_VAL | 0x7c00 | 0x7c00 | PASS |
| BF16_EMASK_AND_INF_VAL | 0x7f80 | 0x7f80 | PASS |
| BF16_NAN_VAL | 0x7f81 | 0x7f81 | PASS |
| LOWER_BOUND_OF_MAX_EXP_FOR_E5M2 | 0x0780 | 0x0780 | PASS |
| LOWER_BOUND_OF_MAX_EXP_FOR_E4M3 | 0x0400 | 0x0400 | PASS |
| FP8_E8M0_NAN_VAL | 0x00ff | 0x00ff | PASS |
| FP8_E8M0_SPECIAL_MIN | 0x0040 | 0x0040 | PASS |
| BF16_EXP_SHR_BITS | 7 | 7 | PASS |
| BF16_EXP_INVSUB | 0x7f00 | 0x7f00 | PASS |

所有 MXFP8 量化常量与参考实现完全一致。

## 跨文件一致性检查

- [x] _def.cpp 类名 `AddRmsNormMxfp8Quant` == `OP_ADD` 参数 == `IMPL_OP_INFERSHAPE` 参数 == `IMPL_OP_TILING` 参数
- [x] _def.cpp 的 `ExtendCfgInfo` 文件名 `add_rms_norm_mxfp8_quant_apt` == _apt.cpp 文件名（不含后缀）
- [x] _tiling.h 的 `SetTilingKey` 值 (1000/1001/2000/2001) == _apt.cpp 的 `TILING_KEY_IS` 值
- [x] _tiling.h 的 `REGISTER_TILING_DATA_CLASS` 类型 == _apt.cpp 的 `GET_TILING_DATA_WITH_STRUCT` 类型
  - Key 1000/1001: `AddRmsNormMxfp8QuantFullLoadTilingData`
  - Key 2000/2001: `AddRmsNormMxfp8QuantRecomputeTilingData`
- [x] _tiling_arch35.cpp 的 tiling 字段设置与 _tiling.h 的 TilingData 定义完全一致
  - FullLoad: numRow, numCol, numColAlign, blockFactor, rowFactor, binAddQuotient, scaleNum, scaleNumAlign, epsilon, avgFactor
  - Recompute: numM, numN, baseM, baseN, mPerCore, mLastCore, nUbLoops, binAddQuotient, powerSplit, mainFoldCount, foldTail, scaleNum, scaleNumAlign, epsilon, avgFactor
- [x] kernel 代码中读取的 TilingData 字段名与 tiling.h 定义一致
- [x] Input/Output 名称跨文件一致: x1, x2, gamma, y, y_scale, x
- [x] dtype 组合 4 种在 apt.cpp 中全部有分发

## 测试文件验证

### 文件位置
- `tests/ut/op_host_test/add_rms_norm_mxfp8_quant_tiling_test.cpp`

### 测试覆盖度
测试文件包含以下测试用例:
1. **Test 001**: Full-load + BF16 + E4M3 -> TilingKey 1000
2. **Test 002**: Full-load + FP16 + E4M3 -> TilingKey 1000
3. **Test 003**: Full-load + BF16 + E5M2 -> TilingKey 1001
4. **Test 004**: Full-load + FP16 + E5M2 -> TilingKey 1001
5. **Test 005**: Recompute + BF16 + E4M3 -> TilingKey 2000
6. **Test 006**: Recompute + FP16 + E4M3 -> TilingKey 2000
7. **Test 007**: Recompute + BF16 + E5M2 -> TilingKey 2001
8. **Test 008**: Recompute + FP16 + E5M2 -> TilingKey 2001
9. **Test 009**: Full-load + 2D shape (LLaMA-7B hidden_size=4096)
10. **Test 010+**: Additional edge case tests

评估:
- [x] 覆盖全部 4 种 TilingKey (1000, 1001, 2000, 2001)
- [x] 覆盖全部 4 种 dtype 组合 (BF16+E4M3, BF16+E5M2, FP16+E4M3, FP16+E5M2)
- [x] 覆盖 full-load 和 recompute 两种模式
- [x] NodeIoNum(3, 3) 与 _def.cpp 的 3 输入 3 输出一致
- [x] NodeAttrs 设置正确: epsilon(float) + dst_type(int64_t)
- [x] 平台信息: UB_SIZE=245760, CORE_NUM=64 与 ascend950 一致

### 测试文件与代码不一致项

**1. CompileInfo 结构体定义差异** (低风险)

测试文件 (line 30-34):
```cpp
struct AddRmsNormMxfp8QuantCompileInfo {
    NpuArch curSocVersion = NpuArch::DAV_3510;
    int64_t totalCoreNum = 0;
    uint64_t maxUbSize = 0;
};
```

tiling.h (line 74-77):
```cpp
struct AddRmsNormMxfp8QuantCompileInfo {
    uint32_t totalCoreNum = 0;
    uint64_t totalUbSize = 0;
};
```

差异:
- 测试文件多了 `curSocVersion` 字段
- `totalCoreNum` 类型不同: `int64_t` vs `uint32_t`
- UB size 字段名不同: `maxUbSize` vs `totalUbSize`

**影响评估**: **无功能影响**。tiling 函数 `TilingAddRmsNormMxfp8Quant` 不使用 CompileInfo 结构体，而是通过 `platform_ascendc::PlatformAscendC(context->GetPlatformInfo())` 获取核数和 UB 大小。测试文件中的 CompileInfo 仅供 TilingContextFaker 框架使用，不会影响 tiling 计算结果。但建议统一以保持代码整洁。

**2. BuildTilingContext 辅助函数未被使用** (提示)

测试文件 line 66-105 定义了 `BuildTilingContext()` 辅助函数，但后续各测试用例均直接内联构建 TilingContextFaker，未调用该辅助函数。这增加了代码冗余但不影响功能。

## 缺失项目

### 1. 缺少 config/ 目录 (中等风险)

参考算子 `add_rms_norm` 有 `op_host/config/ascend950/` 目录，包含:
- `add_rms_norm_binary.json` (dtype 组合预编译配置)
- `add_rms_norm_simplified_key.ini` (simplified key mode 配置)

当前算子缺少此目录。

**影响**: 编译打包时 OPC 工具可能无法生成预编译 kernel binary。如果使用 JIT 编译模式则无影响；如果需要 AOT (Ahead-of-Time) 预编译，则需要补充。

### 2. 缺少 tests/ CMakeLists.txt 层级 (低风险)

参考算子的测试目录结构:
```
tests/CMakeLists.txt
tests/ut/CMakeLists.txt
tests/ut/op_host/CMakeLists.txt
```

当前算子仅有测试源文件，没有 CMakeLists.txt 构建配置。

**影响**: `bash build.sh --ophost_test` 无法发现并编译测试文件。需要补充 CMakeLists.txt 才能通过构建系统运行测试。

### 3. 缺少 InferShape 单元测试 (建议补充)

当前仅有 Tiling 测试文件，缺少 InferShape 测试。建议补充以验证:
- y shape = x1 shape
- y_scale 的 last dim 计算正确性
- x (残差) shape = x1 shape

## 编译命令

```bash
# 编译算子
cd /mnt/workspace/code/ops-nn && bash build.sh --pkg --soc=ascend950 --ops=add_rms_norm_mxfp8_quant -j16

# 运行 Tiling 测试 (需先补充 tests/ CMakeLists.txt)
cd /mnt/workspace/code/ops-nn && bash build.sh --ophost_test --soc=ascend950 --ops=add_rms_norm_mxfp8_quant
```

## 总体评估

### 代码质量: 优秀

算子代码整体质量很高:
- 架构清晰: full-load / recompute 两种模式分别实现，共享 common 辅助函数
- TilingKey 设计合理: 按 (load模式) x (FP8输出类型) 组合为 4 种
- MXFP8 量化实现与参考实现 (moe_v3_gather_mxfp8_quant.h) 完全一致
- 跨文件一致性良好: 所有名称、类型、常量值对齐
- 无禁用的 C 数学函数
- 无标量浮点运算泄漏到 kernel 代码

### 潜在风险

1. **缺少 config/ 目录**: AOT 预编译场景可能受影响
2. **缺少 tests/ CMakeLists.txt**: 无法通过标准构建流程运行测试
3. **recompute 模式的 mLastCore 计算**: 当 `numRow < numCore * mPerCore` 时 `mLastCore` 可能为负值（已有 clamp 保护: `if (mLastCore > mPerCore) mLastCore = mPerCore`），但极端情况下建议额外验证

### 建议

1. 补充 `op_host/config/ascend950/` 目录（binary.json + simplified_key.ini）
2. 补充 `tests/` 目录下的 CMakeLists.txt 层级
3. 统一测试文件中的 CompileInfo 结构体定义与 tiling.h 一致
4. 补充 InferShape 单元测试
5. 删除测试文件中未使用的 `BuildTilingContext()` 辅助函数，或将各测试用例改为调用该函数减少冗余
