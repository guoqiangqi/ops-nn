# GemmSyrk / FusedMatMul scale_add HF32 设计文档

## 0. 文档信息

| 项目 | 内容 |
| --- | --- |
| 适用算子 | GemmSyrk、FusedMatMul（scale_add 内部融合路径） |
| 适用硬件 | Ascend 950PR / 950DT（DAV_3510，MIX 1 AIC : 2 AIV） |
| 关联需求 | ops-nn Issue #8257、ops-tensor Issue #389 |
| 关联实现 | ops-nn `matmul/gemm_syrk`、`matmul/fused_mat_mul`；ops-tensor `include/blaze/gemm` |

## 1. 需求背景

### 1.1 GemmSyrk HF32

GemmSyrk 完成对称秩 k 更新：

$$
C = \alpha (A A^T) + \beta C
$$

`transpose_x=true` 时计算 `C = α (A^T A) + β C`。C 为输入输出同地址的对称矩阵，原地更新。

当前 GemmSyrk 仅支持 FLOAT16/BFLOAT16。网络中的 FP32 matmul/syrk 场景需要与 matmul 系列一致的 HF32 高性能模式：

- 输入 FLOAT32 保留在 GM/UB；
- Cube 以 HF32（TF32 尾数）模式计算，累加器与输出仍为 FLOAT32；
- 通过 aclnn 的 `cubeMathType` 显式选择是否启用 HF32。

### 1.2 FusedMatMul scale_add HF32

FusedMatMul 在 `fusedOpType="add"` 且 `alpha`/`beta` 非默认值时，内部切换为 `scale_add` 融合模式：

$$
y = \alpha (x_1 x_2) + \beta x_3
$$

该路径此前只支持 FLOAT16/BFLOAT16。需要放开 FLOAT32，并仅在 `enable_hf32=true` 时以 HF32 模式计算，以覆盖 FP32 的融合缩放加场景。

HF32 语义：Cube 输入使用 TF32 尾数（约 10 bit 有效尾数），FP32 累加、FP32 输出，精度低于标准 FP32，吞吐高于 FP32。

## 2. 目标与非目标

### 2.1 目标

1. GemmSyrk 支持 FLOAT32 输入，以 HF32 cube 模式计算，累加器/输出保持 FLOAT32。
2. aclnnGemmSyrk 增加 `cubeMathType` 入参：FLOAT32 支持 `1`/`3`（HF32）和 `2`（FP16 计算），不支持 `0`。
3. FusedMatMul scale_add 支持 FLOAT32，要求 `enable_hf32=true`，复用现有 `mmadParam -> scheduler.isHf32` 通路。
4. FLOAT16/BFLOAT16 行为保持与现网一致。
5. 补齐 host/kernel/torch 接口、文档、UT/ST 与网络用例性能数据。

### 2.2 非目标

- 不支持 FLOAT32 的 KEEP_DTYPE（非 HF32）完整精度路径；
- FLOAT32 + `USE_FP16` 走 FP16 计算后转回 FLOAT32 输出，不保留 FP16 输出；
- scale_add 仍不支持 bias、转置、batch 广播；
- 不新增 aclnnV2 接口，`cubeMathType` 直接加在原有 aclnnGemmSyrk 上。

## 3. 总体设计

### 3.1 调用链

```text
GemmSyrk:
aclnnGemmSyrk(cubeMathType)
  -> CheckDtype / CheckCubeMathType
  -> tiling: FLOAT32 => isHf32 = 1
  -> GemmSyrkTilingData.isHf32
  -> GemmSyrk kernel params.schParams.isHf32
  -> Blaze::Gemm::SetHF32(isHf32)
  -> Cube Mmad（HF32）

FusedMatMul scale_add:
aclnnFusedMatmul(cubeMathType=USE_HF32)
  -> enable_hf32=true (op attr)
  -> tiling: args_.isHf32 -> MatMulV3BasicTilingData.mmadParam
  -> BlockSchedulerMatmulBasic::Params.isHf32
  -> Blaze::Gemm::SetHF32(isHf32)
  -> Cube Mmad（HF32）
```

### 3.2 设计原则

- **精度模式显式化**：HF32 由 `cubeMathType` 控制，不做隐式降精度；
- **运行时开关**：`isHf32` 作为 tiling data / scheduler 运行时字段，不新增 kernel 模板变体；
- **二进制复用**：GemmSyrk 由 `gemm_syrk_def.cpp` 的 dtype 配置驱动二进制编译，不为 `fill_mode`/`isHf32` 增加 binary 变体；
- **FMM 复用现有通路**：scale_add 不新增 kernel 模板，沿用 `mmadParam` 的 HF32 标志。

## 4. GemmSyrk 详细设计

### 4.1 aclnn 接口

```cpp
aclnnStatus aclnnGemmSyrkGetWorkspaceSize(
  const aclTensor *a,
  aclTensor       *cRef,
  const aclScalar *alphaOptional,
  const aclScalar *betaOptional,
  bool            transposeX,
  const char      *fillMode,
  int8_t          cubeMathType,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor);
```

`cubeMathType` 语义：

| 取值 | 枚举 | FLOAT32 输入 | FLOAT16/BFLOAT16 输入 |
| --- | --- | --- | --- |
| 0 | KEEP_DTYPE | 不支持 | 保持输入类型 |
| 1 | ALLOW_FP32_DOWN_PRECISION | 转 HF32 | 不做处理 |
| 2 | USE_FP16 | 转 FP16 计算，结果转回 FP32 | 不做处理 |
| 3 | USE_HF32 | 转 HF32 | 不做处理 |

校验规则：

- `cubeMathType` 不在 `[0, 3]` 返回 `ACLNN_ERR_PARAM_INVALID`；
- FLOAT32 输入且 `cubeMathType=0` 返回 `ACLNN_ERR_PARAM_INVALID`；1/2/3 均允许；
- FLOAT16/BFLOAT16 输入允许 0/1/2/3，推荐 0。

### 4.2 算子原型与二进制编译

`gemm_syrk_def.cpp` 中 `a`/`c` 的数据类型为：

```cpp
.DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT})
```

AICore 配置为 `ascend950`。二进制编译由 OpDef 的 dtype 列表直接驱动，生成 FP16/BF16/FLOAT32 三个二进制；`transpose_x` 通过 tiling key 在运行时选择，不额外复制二进制。因此不新增 `gemm_syrk_binary.json`。

### 4.3 Host tiling

1. `ValidateDtype` 允许 `FLOAT16/BF16/FLOAT`，并要求 `a`、`c`、输出 dtype 一致。
2. `ExtractAttrs` 按 dtype 设置：

```cpp
isHf32_ = (aType_ == ge::DT_FLOAT) ? 1U : 0U;
```

3. `SetTilingData` 写入 `GemmSyrkTilingData.isHf32`。
   FLOAT32 + `USE_FP16` 在 aclnn 层先 Cast 到 FP16，再调用 FP16 算子，tiling 看到的是 FP16 输入（`isHf32=0`）。
4. 对称方块约束保持 `baseM == baseN == mL1 == nL1`。FLOAT32 下 L0A ping-pong 半区约束为：

```text
baseBlock <= floor16(sqrt(L0ASize / 2 / sizeof(FLOAT)))
```

Ascend 950 上 FLOAT32 实测 `baseBlock=80`、`baseK=32`、`kL1=128`；BF16 为 `baseBlock=128`、`baseK=64`、`kL1=256`。

5. 二进制编译的 `isHf32` 不进入 binary key，仅进入 tiling data，避免变体膨胀。

### 4.4 Kernel 与 Blaze

`gemm_syrk_basic.h` 将 `isHf32` 传入 scheduler：

```cpp
{block, static_cast<uint8_t>(tilingData.isHf32)}
```

ops-tensor 侧：

- `BlockSchedulerSyrkTriangular::Params` 增加 `uint8_t isHf32`；
- `GemmUniversal<Syrk>` 在 `MatmulProcess` 前调用 `Blaze::Gemm::SetHF32(params.schParams.isHf32)`，后调用 `UnsetHF32`；
- `SetHF32` 内部设置 `AscendC::SetHF32Mode(1)` 与 `SetHF32TransMode(1)`；
- 16 位输入 `isHf32=0`，不改变原行为。

### 4.5 Torch 接口

`cann_ops_nn.gemm_syrk` 增加可选关键字参数 `cube_math_type`：

```python
cann_ops_nn.gemm_syrk(a, c, *, alpha=None, beta=None, transpose_x=False,
                     fill_mode="full", cube_math_type=None)
```

默认值策略：

- FLOAT32 输入且 `cube_math_type=None` 时取 3（USE_HF32）；
- FLOAT16/BFLOAT16 输入且 `None` 时取 0（KEEP_DTYPE）。

## 5. FusedMatMul scale_add 详细设计

### 5.1 路径选择

- `fusedOpType="add"` 且 `alpha`/`beta` 均为默认值 1.0：走普通 add 融合分支；
- `alpha`/`beta` 任一非默认值：内部切换为 `scale_add`，要求 `x3` 存在、无 bias、三维非转置。

### 5.2 aclnn 校验

`CheckMathType` 已限制 FLOAT32 仅在 `cubeMathType=USE_HF32` 时通过。`CheckFmmWithScaleAddScenario` 增加 FLOAT32 支持：

```cpp
if ((dataType != DT_FLOAT16 && dataType != DT_BF16 && dataType != DT_FLOAT) ||
    x2->GetDataType() != dataType || x3->GetDataType() != dataType || y->GetDataType() != dataType) {
    // 报错
}
```

即 scale_add 场景要求 `x1/x2/x3/y` 同 dtype，允许 FLOAT16/BFLOAT16/FLOAT32；FLOAT32 的 HF32 前置校验由 `CheckMathType` 保证。

### 5.3 Host tiling

1. `DTYPE_LIST_SCALE_ADD_DAV_3510` 增加 FLOAT32 组合：

```cpp
{ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT}
```

顺序为 `{x1, x2, y, bias, x3}`。

2. `ExtractAttrFlags` 读取 `enable_hf32` 到 `args_.isHf32`。
3. `ValidateOpSpecific` 对 scale_add 增加防御性校验：

```cpp
if (args_.aType == ge::DT_FLOAT && !args_.isHf32) {
    // 报错：FLOAT32 scale_add 必须开启 HF32
}
```

4. `MatMulV3BasicTilingData.mmadParam` 由 `args_.isHf32` 写入，作为 HF32 的运行时标志。
5. scale_add 的 tiling key 不因 HF32 改变，仍为 `F_INNER_PRECISE_HIGH_PERFORMANCE`。

### 5.4 Kernel

`fused_mat_mul_with_scale_add_asw_basic.h` 将 `matmulBaseTiling.mmadParam` 传给 `BlockSchedulerMatmulBasic::Params::isHf32`：

```cpp
{..., matmulBaseTiling.mmadParam, ...}
```

`KernelMmadFmmWithScaleAdd` 在 `SetHF32(params.schParams.isHf32)` / `UnsetHF32` 包裹下执行；scale_add epilogue 的 FP32 load/store 路径已存在，不需要新增模板。

### 5.5 二进制配置

FusedMatMul 已有 FP32 dtype 组合的二进制配置；HF32 是运行时 `mmadParam`，不进入 simplified key。本次不新增 binary 文件。

## 6. 兼容性

- FLOAT16/BFLOAT16 + `cubeMathType=0` 时，GemmSyrk 与 FMM scale_add 的数值行为与改动前一致；
- aclnnGemmSyrk 的签名新增 `cubeMathType`，属于接口变更，调用方需要同步传参；
- torch 接口通过默认值保持 FLOAT16/BFLOAT16 旧调用方式不变；
- FMM scale_add 的 FLOAT32 仅允许 HF32，不改变 FP16/BF16 的 tiling 与 kernel 路径；
- 图模式仍不支持 GemmSyrk（infer-shape 未注册）。

## 7. 约束与边界

### 7.1 GemmSyrk

- 仅支持 ND、2-6 维，`a/c` dtype 一致；
- `m/k/n` 及 batch 乘积范围 `[0, INT32_MAX]`；
- `k=0` 或 `alpha=0` 的退化路径仅支持 `fill_mode="full"`；
- FLOAT32 支持 HF32（`cubeMathType=1/3`）或 FP16（`cubeMathType=2`），不支持 `0`；
- `fill_mode="up"/"low"` 时未写出三角保持原值；退化路径不可用。

### 7.2 FusedMatMul scale_add

- 仅 `fusedOpType="add"` 且 alpha/beta 非默认值触发；
- 三维、非转置、无 bias、无 batch 广播；
- `x1/x2/x3/y` dtype 一致；
- FLOAT32 必须 `enable_hf32=true`（aclnn 侧 cubeMathType=USE_HF32）。
