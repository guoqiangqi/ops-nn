# AvgPool3DGrad (avg_pool3_d_grad) arch35 版本设计方案

## 1. 背景与目标

现有 `avg_pool3_d_grad` 为 legacy 风格算子，仅支持 ascend910b / ascend910_93 / ascend950（旧 tiling 与 kernel）。
本方案在**复用当前算子目录与算子名 `AvgPool3DGrad`** 的前提下，新增 **arch35（ascend950 + runtime2.0）** 实现，
参考 `avg_pool_v2_grad` 的 v2 架构风格，并复用 `pool_3d_common` 的 3D 共享解析逻辑。

> 共存模型参考：`max_pool3d_grad`（同一目录同时保留 legacy `op_kernel/max_pool3d_grad.cpp` 与 `op_host/arch35`、`op_kernel/arch35`）。

### 1.1 目标产品与支持情况

| 产品 | 支持 |
|---|---|
| Ascend 950PR / Ascend 950DT (arch35) | √（本方案新增） |
| Ascend 910B / Ascend 910 93 (legacy) | √（已支持，保持不变） |

### 1.2 功能

三维平均池化的反向传播，计算前向 AvgPool3d 的输入梯度：

```
out_grad(i,j,k) = 1/divisor * Σ input_grad(p,q,r)   (窗口内)
```

- divisor：池化窗口大小；`exclusive=true` 时不包含 padding 区域；若 `divisor_override != 0` 则使用该值。
- 输入 `orig_input_shape`（int32，5 元素 [N,C,D,H,W] 或 [N,D,H,W,C]）+ `grads`（fp16/fp32/bf16）。
- 输出 `output` 与原输入形状一致。

## 2. 参考算子 `avg_pool_v2_grad` 架构分析

**架构风格**：v2 / runtime2.0 风格 AscendC 算子，仅 ascend950，采用
`TilingRegistry` + `REGISTER_TILING_TEMPLATE`（模板注册）+ `ASCENDC_TPL`（静态模板参数，即 tiling key）做 kernel 静态分发。

### 2.1 目录职责（参考结构）

| 路径 | 职责 |
|---|---|
| `op_graph/avg_pool_v2_grad_proto.h` | GE `REG_OP` 原型定义（输入/属性/输出） |
| `op_host/avg_pool_v2_grad_def.cpp` | `OpDef` 注册 + `AICore().AddConfig("ascend950")` + `ExtendCfgInfo("opFile.value", "..._apt")` |
| `op_host/avg_pool_v2_grad_infershape.cpp` | `IMPL_OP_INFERSHAPE` 形状/数据类型推导 |
| `op_host/arch35/avg_pool_v2_grad_tiling.cpp` | `Tiling4` + `TilingParse` 入口 + `IMPL_OP_OPTILING` |
| `op_host/arch35/*_tiling_base.{h,cpp}` | 共享 shape/attr 解析、pad/stride/ksize 计算 |
| `op_host/arch35/{nchw,nhwc,simt}_tiling.{h,cpp}` | 各格式 tiling 类，`REGISTER_TILING_TEMPLATE("AvgPoolV2Grad", ..., 优先级)` |
| `op_kernel/avg_pool_v2_grad_apt.cpp` | kernel 入口，按 tiling key 静态分发 |
| `op_kernel/arch35/` | `tiling_key.h`、`tiling_data.h`、`{nchw,nhwc,simt}` kernel |
| `op_host/config/ascend950/*_binary.json` | 各 dtype 二进制配置 |
| `examples/arch35/`、`tests/{ut,st}`、`README.md` | 例程与测试 |

### 2.2 核心机制

`ASCENDC_TPL_ARGS_DECL` 声明模板参数向量，`ASCENDC_TPL_SEL / ASCENDC_TPL_ARGS_SEL` 将每套参数关联到对应 tiling 数据结构与 kernel。
avg_pool_v2_grad 的模板参数：

```
schMode(NCHW/NHWC/SIMT), format, isInt32Meet, isPad, isCheckRange, countIncludePad, hasDivisor
```

## 3. 复用策略

- **复用算子名与原型**：沿用 `AvgPool3DGrad` 与现有 `op_graph/avg_pool3_d_grad_proto.h`、`op_host/avg_pool3_d_grad_infershape.cpp`。
- **复用 `pool_3d_common`**：`op_host/arch35` 的 3D 平台/形状解析（`pool_3d_tiling_common.h`、`avg_pool_3d_tiling_common.h`）。
- **不复用 `pool_grad_common`**：其为 max-pool 专用；avg-pool 反向为 scatter 语义，需自建 kernel。
- **已存在不需新增**：`op_host/config/ascend950/avg_pool3_d_grad_binary.json`、`tests/st/arch35/`。
- **legacy 保留**：原有 `op_kernel/avg_pool3_d_grad.cpp` 及其派生 kernel 不动。

## 4. 目录结构

```
pooling/avg_pool3_d_grad/
├── op_host/arch35/
│   ├── avg_pool3_d_grad_tiling.cpp            # Tiling4/TilingParse 入口 + IMPL_OP_OPTILING
│   ├── avg_pool3_d_grad_tiling_base.{h,cpp}   # 共享 shape/attr/pad 解析
│   ├── avg_pool3_d_grad_tiling_common.h       # 输入信息结构 Pool3DGradInputInfo
│   ├── avg_pool3_d_grad_ncdhw_tiling.{h,cpp}  # NCDHW 小 kernel scheme
│   ├── avg_pool3_d_grad_ndhwc_tiling.{h,cpp}  # NDHWC scheme（小 kernel / 大 channel）
│   └── avg_pool3_d_grad_simt_tiling.{h,cpp}   # SIMT scheme
├── op_kernel/arch35/
│   ├── avg_pool3_d_grad_tiling_key.h          # ASCENDC_TPL 模板参数声明/选择
│   ├── avg_pool3_d_grad_tiling_data.h         # 各 scheme tiling 数据
│   ├── avg_pool3_d_grad_base.h
│   ├── avg_pool3_d_grad_ncdhw_kernel.h
│   ├── avg_pool3_d_grad_ndhwc_kernel.h
│   └── avg_pool3_d_grad_simt.h
├── op_kernel/avg_pool3_d_grad.cpp            # 条件编译入口（arch35 + legacy 共赢）
├── examples/arch35/test_aclnn_avg_pool3_d_grad.cpp
└── tests/ut/op_host/arch35/
    ├── test_avg_pool3_d_grad_tiling.cpp
    └── test_avg_pool3_d_grad_infershape.cpp
```

## 5. 开发方案（按实施顺序）

### 5.1 原型 / 定义 / 编译

1. 沿用 `op_graph/avg_pool3_d_grad_proto.h` 与 `op_host/avg_pool3_d_grad_def.cpp`（`AvgPool3DGrad`）。
2. def.cpp 中为 ascend950 配置增加 `ExtendCfgInfo("opFile.value", "avg_pool3_d_grad")`。
3. infershape 已存在，无需修改。
4. `CMakeLists.txt` 增加 arch35 编译：
   ```cmake
   set(SUPPORT_COMPUTE_UNIT "ascend950")
   set(SUPPORT_TILING_DIR "arch35")
   add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR}
                       OPTYPE avg_pool3_d_grad ACLNNTYPE aclnn_exclude
                       COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR}
                       DEPENDENCIES avg_pool3_d convolution_backward pool_3d_common)
   ```

### 5.2 tiling key（`op_kernel/arch35/avg_pool3_d_grad_tiling_key.h`）

定义模板参数并覆盖 3D 场景（由 2D 的 H/W 扩展为 D/H/W）：

```
schMode(NCDHW/NDHWC/SIMT), format, isInt32Meet, isPad, isCheckRange, countIncludePad, hasDivisor
```

用 `ASCENDC_TPL_ARGS_DECL` 声明，`ASCENDC_TPL_SEL` 关联各 scheme 的 tiling 数据结构。

### 5.3 tiling 解析（`op_host/arch35/avg_pool3_d_grad_tiling_base.{h,cpp}`）

- 参考 `avg_pool_v2_grad_tiling_base.cpp` 扩展为 5D（NCDHW/NDHWC），复用 `pool_3d_common` 平台/形状解析。
- 计算 D/H/W 三向的 inputShape / gradShape / outShape / kernelSize / stride / pad。
- 处理 `padding_mode`（VALID/SAME/CALCULATED）、`ceil_mode`、`exclusive`、`divisor_override`、`global_pooling`。
- 输出 `isInt32Meet`、`hasDivisor` 等模板参数标志。

### 5.4 三种 scheme tiling（`op_host/arch35/*_tiling.{h,cpp}`）

| scheme | 适用场景 | 说明 |
|---|---|---|
| NCDHW 小 kernel | NCDHW、无重叠 | 快速路径，channel 轴合并进 highAxis 切分 |
| NDHWC 小 kernel | NDHWC、通道数不大 | 沿 W/D/H 切分 |
| NDHWC 大 channel | NDHWC、通道数大 | 分 C 处理 |
| SIMT | 通用兜底 | 按线程处理元素 |

每个 scheme 类实现 `IsCapable / DoOpTiling / GetTilingKey / GetWorkspaceSize / PostTiling`，
用 `REGISTER_TILING_TEMPLATE("AvgPool3DGrad", Class, 优先级)` 注册。

### 5.5 kernel（`op_kernel/avg_pool3_d_grad.cpp` 条件编译入口 + `op_kernel/arch35/*.h`）

- avg-pool 反向为 **scatter** 语义：每个输入像素累加覆盖它的各窗口梯度，再除以 divisor。
- 入口 `avg_pool3_d_grad.cpp` 用 `#if __CCE_AICORE__==310` 条件编译：arch35 分支按 tiling key 静态分发到 NCDHW / NDHWC / SIMT kernel；legacy 分支保留原逻辑。
- 复用 `pool_3d_common/op_kernel/arch35` 中可复用的工具（如 copy/pad 辅助）。

### 5.6 测试与文档

1. `tests/ut/op_host/arch35/`：tiling 单测、infershape 单测（参考 `avg_pool_v2_grad/tests/ut/op_host/arch35/`）。
2. 扩充/复用 `tests/st/arch35/ttk_kernel_avg_pool3_d_grad_st.csv`（覆盖 NCDHW/NHWDC、重叠/非重叠、fp16/fp32/bf16）。
3. `examples/arch35/test_aclnn_avg_pool3_d_grad.cpp`（通过 `aclnnAvgPool3dBackward` 调用）。
4. `README.md` 补充 ascend950 支持说明。

## 6. 接口参数差异（2D avg_pool_v2_grad vs 3D avg_pool3_d_grad）

基于两个 `proto.h` 的对比，tiling_base 实现时需注意以下差异（以 2D 为蓝本做扩展）：

| 项 | avg_pool_v2_grad（2D） | avg_pool3_d_grad（3D） | 差异说明 |
|---|---|---|---|
| 输入 | `orig_input_shape` + `input_grad` | `orig_input_shape` + `grads` | 输入名不同 |
| 输出 | `out_grad` | `output` | 输出名不同 |
| 维度 | 4D `[N,C,H,W]`/`[N,H,W,C]` | 5D `[N,C,D,H,W]`/`[N,D,H,W,C]` | 多一维 D |
| ksize | 长度 4 | 长度 3 或 5（950 用 3） | 校验 `1/3/5` |
| strides | 长度 4 | 长度 3 或 5（950 用 3） | 校验 `1/3/5` |
| pads | 可选，默认 `{0,0,0,0}` 长度 4 | **REQUIRED**，长度 3 或 6 | 校验 `1/3/6` |
| padding_mode | ✅ `"CALCULATED"`(VALID/SAME/CALCULATED) | ❌ 无 | 2D 特有，3D 直接解析 pads |
| global_pooling | ✅ `false` | ❌ 无 | 2D 特有 |
| ceil_mode | ✅ `false` | ✅ `false` | 相同 |
| **exclusive / count_include_pad** | `exclusive`=true | `count_include_pad`=true | **语义反转**：2D `exclusive=true`=排除 pad；3D `count_include_pad=true`=包含 pad |
| divisor_override | ✅ `0` | ✅ `0` | 相同 |
| data_format | `"NCHW"`(NCHW/NHWC) | `"NDHWC"`(NDHWC/NCDHW) | 默认值不同 |
| 梯度 dtype | fp16/fp32/double/bf16 | fp16/fp32/bf16 | 2D 多支持 double |

### 6.1 对 tiling_base 实现的影响

1. **`exclusive` vs `count_include_pad` 语义反转**：2D 用 `countIncludePad = !exclusive`；3D 直接 `countIncludePad = count_include_pad`（默认 true）。**不要**套用 2D 取反逻辑。
2. **`GetPadInfo` 无 padding_mode 分支**：3D 直接解析 `pads`（1/3/6 元），去掉 VALID/SAME/CALCULATED 分支；`CheckGradShape` 用 `InferCalculateOutShape`，无需按模式分派。
3. **无 `global_pooling`**：去掉 globalPooling 分支。
4. **DataFormat 位置**：`NCHW`→`NCDHW`(n=0,c=1,d=2,h=3,w=4)；`NHWC`→`NDHWC`(n=0,d=1,h=2,w=3,c=4)；默认串 `"NCHW"`→`"NDHWC"`。
5. **长度校验**：ksize/strides `1/2/4`→`1/3/5`，pads `1/2/4`→`1/3/6`；`array<,2>`→`array<,3>`、`pad{4}`→`pad{6}`。
6. **输入输出名**：kernel 入口形参 `(orig_input_shape, grads, output, ...)`，`GetInputShape(1)` 仍为 grads。

## 7. 需要实现的接口（参考现有实现）

> 接口签名与职责参考 `avg_pool_v2_grad`（2D 参考）与 `max_pool3d_grad`（3D 参考）的现有实现，扩展为 3D（D/H/W）。

### 6.1 op_host/arch35/avg_pool3_d_grad_tiling.cpp（入口）

参考 `avg_pool_v2_grad/op_host/arch35/avg_pool_v2_grad_tiling.cpp`：

| 接口 | 说明 |
|---|---|
| `Tiling4AvgPool3DGrad(gert::TilingContext*)` | 调用 `TilingRegistry::DoTilingImpl` 分发到各 scheme |
| `TilingPrepare4AvgPool3DGrad(gert::TilingParseContext*)` | 解析平台信息，填充 `AvgPool3DGradCompileInfo`（coreNum / ubSize） |
| `IMPL_OP_OPTILING(AvgPool3DGrad).Tiling(...).TilingParse<...>(...)` | 注册 tiling 与 parse |

### 6.2 op_host/arch35/avg_pool3_d_grad_tiling_base.h/.cpp（共享解析）

参考 `avg_pool_v2_grad/op_host/arch35/avg_pool_v2_grad_tiling_base.{h,cpp}` 与
`pool_3d_common/op_host/arch35/pool_3d_tiling_common.h`（复用其 `Pool3DInputInfo`、`DivRtn`）：

| 接口 | 说明 |
|---|---|
| `struct AvgPool3DGradCompileInfo { coreNum; ubSize; }` | compile info |
| `struct AvgPool3DGradInputInfo`（或复用 `Pool3DInputInfo`） | 5D 输入/输出/核/步长/pad 信息 |
| `GetAvgPool3DGradPlatformInfo(ctx, ubSize&, coreNum&)` | 平台信息（核数/UB） |
| `GetAvgPool3DGradShapeAttrsInfo(ctx, inputData&)` | shape/attr 解析、pad 计算、合法性校验、`isInt32Meet`/`hasDivisor` 标志 |

### 6.3 op_host/arch35/*_tiling.h/.cpp（三种 scheme）

均继承 `ops::NN::Optiling::TilingBaseClass`，实现以下接口（参考
`avg_pool_v2_grad/op_host/arch35/avg_pool_v2_grad_{nchw,nhwc,simt}_tiling.h`）：

| 接口 | NCDHW 小kernel | NDHWC 小kernel/大channel | SIMT |
|---|---|---|---|
| `IsCapable()` | 判断是否适用该 scheme | 同左 | 恒 true（兜底） |
| `GetPlatformInfo()` | 获取核数/UB | 同左 | 同左 |
| `GetShapeAttrsInfo()` | 解析 5D shape + attrs | 同左 | 同左 |
| `DoUBTiling()` / `SearchBestTiling()` | 维度切分（highAxis=D*C 合并、H、W） | 维度切分（N、DHW、C） | - |
| `DoBufferCalculate()` | 计算各 buffer 大小 | 同左 | - |
| `DoBlockTiling()` | 核间 block 划分 | 同左 | - |
| `DoOpTiling()` / `DoLibApiTiling()` | 生成 tiling 数据 | 同左 | 计算 threadNums/blockNums 并 `SetBlockDim` |
| `GetTilingKey()` | 组装 `GET_TPL_TILING_KEY(...)` | 同左 | 同左 |
| `GetWorkspaceSize()` | 申请 workspace（含 16MB 系统 ws） | 同左 | 同左 |
| `PostTiling()` | `SetBlockDim` / 本地内存设置 | 同左 | `SetLocalMemorySize`/`SetScheduleMode` |
| `REGISTER_TILING_TEMPLATE("AvgPool3DGrad", Class, 优先级)` | 注册，优先级 0/1/... | 同左 | 同左 |

### 6.4 op_kernel/arch35/avg_pool3_d_grad_tiling_key.h

参考 `avg_pool_v2_grad/op_kernel/arch35/avg_pool_v2_grad_tiling_key.h`：

| 接口 | 说明 |
|---|---|
| `ASCENDC_TPL_ARGS_DECL(AvgPool3DGrad, ...)` | 声明模板参数：`schMode(NCDHW/NDHWC/SIMT), format, isInt32Meet, isPad, isCheckRange, countIncludePad, hasDivisor` |
| `ASCENDC_TPL_SEL(...)` / `ASCENDC_TPL_ARGS_SEL(...)` | 将各参数组合关联到对应 tiling 数据结构（NCDHWTilingData / NDHWCTilingData / SimtTilingData） |

### 6.5 op_kernel/arch35/avg_pool3_d_grad_tiling_data.h

参考 `avg_pool_v2_grad/op_kernel/arch35/avg_pool_v2_grad_tiling_data.h`：
定义 `AvgPool3DGradNCDHWTilingData`、`AvgPool3DGradNDHWCTilingData`、`AvgPool3DGradSimtTilingData`
（含 N/C/D/H/W、kSizeD/H/W、strideD/H/W、pad(6)、divisorOverride、countIncludePad、切分信息等）。

### 6.6 op_kernel（入口 + arch35/*.h）

| 文件/接口 | 说明 |
|---|---|
| `avg_pool3_d_grad.cpp` | kernel 入口 `avg_pool3_d_grad(...)`，`#if __CCE_AICORE__==310` 条件编译：arch35 模板分发 + legacy 原逻辑 |
| `arch35/avg_pool3_d_grad_ncdhw_kernel.h` | NCDHW kernel |
| `arch35/avg_pool3_d_grad_ndhwc_kernel.h` | NDHWC kernel |
| `arch35/avg_pool3_d_grad_simt.h` | SIMT kernel |
| `arch35/avg_pool3_d_grad_base.h` | 公共基类/工具（scatter 累加、divisor 计算） |

### 6.7 examples / tests

| 文件 | 接口/说明 |
|---|---|
| `examples/arch35/test_aclnn_avg_pool3_d_grad.cpp` | 通过 `aclnnAvgPool3dBackward` 调用并校验 |
| `tests/ut/op_host/arch35/test_avg_pool3_d_grad_tiling.cpp` | 参考 `avg_pool_v2_grad/tests/ut/op_host/arch35/test_avg_pool_v2_grad_tiling.cpp`，用 `KernelRunContextFaker`/`TilingContextFaker` 驱动 tiling 入口 |
| `tests/ut/op_host/arch35/test_avg_pool3_d_grad_infershape.cpp` | infershape 单测 |

## 8. 验收标准

- `AvgPool3DGrad` 在 ascend950 可通过 aclnn 接口跑通 NCDHW、NDHWC、SIMT 三种 scheme。
- `op_host` tiling 单测与 ST 用例通过，与 PyTorch / 现有 legacy 结果一致（1e-8 精度）。
- legacy（910B / 910 93）实现不受影响，回归通过。
