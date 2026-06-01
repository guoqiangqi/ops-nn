# aclnnConvolutionBackward outputPadding 需求文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本：3D outputPadding 特性（含 transposed=true） | 2026-06-18 | - |

## 1. 需求背景

- **需求来源**: aclnnConvolutionBackward 接口在 3D（NCDHW）场景下完善 outputPadding 参数支持，覆盖 transposed=true（转置卷积反向）场景下 outputPadding 非零取值的完整链路（host 校验 → API 维度转换 → L0 kernel 路由 → kernel 计算）。
- **基线对齐**:
  - [x] 框架 API（PyTorch `torch.ops.aten.convolution_backward`，outputPadding 参数对齐）
  - [ ] 论文公式
  - [ ] 用户给定公式

### 已有代码现状

| 模块 | 现状 | 本次需求 |
|------|------|---------|
| op_api checker | 已实现 outputPadding 基础校验（非空、transposed=false 全零、transposed=true 范围 [0,stride)） | 验证 3D 场景覆盖完整性 |
| op_api dispatch | 已实现 3D D-H swap + 3→5 元素扩展 + V2 路由判定 | 验证转置卷积路径正确性 |
| L0 kernel | Conv3DBackpropFilterV2 已接收 output_padding 属性；非 V2 路径拒绝非零 outputPadding | 确认 V2 路由与 outputPadding 联动 |
| 1D/2D 路径 | 已修复 outputPadding 维度映射 bug（1D→W, 2D→H/W） | 3D 路径需确认无同类问题 |

## 2. 运行环境

- **服务器型号**: Atlas A2 训练系列 / Atlas A3 训练系列 / Ascend 950PR/950DT
- **芯片号**: Ascend 910B / Ascend 950
- **编译宏架构**: DAV_2201（A2/A3）/ DAV_3510（950）

## 3. 调用方式

| 调用方式 | 是否支持 |
|---------|---------|
| ACLNN 调用 | ✅ |
| torch_npu 单算子 | ✅（通过 `torch.ops.aten.convolution_backward`） |
| torch.compile 入图 | - |
| GE 图模式-静态 shape | - |
| GE 图模式-动态 shape | - |

## 4. 算子规格

### 4.1 基本信息

- **算子名称**: aclnnConvolutionBackward
- **数学公式**:

  **transposed=false（普通卷积反向）**：

  正向输出尺寸：
  $$D_{out}=\lfloor \frac{D_{in}+2 \cdot padding[0]-dilation[0] \cdot (kD - 1) - 1}{stride[0]}+1 \rfloor$$
  H、W 维度同理。

  **transposed=true（转置卷积反向）**：

  转置卷积输出尺寸（即 input 的 shape）：
  $$D_{in}=(D_{out}-1) \cdot stride[0]-2 \cdot padding[0]+outputPadding[0]+dilation[0] \cdot (kD-1)+1$$
  H、W 维度同理。

- **仓规划**: ops-nn/conv/convolution_backward

### 4.2 输入输出规格

#### 输入

| 参数名 | 类型 | shape | dtype | 说明 |
|--------|------|-------|-------|------|
| gradOutput | aclTensor | 5D (NCDHW) | FLOAT/FLOAT16/BFLOAT16 | transposed=false: 由正向公式推导; transposed=true: [N, Cin, Din, Hin, Win] |
| input | aclTensor | 5D (NCDHW) | FLOAT/FLOAT16/BFLOAT16 | transposed=false: [N, Cin, Din, Hin, Win]; transposed=true: 由转置公式推导 |
| weight | aclTensor | 5D (NCDHW) | FLOAT/FLOAT16/BFLOAT16 | transposed=false: [Cout, Cin/groups, kD, kH, kW]; transposed=true: [Cin, Cout/groups, kD, kH, kW] |
| biasSizes | aclIntArray | 长度=1 | INT64 | [Cout] |
| stride | aclIntArray | 长度=3 | INT64 | ≥1 |
| padding | aclIntArray | 长度=3 | INT64 | ≥0 |
| dilation | aclIntArray | 长度=3 | INT64 | ≥1 |
| transposed | bool | - | - | false/true |
| outputPadding | aclIntArray | 长度=3 | INT64 | 见约束说明 |
| groups | int | - | INT32 | [1, 65535] |
| outputMask | aclBoolArray | 长度=3 | bool | 指定输出 gradInput/gradWeight/gradBias |
| cubeMathType | int8 | - | INT8 | 0/1/2/3 |

#### 输出

| 参数名 | 类型 | shape | dtype | 说明 |
|--------|------|-------|-------|------|
| gradInput | aclTensor | 5D (NCDHW) | 同 input | outputMask[0]=false 时为 nullptr |
| gradWeight | aclTensor | 5D (NCDHW) | 同 weight | outputMask[1]=false 时为 nullptr |
| gradBias | aclTensor | 1D (ND) | 同 gradOutput | outputMask[2]=false 时为 nullptr |

### 4.3 数据类型支持

- [x] fp32
- [x] fp16
- [x] bfloat16
- [ ] int8
- [ ] HIFLOAT8/FLOAT8_E4M3FN（仅 transposed=true 且 outputMask[0]=true 时支持，且 outputPadding 必须全零）

### 4.4 精度要求

- fp16: 双千分之一（atol=1e-3, rtol=1e-3）
- fp32: 双万分之一（atol=1e-4, rtol=1e-4）
- bfloat16: 双百分之一（atol=1e-2, rtol=1e-2）

## 5. ACLNN API 接口定义

### 5.1 接口声明

```cpp
aclnnStatus aclnnConvolutionBackwardGetWorkspaceSize(
    const aclTensor *gradOutput, const aclTensor *input, const aclTensor *weight,
    const aclIntArray *biasSizes, const aclIntArray *stride, const aclIntArray *padding,
    const aclIntArray *dilation, bool transposed, const aclIntArray *outputPadding,
    int groups, const aclBoolArray *outputMask, int8_t cubeMathType,
    aclTensor *gradInput, aclTensor *gradWeight, aclTensor *gradBias,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnConvolutionBackward(
    void *workspace, uint64_t workspaceSize,
    aclOpExecutor *executor, const aclrtStream stream);
```

### 5.2 参数说明

见 4.2 节输入输出规格表。

### 5.3 约束与限制

#### outputPadding 约束（核心）

| 条件 | 约束 | 代码来源 |
|------|------|---------|
| transposed=false | 所有元素必须为 0 | `convolution_backward_checker.cpp:475-483` |
| transposed=true | 所有元素 ≥ 0 | `convolution_backward_checker.cpp:459-465` |
| transposed=true + 3D | `outputPadding[i] < stride[i]`（严格小于） | `convolution_backward_checker.cpp:466-474` |
| transposed=true + 8bit dtype | 所有元素必须为 0 | `convolution_backward_checker.cpp:298-304` |
| 3D | 数组长度必须为 3 | `convolution_backward_checker.cpp:600-605` |

#### 内部处理流程

| 步骤 | 处理 | 代码来源 |
|------|------|---------|
| 1 | 3D D-H 维度交换 | `aclnn_convolution_backward.cpp:2880-2884` |
| 2 | 3→5 元素扩展（NCDHW）：`{0, 0, opD, opH, opW}` | `convolutionbackward.cpp:836-844` |
| 3 | V2 路由判定：隐式 outputPadding > 0 → Conv3DBackpropFilterV2 | `convolutionbackward.cpp:199-222` |
| 4 | 非 V2 路径拒绝非零 outputPadding | `convolutionbackward.cpp:905-911` |

#### 隐式 outputPadding 计算（V2 路由判定）

```
implicit_op[i] = sizeIn[i] - ((sizeOut[i]-1)*stride[i] + (kernel[i]-1)*dilation[i] - 2*padding[i] + 1)
```

当 `implicit_op > 0` 时路由到 Conv3DBackpropFilterV2。

#### 其他约束

- **dtype 一致性**: input/gradOutput/weight 三者 dtype 必须一致；gradInput.dtype==input.dtype；gradWeight.dtype==weight.dtype；gradBias.dtype==gradOutput.dtype
- **groups 约束**: groups × weight[1] = input_C（transposed=false）或 gradOutput_C（transposed=true）
- **公式一可行性**（transposed=false）: `(in + 2*pad) >= (k-1)*d + 1`
- **cubeMathType**: A2 平台 FP32 输入下 0/3 不支持

## 6. 图模式 IR 定义

不涉及。

## 7. 性能要求

无额外性能指标要求，以现有 Conv3DBackpropFilterV2 kernel 性能为基准。

## 8. 约束与要求

### 8.1 计算约束

- 转置卷积反向的 shape 推导必须严格使用公式：`in_size = (out_size-1)*stride - 2*padding + outputPadding + dilation*(kernel-1) + 1`
- 禁止采样 gradOutput 形状再"凑" input 形状
- outputPadding 在 transposed=false 时必须为全零，非零值应返回 `ACLNN_ERR_PARAM_INVALID`

### 8.2 已知 Bug 修复

1D/2D 转置卷积 outputPadding 维度映射已修复（`BUGFIX_output_padding_1d_2d.md`）：
- 1D：`output_padding[0]` → W 维度（修复前错误映射到 H）
- 2D：`output_padding[0]` → H，`output_padding[1]` → W
- 修复文件：`aclnn_convolution_backward.cpp:2997-3005`

### 8.3 测试覆盖要求

| 场景 | 覆盖要求 |
|------|---------|
| transposed=false + outputPadding=[0,0,0] | 基础回归 |
| transposed=true + outputPadding 全零 | 转置卷积退化场景 |
| transposed=true + outputPadding 非零（边界值 stride-1） | 核心新增场景 |
| transposed=true + outputPadding 异构（部分维零/部分维非零） | 维度独立性验证 |
| V2 路由（隐式 outputPadding > 0） | kernel 路由正确性 |
| 非 V2 路径 + 非零 outputPadding | 应返回错误码 |
