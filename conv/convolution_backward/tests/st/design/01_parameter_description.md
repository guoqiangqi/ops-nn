# aclnnConvolutionBackward 3D outputPadding 参数描述

> 限制条件来源：ops-nn 代码仓 `/conv/convolution_backward/op_api/` 下 outputPadding 相关新开发代码
> aclnn 文档：预装快照 `references/aclnnConvolutionBackward.md`（2026-05-13）

## 参数表（11 列标准格式）

| 参数名 | 输入/输出 | 类型 | 数据格式 | 维度(shape) | dtype | 取值范围 | 是否必填 | 非连续 | 补充说明 | 来源 |
|--------|----------|------|---------|------------|-------|---------|---------|--------|---------|------|
| gradOutput | 输入 | aclTensor | NCDHW | 5D | FLOAT/FLOAT16/BFLOAT16 | 见约束 | 是 | 支持 | transposed=false: shape 由正向公式推导; transposed=true: 扮演"正向输入"角色, shape=[N,Cin,Din,Hin,Win] | aclnn文档 + checker.cpp:510-527 |
| input | 输入 | aclTensor | NCDHW | 5D | FLOAT/FLOAT16/BFLOAT16 | 见约束 | 是 | 支持 | transposed=false: shape=[N,Cin,Din,Hin,Win]; transposed=true: 扮演"正向输出"角色, shape 由转置卷积公式推导 | aclnn文档 + checker.cpp:612-616 |
| weight | 输入 | aclTensor | NCDHW | 5D | FLOAT/FLOAT16/BFLOAT16 | 见约束 | 是 | 支持 | transposed=false: [Cout, Cin/groups, kD, kH, kW]; transposed=true: [Cin, Cout/groups, kD, kH, kW] | aclnn文档 + checker.cpp:614 |
| biasSizes | 输入 | aclIntArray | - | 长度=1 | INT64 | [1, ∞) | 是 | × | transposed=false: [Cout]; transposed=true: [Cout_per_group * groups] | aclnn文档:172-173 |
| stride | 输入 | aclIntArray | - | 长度=3 | INT64 | ≥1 | 是 | × | A2: strideD≥1, strideH/W∈[1,63]; A3/950: strideD∈[1,1000000], strideH/W∈[1,2147483646] | aclnn文档:519-527 |
| padding | 输入 | aclIntArray | - | 长度=3 | INT64 | ≥0 | 是 | × | A2: paddingD≥0, paddingH/W∈[0,255]; 3D 不支持 6 维 padding | aclnn文档:529-537 |
| dilation | 输入 | aclIntArray | - | 长度=3 | INT64 | ≥1 | 是 | × | A2: [1,255]; 950: dilationD∈[1,1000000], dilationH/W∈[1,2147483646] | aclnn文档:539-547 |
| transposed | 输入 | bool | - | - | - | false/true | 是 | × | **本次限制条件重点覆盖 true** | 限制条件 |
| outputPadding | 输入 | aclIntArray | - | 长度=3 | INT64 | 见下方详细说明 | 是 | × | **本次限制条件核心参数**，详见下方 outputPadding 约束专题 | checker.cpp:459-483 + convolutionbackward.cpp:199-222,836-844 |
| groups | 输入 | int | - | - | INT32 | [1, 65535] | 是 | × | groups × weight[1] = input_C (transposed=false) 或 gradOutput_C (transposed=true) | aclnn文档:248-250 |
| outputMask | 输入 | aclBoolArray | - | 长度=3 | bool | 6 种有效组合 | 是 | × | 排除 [F,F,F] 和 [F,F,T]; 有效: [T,F,F],[F,T,F],[T,T,F],[T,F,T],[F,T,T],[T,T,T] | checker + 模板默认 |
| cubeMathType | 输入 | int8 | - | - | INT8 | 0/1/2/3 | 是 | × | A2: FP32 输入下 0/3 不支持; 本次使用 [1,2] | aclnn文档:561-576 |
| gradInput | 输出 | aclTensor | NCDHW | 5D | 同 input | - | 条件输出 | × | dtype==input.dtype; shape==input.shape; outputMask[0]=false 时为 nullptr | aclnn文档:289-298 |
| gradWeight | 输出 | aclTensor | NCDHW | 5D | 同 weight | - | 条件输出 | × | dtype==weight.dtype; shape==weight.shape; outputMask[1]=false 时为 nullptr | aclnn文档:302-310 |
| gradBias | 输出 | aclTensor | ND | 1D | 同 gradOutput | - | 条件输出 | × | shape=[Cout]; outputMask[2]=false 时为 nullptr | aclnn文档:316-324 |

## outputPadding 约束专题

### 取值规则（来源：`convolution_backward_checker.cpp`）

| 条件 | outputPadding 取值约束 | 代码位置 |
|------|----------------------|---------|
| transposed=false | 所有元素必须为 0 | checker.cpp:475-483 |
| transposed=true | 所有元素 ≥ 0 | checker.cpp:459-465 |
| transposed=true + 3D | outputPadding[i] < stride[i]（严格小于） | checker.cpp:466-474 |
| transposed=true + 8bit dtype | 所有元素必须为 0（DT_HIFLOAT8/FLOAT8_E4M3FN） | checker.cpp:298-304 |
| 3D 场景 | 数组长度必须为 3（= inputDim - 2） | checker.cpp:600-605 |

### 内部处理流程（来源：`aclnn_convolution_backward.cpp` + `convolutionbackward.cpp`）

| 步骤 | 处理 | 代码位置 |
|------|------|---------|
| 1 | 3D D-H 维度交换：`SwapDHInArray3(outputPadding)` | aclnn_convolution_backward.cpp:2880-2884 |
| 2 | 3 元素→5 元素扩展（NCDHW）：`{0, 0, opD, opH, opW}` | convolutionbackward.cpp:836-844 |
| 3 | V2 路由判定：隐式 outputPadding > 0 → 路由到 Conv3DBackpropFilterV2 | convolutionbackward.cpp:199-222 |
| 4 | 非 V2 路径拒绝非零 outputPadding | convolutionbackward.cpp:905-911 |

### 隐式 outputPadding 计算（V2 路由）

```
implicit_outputPadding[i] = sizeIn[i] - ((sizeOut[i] - 1) * stride[i] + (kernelSize[i] - 1) * dilation[i] - 2 * padding[i] + 1)
```

当 implicit_outputPadding > 0 时路由到 Conv3DBackpropFilterV2。

### 转置卷积 shape 公式（transposed=true）

```
input_shape[i] = (gradOutput_shape[i] - 1) * stride[i] - 2 * padding[i] + outputPadding[i] + dilation[i] * (kernel[i] - 1) + 1
```

其中 gradOutput 在 transposed=true 时扮演"正向输入"角色，input 扮演"正向输出"角色。

### 已知 Bug 修复（来源：`BUGFIX_output_padding_1d_2d.md`）

1D/2D 转置卷积 outputPadding 维度映射已修复：
- 1D：`output_padding[0]` → W 维度（修复前错误映射到 H）
- 2D：`output_padding[0]` → H，`output_padding[1]` → W
- 修复文件：`aclnn_convolution_backward.cpp:2997-3005`
