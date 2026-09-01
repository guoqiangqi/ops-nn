# 目录

- [1 需求背景](#1-需求背景)
- [2 模型分析](#2-模型分析)
  - [2.1 概述](#21-概述)
  - [2.2 数学背景](#22-数学背景)
    - [2.2.1 Lp 范数](#221-lp-范数)
    - [2.2.2 与相关算子的关系](#222-与相关算子的关系)
    - [2.2.3 数值特性](#223-数值特性)
  - [2.3 典型模型场景](#23-典型模型场景)
    - [2.3.1 场景 1：特征提取网络中的全局池化](#231-场景-1特征提取网络中的全局池化)
    - [2.3.2 场景 2：3D 医学图像处理](#232-场景-23d-医学图像处理)
    - [2.3.3 场景 3：稀疏特征正则化](#233-场景-3稀疏特征正则化)
  - [2.4 调用方式建议](#24-调用方式建议)
  - [2.5 总结](#25-总结)
- [3 竞品分析 - TensorFlow](#3-竞品分析---tensorflow)
- [4 竞品分析 - PyTorch](#4-竞品分析---pytorch)
  - [4.1 算子基本信息](#41-算子基本信息)
  - [4.2 对外接口与 dtype](#42-对外接口与-dtype)
  - [4.3 算子声明](#43-算子声明)
  - [4.4 实现评估](#44-实现评估)
  - [4.5 NPU 可迁移性](#45-npu-可迁移性)
- [5 CANN 方案分析](#5-cann-方案分析)
  - [5.1 算子概述](#51-算子概述)
  - [5.2 交付件覆盖总览](#52-交付件覆盖总览)
  - [5.3 GEIR 原型](#53-geir-原型)
    - [5.3.1 注册信息](#531-注册信息)
    - [5.3.2 类型支持矩阵](#532-类型支持矩阵)
  - [5.4 OpDef 定义](#54-opdef-定义)
  - [5.5 InferShape 实现](#55-infershape-实现)
  - [5.6 Tiling 实现](#56-tiling-实现)
    - [5.6.1 TilingKey 模板划分](#561-tilingkey-模板划分)
    - [5.6.2 TPL_SEL 组合](#562-tpl_sel-组合)
    - [5.6.3 Tiling 流程](#563-tiling-流程)
    - [5.6.4 关键设计](#564-关键设计)
  - [5.7 Kernel 实现](#57-kernel-实现)
    - [5.7.1 Kernel 类结构](#571-kernel-类结构)
    - [5.7.2 计算流程](#572-计算流程)
    - [5.7.3 Power 计算分派](#573-power-计算分派)
    - [5.7.4 PostElewise 分派](#574-postelewise-分派)
  - [5.8 op-plugin 适配](#58-op-plugin-适配)
- [6 框架差异对比](#6-框架差异对比)
- [7 客户需求](#7-客户需求)
  - [7.1 网络信息](#71-网络信息)
  - [7.2 运行环境](#72-运行环境)
  - [7.3 调用方式](#73-调用方式)
- [8 需求分析总结](#8-需求分析总结)
  - [8.1 交付件](#81-交付件)
  - [8.2 API 接口设计](#82-api-接口设计)
    - [8.2.1 ACLNN 接口设计](#821-aclnn-接口设计)
    - [8.2.2 GEIR 设计](#822-geir-设计)
    - [8.2.3 框架兼容性](#823-框架兼容性)

---

## 1 需求背景

GlobalLpPool（全局 Lp 池化）是一种全局池化操作，对输入张量的空间维度进行 Lp 范数归约。其核心公式为 `y = (sum(|x|^p))^(1/p)`，其中 p 为 Lp 范数指数（默认 2.0，即 L2 范数），空间维度归约为 1（keepdims=True）。该算子兼容 ONNX GlobalLpPool 算子。

算子接受 4D (NCHW) 或 5D (NCD0D1D2) 输入，对每个 (N, C) 通道的空间维度独立计算 Lp 范数。支持 FLOAT、FLOAT16、BFLOAT16 三种数据类型，Format 为 ND。

本次需求目标：
- **目标芯片**：Ascend 950PR/Ascend 950DT（arch35）
- **目标框架**：GEIR 图模式调用
- **支持 dtype**：FLOAT16、FLOAT、BFLOAT16
- **开发方式**：Ascend C（regbase 路线）
- **工作流截断点**：产出 REQUIREMENTS.md、spec.yaml、DESIGN.md 并验证正确性

## 2 模型分析

[source.md](research/model_research.md)

### 2.1 概述

GlobalLpPool（全局 Lp 池化）是一种全局池化操作，对输入张量的空间维度进行 Lp 范数归约。其数学定义为：

$$y = \left(\sum |x|^p\right)^{1/p}, \quad \text{keepdims=True}$$

其中 $p$ 为 Lp 范数的指数（默认 $p=2$，即 L2 范数），空间维度被归约为 1。该算子兼容 ONNX GlobalLpPool 算子。

### 2.2 数学背景

#### 2.2.1 Lp 范数

Lp 范数是向量范数的推广，定义为：

$$\|x\|_p = \left(\sum_{i=1}^{n} |x_i|^p\right)^{1/p}$$

当 $p=1$ 时为 L1 范数（绝对值之和），$p=2$ 时为 L2 范数（欧几里得范数），$p \to \infty$ 时逼近最大值范数。

在 GlobalLpPool 中，对每个通道 $c$ 的空间维度独立计算 Lp 范数：

$$y_{n,c} = \left(\sum_{h,w} |x_{n,c,h,w}|^p\right)^{1/p}$$

#### 2.2.2 与相关算子的关系

- **GlobalAveragePool**：当 $p=1$ 时，GlobalLpPool 退化为 GlobalAveragePool 的分子部分（缺少除以元素个数的步骤）。
- **GlobalLpNorm**：在 PyTorch 中，`F.lp_pool` 实现了 Lp 池化，但包含额外的归一化（除以 kernel_size）。
- **ReduceSum + Power**：GlobalLpPool 可分解为 PreElewise(|x|^p) → ReduceSum → PostElewise(^(1/p)) 三步。

#### 2.2.3 数值特性

- **$p=1$ 路径**：仅需 Abs 操作，无指数运算，精度最高。
- **$p=2$ 路径**：仅需 Mul (x*x) 操作，避免 Abs+Pow 链，精度较高。
- **通用 $p$ 路径**：需 Abs → Ln → Muls → Exp 链实现 $|x|^p$，数值精度受 Ln/Exp 影响。
  - 当 $|x|=0$ 时，$\ln(0) = -\infty$，Exp 后为 0，结果正确但需注意 NaN 传播。
  - 当 $|x|$ 极大时，$|x|^p$ 可能溢出（fp16 尤其敏感）。

### 2.3 典型模型场景

#### 2.3.1 场景 1：特征提取网络中的全局池化

在 CNN 分类网络中，GlobalLpPool 可作为全局池化层替代 GlobalAveragePool，使用 L2 范数聚合空间特征。

| 项 | 说明 |
|:---|:---|
| 输入 | 4D (NCHW) 特征图，如 [1, 64, 32, 32] |
| 属性 | p=2.0 (L2 范数) |
| 输出 | [N, C, 1, 1] 全局特征向量 |
| 计算逻辑 | 对每个通道的 H×W 空间维度计算 L2 范数 |

#### 2.3.2 场景 2：3D 医学图像处理

在 3D 卷积网络中处理体数据（如 CT/MRI），GlobalLpPool 对 5D 输入的空间维度进行归约。

| 项 | 说明 |
|:---|:---|
| 输入 | 5D (NCD0D1D2) 体数据，如 [1, 32, 4, 8, 8] |
| 属性 | p=2.0 |
| 输出 | [N, C, 1, 1, 1] |
| 计算逻辑 | 对 D0×D1×D2 空间维度计算 Lp 范数 |

#### 2.3.3 场景 3：稀疏特征正则化

使用 L1 范数（p=1）进行全局池化，鼓励特征稀疏性，用于正则化场景。

| 项 | 说明 |
|:---|:---|
| 输入 | 4D (NCHW) 特征图，如 [2, 32, 4, 4] |
| 属性 | p=1.0 (L1 范数) |
| 输出 | [N, C, 1, 1] |
| 计算逻辑 | 对空间维度取绝对值后求和 |

### 2.4 调用方式建议

- **推荐场景**：特征提取网络的全局池化层，需要 L2 或 L1 范数聚合空间特征时使用。
- **不推荐场景**：需要可学习参数的池化（应使用 AdaptiveAvgPool + 后续 FC）；需要非固定 kernel 的局部池化（应使用 LpPool）。
- **参数建议**：默认 p=2.0 适用于大多数场景；p=1.0 适用于稀疏正则化；p>2 时注意 fp16 溢出风险。

### 2.5 总结

GlobalLpPool 是一个 Reduction 类算子，核心计算链为 PreElewise(|x|^p) → ReduceSum → PostElewise(^(1/p))。支持 4D (NCHW) 和 5D (NCD0D1D2) 输入，空间维度归约为 1（keepdims=True）。算子对 p 值有快速路径优化（p=1 走 Abs，p=2 走 Mul，其余走 Abs→Ln→Muls→Exp 通用链）。

## 3 竞品分析 - TensorFlow

❌ 未定位到 TensorFlow 中有直接对应的 GlobalLpPool 算子。TensorFlow 无独立的 GlobalLpPool 实现。

## 4 竞品分析 - PyTorch

[source.md](research/opensource/pytorch/code_design.md)

### 4.1 算子基本信息

| 项 | 说明 |
|:---|:---|
| 算子名称 | PyTorch 无直接对应的 GlobalLpPool 算子 |
| 对标框架 | ONNX GlobalLpPool（ONNX opset 2+） |
| PyTorch 相关 API | `torch.nn.functional.lp_pool2d`（局部 Lp 池化，非全局） |
| 设备支持 | CPU / CUDA |

### 4.2 对外接口与 dtype

PyTorch 的 `F.lp_pool2d` 是局部 Lp 池化，计算公式为 `((sum(|x|^p)) / kernel_size)^(1/p)`，与 GlobalLpPool 的差异在于：
1. 局部池化而非全局池化（有 kernel_size 和 stride 参数）
2. 额外除以 kernel_size 进行归一化

ONNX GlobalLpPool 无 kernel_size 参数，直接对全部空间维度做 Lp 归约，不除以元素个数。

### 4.3 算子声明

ONNX GlobalLpPool 定义（opset 2+）：

```protobuf
GlobalLpPool {
  inputs: X (T)
  outputs: Y (T)
  attributes: p (int, default 2)
  type_constraints: T = tensor(float16), tensor(float), tensor(bfloat16)
}
```

- 输入 X：4D (NCHW) 或 5D (NCDHW)
- 属性 p：Lp 范数指数，默认 2
- 输出 Y：与输入同 dtype，空间维度为 1

### 4.4 实现评估

| 对比项 | ONNX GlobalLpPool | PyTorch F.lp_pool2d |
|:-------|:------------------|:-------------------|
| 池化范围 | 全局（全部空间维度） | 局部（kernel_size 窗口） |
| 归一化 | 无（纯 Lp 范数） | 除以 kernel_size |
| p 类型 | int | float |
| 输出 shape | 空间维度=1 | 空间维度按 stride 计算 |

### 4.5 NPU 可迁移性

ONNX GlobalLpPool 可直接迁移到 CANN Ascend C 实现：
- 公式一致：`y = (sum(|x|^p))^(1/p)`
- dtype 一致：fp16, fp32, bf16
- 空间维度归约逻辑一致

PyTorch `F.lp_pool2d` 由于含局部窗口和归一化，不可直接迁移，但可作为局部 LpPool 算子的参考。

## 5 CANN 方案分析

[source.md](research/cann/code_design.md)

### 5.1 算子概述

GlobalLpPool 是 CANN ops-nn 算子仓中的一个 Reduction 类算子，对输入张量的空间维度进行全局 Lp 池化计算。目标平台为 Ascend 950（arch35），采用 regbase 路线开发。

### 5.2 交付件覆盖总览

| 交付件 | 状态 | 路径 |
|:-------|:-----|:-----|
| GEIR 原型 | 已找到 | op_graph/global_lp_pool_proto.h |
| OpDef | 已找到 | op_host/global_lp_pool_def.cpp |
| 信息库 | 已找到 | op_host/config/ascend950/ |
| aclnn API | 未找到 | 暂无 aclnn 接口（当前仅 GEIR 调用） |
| InferShape | 已找到 | op_host/global_lp_pool_infershape.cpp |
| Tiling | 已找到 | op_host/arch35/global_lp_pool_tiling_arch35.cpp |
| Kernel | 已找到 | op_kernel/arch35/global_lp_pool.cpp + global_lp_pool_kernel.h |
| 融合 PASS | 未找到 | 暂无 |
| 框架注册 | 未找到 | 暂无 op-plugin 适配 |
| Torchair | 未找到 | 暂无 |
| op-plugin | 未找到 | 暂无 |

### 5.3 GEIR 原型

#### 5.3.1 注册信息

```cpp
REG_OP(GlobalLpPool)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .ATTR(p, Float, 2.0)
    .OP_END_FACTORY_REG(GlobalLpPool)
```

#### 5.3.2 类型支持矩阵

| 输入 x | 属性 p | 输出 y | Format |
|:-------|:-------|:-------|:-------|
| DT_FLOAT16 | Float(2.0) | DT_FLOAT16 | ND |
| DT_FLOAT | Float(2.0) | DT_FLOAT | ND |
| DT_BF16 | Float(2.0) | DT_BF16 | ND |

### 5.4 OpDef 定义

OpDef 中 Input x 支持 bf16/fp16/fp32，Format 为 ND，启用 AutoContiguous。属性 p 为 OPTIONAL float，默认 2.0f。Output y 与输入同 dtype。

AICore 配置：
- DynamicCompileStaticFlag = true（静态 shape 统一 kernel）
- DynamicFormatFlag = false（固定 ND）
- DynamicRankSupportFlag = true
- DynamicShapeSupportFlag = true
- PrecisionReduceFlag = true

### 5.5 InferShape 实现

InferShape 逻辑：
1. 获取输入 shape
2. 处理 unknown rank（输出也设为 unknown rank）
3. 校验 rank 必须为 4 或 5
4. keepdims=True：输出 rank 与输入相同，前 2 维（N, C）保持不变，空间维度（2 到 rank-1）全部设为 1

### 5.6 Tiling 实现

#### 5.6.1 TilingKey 模板划分

两个模板参数（ASCENDC_TPL_BOOL）：
- `isEmptyTensor` (0=normal, 1=empty)
- `isTailR` (0=tail-A, 1=tail-R)

#### 5.6.2 TPL_SEL 组合

| TPL_SEL | isEmptyTensor | isTailR | 场景 |
|:--------|:--------------|:--------|:-----|
| 0 | 0 | 1 | normal, tail-R |
| 1 | 1 | 0 | empty tensor |

#### 5.6.3 Tiling 流程

1. GetPlatformInfo：获取 UB size、core num、block size
2. GetShapeAttrsInfo：获取 dtype、shape、p 属性
3. FusedAxis：合并 A 轴（N*C）和 R 轴（H*W 或 D0*D1*D2），检测空 tensor
4. 空 tensor 短路：EMPTY_A (usedCoreNum=0) / EMPTY_R (填充 0.0f)
5. CalcAUbFactor：基于 cacheLineSize(512B) 和 coreNum 计算 aUbFactor
6. CalcRFromBudget：基于 UB 预算反推 rUbFactor
7. TryExpandA：R 全载时尝试扩大 aUbFactor
8. CheckCacheBufConstraint：二分缓存树超过 16KB 时缩减 aUbFactor
9. CalcBufferSizes：计算各 buffer 大小（含 VF LoadAlign 过读保护 +128B/+256B）
10. CalcMultiCoreSplit：大小核均衡分核
11. SetAndPrintTilingData：填充 TilingData + OP_LOGD 打印

#### 5.6.4 关键设计

- **cacheBuf 16KB 恒定**：二分缓存树专用 buffer
- **VF LoadAlign 过读保护**：fp32 LoadAlign 访问 256B (64 lanes)，b16 访问 128B，不足时需 padding
- **cacheLevelStride**：32B 对齐的 per-layer stride，满足 VF LoadAlign 要求
- **p 值快速路径**：p=1→Abs，p=2→Mul，其余→Abs→Ln→Muls→Exp

### 5.7 Kernel 实现

#### 5.7.1 Kernel 类结构

`GlobalLpPoolKernel<D_T, isEmptyTensor, isTailR>` 模板类，包含：
- preInQue_ (TQue, DB=2)：输入数据双缓冲
- tmpBuf_ (TBuf, copies=2)：Phase A 主+尾配对
- cacheBuf_ (TBuf, single)：16KB 二分缓存树
- outQue_ (TQue, single)：输出缓冲

#### 5.7.2 计算流程

1. CopyInChunk：DataCopyPad 搬入数据到 preInQue
2. PreElewiseVf：Cast 到 fp32 + Power(|x|^p)
3. MergeTmpBufVf：主块+尾块合并
4. ReduceSumOnTmp0：ReduceSum (Pattern::AR)
5. DoCachingVf：二分缓存树吸收
6. PostElewiseVf：逆幂 (^(1/p)) + Cast 回原 dtype
7. CopyOutFn：DataCopyPad 搬出

#### 5.7.3 Power 计算分派

- p=1.0：AbsLoopVf（仅 Abs）
- p=2.0：Mul（x*x，省略 Abs）
- 其余 p：GeneralPowerVf（Abs→Ln→Muls→Exp）

#### 5.7.4 PostElewise 分派

- invP=1.0 (p=1)：直接 Cast 回原 dtype
- invP=0.5 (p=2)：Sqrt + Cast
- 其余 invP：Ln→Muls→Exp + Cast

### 5.8 op-plugin 适配

当前无 op-plugin 适配，算子仅通过 GEIR（图模式）调用。调用样例见 `examples/arch35/test_geir_global_lp_pool.cpp`。

## 6 框架差异对比

| 对比项 | ONNX GlobalLpPool | CANN GlobalLpPool | PyTorch F.lp_pool2d |
|:-------|:------------------|:------------------|:-------------------|
| 算子名 | GlobalLpPool | GlobalLpPool | lp_pool2d |
| 核心公式 | (sum(\|x\|^p))^(1/p) | (sum(\|x\|^p))^(1/p) | (sum(\|x\|^p)/k)^(1/p) |
| 数值稳定性 | 无特殊处理 | fp32 累加 + p 快速路径 | 无特殊处理 |
| 类型支持 | fp16, fp32, bf16 | fp16, fp32, bf16 | fp16, fp32 |
| 参数差异 | p (int, default=2) | p (float, default=2.0) | p (float), kernel_size, stride |
| 计算精度 | 累加精度取决于实现 | fp32 中间累加，保证精度 | fp32 中间累加 |
| 算法实现 | 框架内部 | regbase: PreElewise→ReduceSum→PostElewise | 局部窗口迭代 |
| workspace 使用 | 不适用 | sysWorkspaceSize | 不适用 |

## 7 客户需求

来源：**用户给定 / 默认假设**

### 7.1 网络信息

GlobalLpPool 为通用算子，适用于 CNN 分类网络的全局池化层、3D 医学图像处理、稀疏特征正则化等场景。无特定网络绑定。

### 7.2 运行环境

芯片平台：Ascend 950PR/Ascend 950DT（arch35）

### 7.3 调用方式

| 类别 | 描述 |
|:-----|:-----|
| 调用方式 | GEIR 图模式调用 |
| 调用框架 | CANN GE（graph engine） |

## 8 需求分析总结

来源：基于竞品分析、模型分析、客户需求推导

### 8.1 交付件

| 交付件 | 是否需要 | 备注 |
|:-------|:---------|:-----|
| OpDef | 是 | 算子定义文件，已实现 |
| 信息库 | 是 | 算子信息配置，已实现 |
| infershape | 是 | Shape 推导实现，已实现 |
| tiling | 是 | Ascend C Tiling 策略，已实现 |
| kernel | 是 | Ascend C Kernel 核心实现，已实现 |
| GEIR | 是 | 图模式 IR 注册，已实现 |
| aclnnAPI | 否 | 当前仅 GEIR 调用，暂不需要 |
| PyTorch Eager | 否 | 当前无 op-plugin 适配需求 |

### 8.2 API 接口设计

#### 8.2.1 ACLNN 接口设计

当前算子仅支持 GEIR 图模式调用，暂无 ACLNN 单算子接口。如后续需要单算子调用，可补充 aclnn 接口：

```cpp
aclnnStatus aclnnGlobalLpPoolGetWorkspaceSize(
    const aclTensor* x,        // 输入张量，4D(NCHW)或5D(NCD0D1D2)，fp16/fp32/bf16
    float p,                   // Lp范数指数，默认2.0
    const aclTensor* y,        // 输出张量，与x同dtype，空间维度为1
    uint64_t* workspaceSize, aclOpExecutor** executor);
aclnnStatus aclnnGlobalLpPool(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
```

#### 8.2.2 GEIR 设计

| 字段分组 | 字段名 | 字段类型 | 字段类型范围 | 默认值 | Format | 说明 |
|:---------|:-------|:---------|:------------|:-------|:-------|:-----|
| INPUT | x | Tensor | f16/f32/bf16 | NA | ND | 4D(NCHW)或5D(NCD0D1D2)输入 |
| ATTR | p | Float | (0, +∞) | 2.0 | - | Lp范数指数 |
| OUTPUT | y | Tensor | f16/f32/bf16 | NA | ND | 全局Lp池化结果，空间维度为1 |

#### 8.2.3 框架兼容性

CANN GlobalLpPool 与 ONNX GlobalLpPool 公式完全一致 `(sum(|x|^p))^(1/p)`，dtype 支持范围一致（fp16/fp32/bf16）。差异仅在于 p 的数据类型（ONNX 为 int，CANN 为 float），CANN 的 float 类型是 ONNX int 类型的超集，兼容性良好。
