# AscendC SIMT 算子需求设计文档

## 文档信息

| 项目     | 内容                |
| -------- | ------------------- |
| 算子名称 | upsample_linear1d   |
| 文档版本 | v1.1（补充下采样语义、ND/NCL格式说明、scales类型映射、产品版本标注） |
| 创建日期 | 2026-06-08          |
| 芯片类型 | ascend950（本版本仅针对Ascend950/950PR/950DT开发，A2/A3不在当前开发范围；CANN社区版8.5文档显示A2/A3也支持aclnnUpsampleLinear1d，后续版本可扩展） |

---

## 1. 算子功能概述

### 1.1 功能描述与数学表达式

UpsampleLinear1d 对 3D 输入张量（形状为 [N, C, L]）在最后一个维度（长度维度 L）上进行线性插值长度调整（支持上采样和下采样），将输入长度从 L 变换到指定的 output_size 或通过 scale 因子计算的目标长度。当 scale > 1 或 output_size > L 时为上采样，当 scale < 1 或 output_size < L 时为下采样。

**数学公式**：

```
# alignCorners = True 时
对于输出位置 i (0 <= i < output_size):
    src_idx = i * (L - 1) / (output_size - 1)    # 当 output_size > 1
    src_idx = 0                                    # 当 output_size == 1
    
    w0 = floor(src_idx)
    w1 = min(w0 + 1, L - 1)
    lambda = src_idx - w0
    out[N, C, i] = (1 - lambda) * input[N, C, w0] + lambda * input[N, C, w1]

# alignCorners = False 时
对于输出位置 i (0 <= i < output_size):
    src_idx = scale * (i + 0.5) - 0.5
    src_idx = max(src_idx, 0)                      # clamp 到非负
    
    其中 scale = L / output_size（当 scale_attr <= 0）
    或    scale = 1 / scale_attr（当 scale_attr > 0）
    
    w0 = floor(src_idx)
    w1 = min(w0 + 1, L - 1)
    lambda = src_idx - w0
    out[N, C, i] = (1 - lambda) * input[N, C, w0] + lambda * input[N, C, w1]

# 特殊情况：L == output_size 时，直接复制
out = input  (逐元素)
```

### 1.2 计算逻辑说明

1. **缩放因子计算**：
   - alignCorners=True 且 output_size > 1：rwidth = (L - 1) / (output_size - 1)
   - alignCorners=True 且 output_size = 1：rwidth = 0（仅复制第一个元素）
   - alignCorners=False 且 scale > 0：rwidth = 1.0 / scale
   - alignCorners=False 且 scale <= 0：rwidth = L / output_size

2. **源索引计算**：
   - alignCorners=True：src_idx = rwidth * dst_index
   - alignCorners=False：src_idx = rwidth * (dst_index + 0.5) - 0.5，clamp到 >= 0

3. **线性插值**：对每个输出位置，找到相邻两个输入位置的值，按权重加权求和
   - w0lambda = 1 - lambda（左侧权重）
   - w1lambda = lambda（右侧权重）
   - 当源索引在边缘时（w0 = L-1），右侧取与左侧相同的值

4. **effective_output_size 的确定规则**（outputSize 属性始终存在，effective_output_size 取值取决于 alignCorners 与 scale）：
   - alignCorners=True：effective_output_size = outputSize[0]，scale 不参与决定输出长度
   - alignCorners=False 且 scale > 0：effective_output_size = floor(L * scale)，outputSize 属性值被覆盖
   - alignCorners=False 且 scale <= 0：effective_output_size = outputSize[0]，直接使用属性值

### 1.3 功能示例

```python
# 示例1：基本线性插值上采样（alignCorners=False）
import torch
x = torch.tensor([[1.0, 2.0, 3.0]]).unsqueeze(0)  # shape: [1, 1, 3]
result = torch.nn.functional.interpolate(x, size=5, mode="linear", align_corners=False)
# result: [1.0, 1.4, 2.0, 2.6, 3.0]
# 半像素偏移模式：src_idx = max(0, (i+0.5) * L/outputSize - 0.5)
# i=0: src=max(0,-0.2)=0.0 → 1.0
# i=1: src=0.4 → 0.6*1.0 + 0.4*2.0 = 1.4
# i=2: src=1.0 → 2.0
# i=3: src=1.6 → 0.4*2.0 + 0.6*3.0 = 2.6
# i=4: src=2.2 → w1=2(L-1),w1p=0 → 3.0
```

```python
# 示例2：对齐角点模式（alignCorners=True）
import torch
x = torch.tensor([[1.0, 4.0]]).unsqueeze(0)  # shape: [1, 1, 2]
result = torch.nn.functional.interpolate(x, size=4, mode="linear", align_corners=True)
# result: [1.0, 2.0, 3.0, 4.0]
# 角点对齐模式：src_idx = i * (2-1)/(4-1) = i/3
```

```python
# 示例3：使用 scale 参数（REG_OP属性名scale，aclnn参数名scales）
import torch
x = torch.randn(2, 3, 10)  # shape: [2, 3, 10]
result = torch.nn.functional.interpolate(x, scale_factor=2.0, mode="linear", align_corners=False)
# output_size = floor(10 * 2.0) = 20, result shape: [2, 3, 20]
```

### 1.4 边界条件处理

| 条件                      | 处理方式                                                    |
| ------------------------- | ----------------------------------------------------------- |
| output_size == 1          | alignCorners=True 时 rwidth=0，输出为 input[:, :, 0] 的复制 |
| input L == output_size    | 直接复制输入到输出，不做插值                                |
| 源索引 < 0（非alignCorners） | clamp 到 0                                                  |
| 源索引 > L-1              | 末端像素复制：w1 = min(w0+1, L-1)，当 w0=L-1 时 w1p=0     |
| scale <= 0                | 使用 outputSize 参数计算缩放因子                            |
| scale > 0                 | 使用 scale 参数，effective_output_size = floor(L * scale)            |
| 空 tensor（shape含0维）   | 不支持，报错                                                |
| NaN 输入                  | NaN 按IEEE754规则传播到输出                                |
| Inf 输入                  | Inf 按IEEE754规则参与乘加；混合±Inf或0*Inf场景可能产生NaN   |

### 1.5 应用场景

- 语音信号时域简单线性插值式长度调整：提高或降低语音序列长度（不含抗混叠滤波，非严格采样率转换）
- 序列长度调整：在序列模型中调整时间步长度（含上采样和下采样）
- 1D特征图分辨率变换：在1D卷积网络中提升或降低特征图分辨率
- 音频特征长度调整：音频特征的简单线性插值式长度变换（含上采样和下采样，非高质量重采样器）

---

## 2. 输入输出规格

### 2.1 典型网络用例

| 用例名                  | self shape/dtype          | outputSize | alignCorners | out shape/dtype           | 来源网络              |
| ----------------------- | ------------------------- | ---------- | ------------ | ------------------------- | --------------------- |
| 语音上采样              | [1, 128, 16000] float32   | [32000]    | False        | [1, 128, 32000] float32   | 语音合成模型          |
| 序列长度调整            | [8, 512, 100] float16     | [200]      | False        | [8, 512, 200] float16     | 序列到序列模型        |
| 1D特征上采样（角对齐）  | [2, 256, 50] bfloat16     | [100]      | True         | [2, 256, 100] bfloat16    | WaveNet               |

### 2.2 完整输入规格

| 输入名     | Shape      | Dtype                   | Layout | 说明                       |
| ---------- | ---------- | ----------------------- | ------ | -------------------------- |
| self       | (N, C, L)  | float16/float32/bfloat16 | ND/NCL | 输入张量，3D，支持非连续；ND格式下shape为[N,C,L]，NCL格式语义等价于ND |
| outputSize | (1)        | ListInt(REG_OP,元素int64)/aclIntArray(aclnn) | -      | 目标输出长度，Host侧属性（非device tensor）；REG_OP层为ListInt，aclnn层为aclIntArray |
| alignCorners | -        | bool                    | -      | 对齐模式，Host侧属性        |
| scale     | -          | Float(REG_OP)/double(aclnn的scales) | -      | 缩放因子，Host侧属性；REG_OP属性名`scale`(Float)映射到aclnn参数名`scales`(double)；alignCorners=False且scale>0时effective_output_size=floor(L*scale) |

### 2.3 完整输出规格

| 输出名 | Shape               | Dtype                   | Layout | 说明                |
| ------ | -------------------- | ----------------------- | ------ | ------------------- |
| out    | (N, C, outputSize[0]) | float16/float32/bfloat16 | ND/NCL | 输出张量，dtype与self一致；格式与输入一致 |

### 2.4 算子属性

| 属性名       | 类型   | 取值范围       | 默认值 | 说明                                   |
| ------------ | ------ | -------------- | ------ | -------------------------------------- |
| alignCorners | Bool   | True/False     | False  | 对齐模式：True时边缘像素对齐，False时半像素偏移 |
| scale        | Float  | > 0 或 <= 0    | 0.0    | 缩放因子：REG_OP属性名为`scale`(Float)，映射到aclnn接口参数`scales`(double)；<=0时使用outputSize计算effective_output_size，>0时effective_output_size=floor(L*scale)。Host侧tiling在double精度下进行 |

---

## 3. 竞品实现分析 ⭐

> 详细分析见独立文档：
>
> - 竞品源码解析：`01_upsample_linear1d_competitor_analysis.md`

### 3.1 竞品源码位置

| 框架       | 源码链接                                                                                                   |
| ---------- | ---------------------------------------------------------------------------------------------------------- |
| PyTorch    | https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/UpSampleLinear1d.cu               |
| TensorFlow | 无直接对应算子（TensorFlow 中类似功能通过 tf.image.resize 实现，为2D操作）                                |

### 3.2 调用链摘要

> 以下为竞品调用链的摘要，完整逐层分析见 `01_upsample_linear1d_competitor_analysis.md`。

```mermaid
graph TD
    L1["L1: native_functions.yaml 注册<br/>aten/src/ATen/native/native_functions.yaml"]
    L2["L2: Meta/Impl dispatch<br/>aten/src/ATen/native/UpSampleLinear1d.cpp"]
    L3["L3: CUDA kernel 入口<br/>aten/src/ATen/native/cuda/UpSampleLinear1d.cu"]
    L3_1["L3.1: area_pixel_compute_source_index<br/>aten/src/ATen/native/cuda/UpSample.cuh"]
    L3_2["L3.2: area_pixel_compute_scale<br/>aten/src/ATen/native/cuda/UpSample.cuh"]
    L1 --> L2 --> L3
    L3 --> L3_1
    L3 --> L3_2
```

| 层级            | 函数名                           | 文件路径                                           | 关键逻辑                     |
| --------------- | -------------------------------- | -------------------------------------------------- | ----------------------------- |
| 1. YAML注册     | upsample_linear1d                | native_functions.yaml                               | dispatch路由到CPU/CUDA/NPU    |
| 2. Meta/Impl    | upsample_linear1d_meta/impl      | UpSampleLinear1d.cpp                                | Shape推导 + kernel dispatch   |
| 3. CUDA kernel  | upsample_linear1d_out_frame      | UpSampleLinear1d.cu                                 | 逐像素线性插值                |

### 3.3 关键实现细节

> **注意**：有 CUDA 实现时只分析 CUDA。

#### 关键调用入口

```cpp
// aten/src/ATen/native/cuda/UpSampleLinear1d.cu
static void upsample_linear1d_out_cuda_template(
    const Tensor& output, const Tensor& input, IntArrayRef output_size,
    bool align_corners, std::optional<double> scales) {
  int output_width = output_size[0];
  int input_width = input.size(2);
  output.zero_();
  const int num_kernels = output_width;
  const int num_threads = 512;
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      input.scalar_type(), "upsample_linear1d_out_frame", [&] {
        using accscalar_t = at::acc_type<scalar_t, true>;
        const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
          input_width, output_width, align_corners, scales);
        upsample_linear1d_out_frame<scalar_t, accscalar_t>
            <<<ceil_div(num_kernels, num_threads), num_threads, 0, stream>>>
            (num_kernels, rwidth, align_corners, idata, odata);
      });
}
```

#### 关键函数实现

```cpp
// aten/src/ATen/native/cuda/UpSampleLinear1d.cu - CUDA kernel
__global__ void upsample_linear1d_out_frame(
    const int n, const accscalar_t rwidth, const bool align_corners,
    const PackedTensorAccessor64<const scalar_t, 3> idata,
    PackedTensorAccessor64<scalar_t, 3> odata) {
  int index = threadIdx.x + blockIdx.x * blockDim.x;
  if (index < n) {
    const int w2 = index % width2;
    if (width1 == width2) {  // 特殊情况：直接复制
      for (int n = 0; n < batchsize; n++)
        for (int c = 0; c < channels; ++c)
          odata[n][c][w2] = idata[n][c][w2];
      return;
    }
    const accscalar_t w1r = area_pixel_compute_source_index(rwidth, w2, align_corners, false);
    const int w1 = w1r;
    const int w1p = (w1 < width1 - 1) ? 1 : 0;
    const accscalar_t w1lambda = w1r - w1;
    const accscalar_t w0lambda = static_cast<accscalar_t>(1) - w1lambda;
    for (int n = 0; n < batchsize; n++)
      for (int c = 0; c < channels; ++c)
        odata[n][c][w2] = w0lambda * idata[n][c][w1] + w1lambda * idata[n][c][w1 + w1p];
  }
}
```

#### 3.3.1 Tiling 切分策略（Host 侧）

| 检查项                             | 竞品实现                                                  |
| ---------------------------------- | --------------------------------------------------------- |
| 数据如何分块？（grid/block 配置）  | 每个thread处理一个输出位置w2，block=512，grid=ceil_div(output_width, 512) |
| 切分维度与粒度？                   | 沿输出宽度维度切分，每个thread处理1个输出位置              |
| 是否使用 shared memory？           | 否                                                        |
| 空 tensor（shape 含0维）如何切分？ | 不支持空tensor，报错                                      |

#### 3.3.2 Kernel 计算策略（Device 侧）

| 检查项                                     | 竞品实现                                                     |
| ------------------------------------------ | ------------------------------------------------------------ |
| 是否需要 workspace/临时显存？              | 否                                                           |
| 是否使用其他特殊接口？                     | 无                                                           |
| 支持哪些场景，哪些会明确报错？             | 支持3D非空tensor；空tensor/非3D报错                          |
| 都有哪些分支，是单kernel实现还是多kernel？ | 单kernel，内有特殊情况分支（width1==width2直接复制）         |
| 当前接口支持哪些数据类型？                 | float32, float16, bfloat16                                  |
| 计算过程是否为确定性？                     | 前向确定性；反向使用atomicAdd非确定性                        |
| 空 tensor 如何处理？是否支持？             | 不支持，报错                                                 |
| 边界值如何处理？                           | 源索引<0时clamp到0；末端像素复制(w1p=0)                     |

#### 3.3.3 累加方式

| 检查项                           | 竞品实现                                     |
| -------------------------------- | -------------------------------------------- |
| 是否使用 atomicAdd？             | 前向不使用；反向使用gpuAtomicAdd              |
| 累加操作是否支持 deterministic？ | 前向确定性；反向非确定性（需deterministic模式） |
| 累加的顺序是否固定？             | 前向固定；反向不固定                          |

> 注：本算子仅分析前向实现，反向算子不在本次开发范围内。

#### 3.3.4 索引处理

| 检查项             | 竞品实现                                               |
| ------------------ | ------------------------------------------------------ |
| 是否检查索引越界？ | 内部计算自然保证：w1 = floor(src_idx), w1p = min(w1+1, L-1) |
| 越界索引如何处理？ | 末端复制：w1 < L-1 时 w1p=1, w1 == L-1 时 w1p=0       |
| 负索引如何处理？   | 非alignCorners时 src_idx < 0 → clamp到0                |

#### 3.3.5 特殊值处理

##### 单元素特殊值 I/O 映射

| 输入值   | 输出值 | 说明                                    |
| -------- | ------ | --------------------------------------- |
| `+inf` | 通常`+inf` | 单侧Inf且权重非零时传播为Inf；混合±Inf或0*Inf场景按IEEE浮点规则可能产生NaN |
| `-inf` | 通常`-inf` | 同上                                    |
| `nan`  | `nan`  | NaN参与计算按IEEE浮点规则传播，结果均为NaN                   |
| `+0.0` | `+0.0` | 正常线性插值                             |
| `-0.0` | `-0.0` | 正常线性插值                             |

> 注：特殊值行为遵循IEEE 754浮点规则。线性插值 `w0lambda * v0 + lambda * v1` 中，若v0=+inf、v1=-inf且lambda非零，结果为NaN；若lambda=0，结果为v0。不应绝对地断言"Inf一定保持Inf"。

##### 组合场景特殊值 I/O 映射

> 本算子为一元算子，删除此表。

##### 其他特殊处理

| 检查项                       | 竞品实现                        |
| ---------------------------- | ------------------------------- |
| 是否有特殊的 padding 处理？  | 否（仅clamp和末端复制）         |
| 是否有 clamp/saturate 逻辑？ | 源索引clamp到>=0；末端像素复制  |

#### 3.3.6 精度相关

| 检查项                                  | 竞品实现                                         |
| --------------------------------------- | ------------------------------------------------ |
| 是否使用高精度中间变量？                | 是，float16/bfloat16使用float32做中间累加(accscalar_t) |
| 计算低精度tensor时是否做了类型提升？    | 是，半精度输入提升到float32计算后截断回原精度     |
| float16 和 float32 的计算路径是否不同？ | 计算逻辑相同，仅中间精度类型不同                  |
| 是否有精度补偿逻辑？                    | 否                                               |

---

## 4. Ascend 已有实现分析

> 详细分析见独立文档：
>
> - Ascend 实现解析：`01_upsample_linear1d_ascend_analysis.md`

### 4.1 交付件覆盖总览

| 序号 | 交付件类型                | 状态 | 路径                                                              | 一句话说明                                     |
| ---- | ------------------------- | ---- | ----------------------------------------------------------------- | ---------------------------------------------- |
| 1    | 算子原型（REG_OP）        | ❌ 闭源 | canndev 闭源部分                                                 | REG_OP(UpsampleLinear1d) 定义在闭源中          |
| 2    | OpDef                     | ❌ 闭源 | canndev 闭源部分                                                 | 闭源，无法查看                                 |
| 3    | 信息库（binary_config）   | ✅   | canndev/ops/built-in/kernel/binary_config/ascend910_93/UpsampleLinear1d/upsample_linear1d.json | float32/float16/bfloat16 三组dtype配置 |
| 4    | aclnn 接口                | ✅   | canndev/ops/built-in/op_api/inc/level2/aclnn_upsample_linear_1d.h | 两段式接口：GetWorkspaceSize + Execute         |
| 5    | Shape/Dtype 推导          | ✅   | op-plugin/op_plugin/utils/KernelNpuOutputSize.cpp                | 输出shape = [N, C, outputSize[0]]              |
| 6    | Tiling                    | ❌ 闭源 | canndev 闭源部分                                                 | 闭源，无法查看                                 |
| 7    | Kernel                    | ❌ 闭源 | canndev 闭源二进制                                               | 闭源二进制，3个bin文件对应3种dtype              |
| 8    | TF 适配（tf_plugin）      | ❌   | 无                                                                | 无TensorFlow适配                               |
| 9    | PyTorch 适配（op-plugin） | ✅   | op-plugin/op_plugin/ops/opapi/UpsampleLinear1dKernelNpuOpApi.cpp | 通过aclnnUpsampleLinear1d调用                  |

### 4.2 Ascend 调用链摘要

#### PyTorch 适配链路

```mermaid
graph TD
    P1["1. pytorch dispatch<br/>aten/src/ATen/native/UpSampleLinear1d.cpp"]
    P2["2. op-plugin opapi<br/>op_plugin/ops/opapi/UpsampleLinear1dKernelNpuOpApi.cpp"]
    P3["3. canndev aclnn<br/>ops/built-in/op_api/inc/level2/aclnn_upsample_linear_1d.h"]
    P4["4. canndev kernel<br/>闭源二进制"]
    P1 --> P2 --> P3 --> P4
```

| 层级 | 仓库名           | 函数/接口                  | 文件路径                                           | 关键逻辑                                |
| ---- | ---------------- | -------------------------- | -------------------------------------------------- | --------------------------------------- |
| 1    | pytorch          | upsample_linear1d          | UpSampleLinear1d.cpp                                | Meta shape推导 + dispatch               |
| 2    | op-plugin        | upsample_linear1d_out      | UpsampleLinear1dKernelNpuOpApi.cpp                  | EXEC_NPU_CMD(aclnnUpsampleLinear1d)     |
| 3    | canndev (op_api) | aclnnUpsampleLinear1d      | ops/built-in/op_api/inc/level2/aclnn_upsample_linear_1d.h | 两段式接口 GetWorkspaceSize + Execute   |
| 4    | canndev (kernel) | 闭源kernel                 | 闭源二进制                                          | 线性插值计算逻辑                        |

#### TensorFlow 适配链路

无 TensorFlow 适配链路

### 4.3 与竞品实现的关键差异

| 差异维度           | 竞品实现（PyTorch CUDA）                        | Ascend 实现                                  | 影响分析                                   |
| ------------------ | ----------------------------------------------- | -------------------------------------------- | ------------------------------------------ |
| kernel 可见性      | 开源CUDA kernel                                 | 闭源二进制                                   | 无法直接比对实现细节，需通过功能测试验证   |
| 中间精度           | float16/bfloat16提升到float32计算               | binary_config 推断同样有精度提升             | 精度行为应一致                             |
| 空tensor处理       | 报错，不支持                                    | 报错，不支持                                 | 一致                                       |
| 非连续tensor       | 需contiguous()                                  | 支持非连续tensor（aclnn文档明确）            | Ascend更灵活                               |
| 输出初始化         | output.zero_() 先清零                           | 闭源，无法确认                               | 需通过测试验证                             |
| aclops兼容通路     | 无（仅opapi通路）                               | aclops通路通过ResizeD间接实现（4D扩展）      | aclops通路将3D→4D再调用ResizeD，与直接3D实现路径不同 |

---

## 5. 算子原型定义 ⭐

### 5.1 原型来源

| 项目             | 内容                                                                  |
| ---------------- | --------------------------------------------------------------------- |
| 原型来源         | canndev 已有原型（从 Ascend 链路推断，REG_OP 闭源但从 aclnn/binary_config 可完整推断） |
| 原型文件路径     | canndev 闭源，无公开 proto 头文件；基于 aclnn 接口和 binary_config 推断 |
| 注册算子名       | UpsampleLinear1d（与规范名转换一致）                                  |
| Ascend 原始注册名 | UpsampleLinear1d（与规范名一致，无差异）                              |

### 5.2 REG_OP 定义

> 注：以下 REG_OP 定义基于 aclnn 接口签名和 binary_config 推断。Ascend 原始 REG_OP 闭源，但参数结构可从 aclnn 签名完整推断。

```cpp
REG_OP(UpsampleLinear1d)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .REQUIRED_ATTR(output_size, ListInt)
    .ATTR(align_corners, Bool, false)
    .ATTR(scale, Float, 0.0)
    .OP_END_FACTORY_REG(UpsampleLinear1d)
```

说明：
- INPUT x：3D输入张量 [N, C, L]，支持 float16/float32/bfloat16
- OUTPUT y：3D输出张量 [N, C, output_size[0]]，dtype与x一致
- REQUIRED_ATTR output_size：目标输出长度列表，size=1，取值 > 0
- ATTR align_corners：对齐模式，默认false
- ATTR scale：缩放因子，默认0.0（表示使用output_size计算）

### 5.3 实现约束

| 约束项                             | 竞品实现                       | 本算子实现策略            |
| ---------------------------------- | ------------------------------ | ------------------------- |
| 是否支持空 tensor（shape 含0维）？ | 不支持，报错                   | 与竞品一致                |
| 是否支持非连续 tensor？            | 需contiguous()（CUDA实现）     | 与Ascend一致（支持非连续） |
| 确定性保证                         | 前向确定性                     | 与竞品一致（确定性）      |

### 5.4 输出 Shape 推导规则

**推导逻辑说明**：
输出 shape 从输入 shape、outputSize 属性、alignCorners 属性和 scale 属性推导。输出保持输入的 N 和 C 维度不变，L 维度替换为 effective_output_size。

effective_output_size 的确定规则（与1.2节第4点一致）：
- alignCorners=True：effective_output_size = outputSize[0]
- alignCorners=False 且 scale > 0：effective_output_size = floor(L * scale)
- alignCorners=False 且 scale <= 0：effective_output_size = outputSize[0]

**推导伪代码**：

```
if alignCorners == False and scale > 0:
    effective_output_size = floor(x.shape[2] * scale)  # double精度计算后截断
else:
    effective_output_size = outputSize[0]

y.shape[0] = x.shape[0]                  # N 保持不变
y.shape[1] = x.shape[1]                  # C 保持不变
y.shape[2] = effective_output_size        # L 替换为 effective_output_size
```

### 5.5 输出 Dtype 推导规则

| 条件             | 输出 Dtype  | 说明              |
| ---------------- | ----------- | ----------------- |
| x.dtype = float32 | float32    | 同类型计算        |
| x.dtype = float16 | float16    | 同类型计算        |
| x.dtype = bfloat16 | bfloat16  | 同类型计算        |

**推导伪代码**：

```
y.dtype = x.dtype  # 输出dtype与输入dtype保持一致
```

### 5.6 aclnn 接口定义 ⭐

#### 接口来源

| 项目         | 内容                                                   |
| ------------ | ------------------------------------------------------ |
| 接口来源     | canndev 已有接口（从 Ascend 链路提取）                  |
| 接口文件路径 | canndev/ops/built-in/op_api/inc/level2/aclnn_upsample_linear_1d.h |

#### GetWorkspaceSize 接口签名

```cpp
aclnnStatus aclnnUpsampleLinear1dGetWorkspaceSize(
    const aclTensor* self,
    const aclIntArray* outputSize,
    const bool alignCorners,
    const double scales,
    aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor
);
```

#### Execute 接口签名

```cpp
aclnnStatus aclnnUpsampleLinear1d(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    const aclrtStream stream
);
```

#### 参数说明

| 参数名        | 类型             | 方向 | 说明                                     |
| ------------- | ---------------- | ---- | ---------------------------------------- |
| self          | const aclTensor* | in   | 输入张量，3D [N,C,L]，支持非连续        |
| outputSize    | const aclIntArray* | in   | 目标输出长度，size=1，取值>0           |
| alignCorners  | bool             | in   | 对齐模式：True角对齐，False半像素偏移   |
| scales        | double           | in   | 缩放因子；alignCorners=False且scales>0时effective_output_size=floor(L*scales)；scales<=0时使用outputSize |
| out           | aclTensor*       | out  | 输出张量，3D [N,C,outputSize[0]]       |
| workspaceSize | uint64_t*        | out  | workspace 大小                           |
| executor      | aclOpExecutor**  | out  | op 执行器                                |

#### Inplace 接口

> PyTorch 中 `torch._C._nn.upsample_linear1d` 无 inplace 版本，无需设计 inplace aclnn 接口。

### 5.7 数据类型组合 ⭐

#### 数据类型组合来源

| 项目         | 内容                                                                  |
| ------------ | --------------------------------------------------------------------- |
| 组合来源     | canndev binary_config JSON（ascend910_93/ascend910b 配置）            |
| 组合文件路径 | canndev/ops/built-in/kernel/binary_config/ascend910_93/UpsampleLinear1d/upsample_linear1d.json |

> 注：ascend950 无独立的 binary_config，基于 ascend910_93/910b 的配置推断。

#### 数据类型组合表格

| # | self（输入）dtype | outputSize dtype | alignCorners dtype | scale(REG_OP)/scales(aclnn) dtype | out（输出）dtype | 说明       |
|---|------------------|------------------|--------------------|-----------------------------------|------------------|------------|
| 1 | float32          | ListInt(REG_OP)   | bool               | Float(REG_OP)/double(aclnn)       | float32          | 全精度计算 |
| 2 | float16          | ListInt(REG_OP)   | bool               | Float(REG_OP)/double(aclnn)       | float16          | 半精度计算（中间提升到float32） |
| 3 | bfloat16         | ListInt(REG_OP)   | bool               | Float(REG_OP)/double(aclnn) | bfloat16         | BF16计算（中间提升到float32） |

> 注：dtype组合表格中scales列标注为"Float(REG_OP)/double(aclnn)"——REG_OP属性`scale`为Float(32bit)，映射到aclnn参数`scales`为double(64bit)；Host侧tiling在double精度下计算。outputSize非device tensor，分层描述：REG_OP层为ListInt（元素按int64存储），aclnn层为aclIntArray（Host侧数组），binary_config标识中size的dtype为int32——这些均为Host侧属性，不参与kernel dtype实例化。

---

## 6. Golden 计算（算法验收标杆）

```python
import numpy as np
import torch

def golden_upsample_linear1d(self, output_size, align_corners=False, scale=0.0):
    """
    UpsampleLinear1d Golden 函数
    参数：
        self: numpy.ndarray, shape [N, C, L], dtype float32/float16/bfloat16
        output_size: int, 目标输出长度（属性值）
        align_corners: bool, 对齐模式
        scale: float, 缩放因子（<=0 表示使用 output_size 计算）
    返回：
        numpy.ndarray, shape [N, C, effective_output_size], dtype 与 self 相同
    """
    # 使用 PyTorch 作为 Golden 参考实现
    input_dtype = self.dtype
    
    # 将 numpy 转为 torch tensor
    if input_dtype == np.float16:
        x = torch.from_numpy(self.astype(np.float32)).to(torch.float32)
    elif input_dtype == np.bfloat16 if hasattr(np, 'bfloat16') else False:
        x = torch.from_numpy(self).to(torch.bfloat16)
    else:
        x = torch.from_numpy(self).to(torch.float32)
    
    # 确保 3D shape
    if x.dim() != 3:
        raise ValueError(f"Input must be 3D, got {x.dim()}D")
    
    # 确定 effective_output_size（与1.2节第4点一致）
    if (not align_corners) and scale > 0:
        effective_output_size = int(np.floor(x.shape[2] * scale))
    else:
        effective_output_size = output_size
    
    # 调用 PyTorch 的 interpolate
    result = torch.nn.functional.interpolate(
        x, size=effective_output_size, mode="linear", align_corners=align_corners
    )
    
    # 转回 numpy
    if input_dtype == np.float16:
        return result.to(torch.float16).numpy().astype(np.float16)
    elif hasattr(np, 'bfloat16') and input_dtype == np.bfloat16:
        return result.to(torch.bfloat16).numpy()
    else:
        return result.numpy().astype(np.float32)
```

> 注：Golden 函数优先使用 PyTorch 的 `torch.nn.functional.interpolate` 作为参考实现，确保与竞品行为完全一致。对于 float16/bfloat16，先提升到 float32 计算后再截断回原精度，与 PyTorch CUDA 实现行为一致。

---

## 7. 精度要求

### 7.1 精度标准（按dtype统一）

| dtype      | atol（绝对误差） | rtol（相对误差） | 说明 |
| ----------- | ----------------- | ----------------- | ---- |
| float32     | ≤ 1e-5            | ≤ 1e-5            | 中间计算使用float32，精度应与PyTorch GPU实现对齐 |
| float16     | ≤ 1e-3            | ≤ 1e-3            | 中间提升到float32后截断，精度与PyTorch GPU half精度对齐 |
| bfloat16    | ≤ 1e-2            | ≤ 1e-2            | 中间提升到float32后截断，BF16精度更低，容差适当放宽 |

### 7.2 精度对齐要求

1. **float32**：由于中间计算使用 float32，精度应与 PyTorch 实现对齐，atol ≤ 1e-5，rtol ≤ 1e-5
2. **float16**：中间计算提升到 float32 后截断，精度应与 PyTorch GPU half精度实现对齐，atol ≤ 1e-3，rtol ≤ 1e-3
3. **bfloat16**：中间计算提升到 float32 后截断，BF16 精度更低，atol ≤ 1e-2，rtol ≤ 1e-2
4. **关键对齐点**：
   - alignCorners=True/False 两种模式的插值映射公式必须与 PyTorch 完全一致
   - 源索引的 clamp 到 >=0 的处理（非 alignCorners 模式）必须一致
   - 末端像素复制行为必须一致

---

## 8. 参考资料

1. PyTorch upsample_linear1d CUDA实现：https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/UpSampleLinear1d.cu
2. PyTorch UpSample辅助函数：https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/UpSample.cuh
3. Ascend aclnnUpsampleLinear1d 文档：canndev/ops/built-in/op_api/doc/zh/context/aclnnUpsampleLinear1d.md
4. Ascend aclnn接口头文件：canndev/ops/built-in/op_api/inc/level2/aclnn_upsample_linear_1d.h
5. Ascend binary_config：canndev/ops/built-in/kernel/binary_config/ascend910_93/UpsampleLinear1d/upsample_linear1d.json
6. op-plugin 适配代码：op-plugin/op_plugin/ops/opapi/UpsampleLinear1dKernelNpuOpApi.cpp
7. PyTorch官方文档：https://pytorch.org/docs/stable/nn.functional.html#torch.nn.functional.interpolate

---

## 9. 确认清单

### 9.1 通用交付件确认

- [x] 功能描述与数学公式已确认（1D线性插值长度调整，含 alignCorners=True/False 两种模式的完整公式）
- [x] 输入输出规格已确认（含典型网络用例：语音长度调整、序列长度调整、1D特征上采样）
- [x] 竞品实现分析已确认（PyTorch CUDA 调用链：native_functions.yaml → UpSampleLinear1d.cpp → UpSampleLinear1d.cu）
- [x] Ascend 已有实现分析已确认（aclnn接口、binary_config、op-plugin适配；REG_OP/OpDef/Tiling/Kernel闭源）
- [x] 实现约束已确认（空tensor不支持、非连续tensor支持、前向确定性）
- [x] 输出 Shape/Dtype 推导规则已确认（Shape: alignCorners=False且scale>0时y=[N,C,floor(L*scale)]，其余y=[N,C,outputSize[0]]；Dtype: y.dtype=x.dtype）
- [x] Golden 计算已确认（使用 PyTorch torch.nn.functional.interpolate 作为参考实现，scale>0时先算effective_output_size再传size参数）
- [x] 精度要求已确认（fp32: atol/rtol≤1e-5; fp16: atol/rtol≤1e-3; bf16: atol/rtol≤1e-2）
- [x] 边界条件处理已确认（output_size==1、input==output、负索引clamp、末端像素复制、NaN/Inf按IEEE754传播）

### 9.2 关键设计决策确认 ⭐

| # | 设计决策项             | 确认内容                                                                 | 决策依据                                         | 后续阶段注意事项                                               |
|---|----------------------|--------------------------------------------------------------------------|--------------------------------------------------|----------------------------------------------------------------|
| 1 | REG_OP 名称          | `UpsampleLinear1d`（从 snake_case 规范名 `upsample_linear1d` 转换为 PascalCase） | canndev 已有 REG_OP 闭源但从 aclnn 接口可推断     | MDE/DEV 中 `_proto.h` 的 REG_OP 名必须与此一致                |
| 2 | dtype 组合            | 3 组：float32→float32、float16→float16、bfloat16→bfloat16；中间精度统一提升到 float32 | canndev binary_config JSON（3组 dtype 配置）      | TSE 用例必须覆盖全部 3 种 dtype 组合；bf16 计算中间提升到 fp32 |
| 3 | aclnn 接口            | `aclnnUpsampleLinear1d`（复用 canndev 已有接口，两段式：GetWorkspaceSize + Execute） | canndev 已有接口（aclnn_upsample_linear_1d.h）    | op-plugin 中 EXEC_NPU_CMD(aclnnUpsampleLinear1d) 已有适配     |
| 4 | alignCorners 模式     | 支持 True/False 两种模式：True=角对齐（rwidth=(L-1)/(outputSize-1)），False=半像素偏移（src_idx=scale*(i+0.5)-0.5） | PyTorch CUDA 实现两种模式均支持                   | TSE 必须分别覆盖 alignCorners=True 和 False 的测试用例        |
| 5 | scale 属性处理           | REG_OP属性名为`scale`(Float)；alignCorners=False且scale<=0时使用outputSize计算rwidth=L/outputSize；alignCorners=False且scale>0时rwidth=1.0/scale，effective_output_size=floor(L*scale)；alignCorners=True时scale不参与决定输出长度 | PyTorch与Ascend均采用此逻辑；REG_OP属性名`scale`映射到aclnn参数名`scales`(double) | 当 scale>0 且 alignCorners=False 时，Host 侧需重算 effective_output_size=floor(L*scale) |
| 6 | 原型来源              | canndev 已有原型（REG_OP 闭源，从 aclnn 接口和 binary_config 推断完整参数结构） | Ascend 链路中存在 UpsampleLinear1d 的完整适配通路  | 无需新建原型，直接复用已有 REG_OP 参数结构                     |
| 7 | 输入格式              | 3D 张量 [N, C, L]，支持非连续 tensor                                    | Ascend aclnn 文档明确支持非连续                   | DEV 实现中需处理非连续 stride                                  |
| 8 | 空tensor处理          | 不支持空 tensor（shape 含0维），报错                                     | PyTorch 与 Ascend 均不支持                        | DEV 中需添加 shape 含0维的校验，返回错误                       |
| 9 | 精度提升策略          | float16/bfloat16 输入提升到 float32 进行中间计算，结果截断回原精度       | PyTorch CUDA 使用 accscalar_t=float32            | DEV kernel 中需使用高精度中间变量（float32）                   |
| 10 | Inplace 接口          | 无 inplace 版本（PyTorch 中 upsample_linear1d 无 inplace 变体）          | PyTorch API 无 `upsample_linear1d_`              | aclnn 仅设计非 inplace 版本                                   |
| 11 | outputSize 与 scale 关系 | outputSize 为 REQUIRED_ATTR，始终存在；effective_output_size 取值取决于 alignCorners 与 scale：alignCorners=True时使用outputSize[0]；alignCorners=False且scale>0时使用floor(L*scale)；alignCorners=False且scale<=0时使用outputSize[0] | PyTorch CUDA 中 scales 为 optional<double>       | alignCorners=False且scale>0时Host侧需重算effective_output_size |

### 9.3 一致性约束提醒

> ⚠️ 以下约束需在后续 MDE/DEV/PACK 阶段严格遵循：

1. **REG_OP 一致性**：`_proto.h` 中 REG_OP(UpsampleLinear1d) 的 INPUT/OUTPUT/ATTR 名称和顺序必须与第5.2节定义一致
2. **aclnn 参数顺序一致性**：aclnn 接口参数顺序（self, outputSize, alignCorners, scales, out）必须与第5.6节定义一致
3. **dtype 组合一致性**：`_def.cpp` 和 binary_config 的 dtype 组合必须与第5.7节定义的 3 组完全匹配
4. **Shape/Dtype 推导一致性**：`_infershape.cpp` 的推导逻辑必须与第5.4/5.5节一致（alignCorners=False且scale>0时y.shape=[N,C,floor(L*scale)]；其余情况y.shape=[N,C,outputSize[0]]；y.dtype=x.dtype）
5. **Golden 计算一致性**：TSE 生成的 Golden 脚本必须与第6节定义的 golden_upsample_linear1d 函数一致（含scale>0时effective_output_size重算逻辑）
6. **kernel 入口参数顺序一致性**：DEV kernel 的入口参数顺序必须与 `_def.cpp` 的定义一致
7. **scale/scales 命名映射一致性**：REG_OP属性名`scale`(Float) → aclnn参数名`scales`(double)，后续阶段必须遵循此映射规则，禁止混用