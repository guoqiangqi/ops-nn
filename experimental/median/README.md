# Median算子设计方案

## 1 需求背景（required）

### 1.1 需求来源
本算子为CANN训练营2026第一季算子贡献任务，用于补充CANN神经网络算子库中缺失的Median中位数计算算子，支持PyTorch框架`torch.median`接口的NPU硬件加速。

### 1.2 背景介绍
#### 1.2.1 Median算子功能介绍
Median算子用于计算输入张量在指定维度上的中位数，是深度学习中常用的统计类算子，广泛应用于：
- 数据预处理：异常值检测与去除
- 池化操作：中值池化（Median Pooling）
- 后处理：目标检测中的NMS优化
- 统计分析：特征分布计算

当前CANN算子库中未提供原生的Median算子实现，开发者只能通过CPU fallback方式调用，严重影响模型整体推理和训练性能。本项目基于Ascend C编程语言实现高性能Median算子，支持NPU硬件加速。

#### 1.2.2 Median算子现状分析
PyTorch官方`torch.median`接口支持以下能力：
① 支持float16、float32、int32、int64四种数据类型的输入
② 支持任意维度的输入张量（1D~5D）
③ 支持指定任意维度进行中位数计算
④ 支持`keepdim`参数控制输出是否保持原维度
⑤ 当输入维度为None时，计算整个张量的全局中位数

**PyTorch行为对齐说明**：
- 当序列长度n为奇数时，中位数为排序后第`(n-1)/2`个元素（0索引）
- 当序列长度n为偶数时，中位数为排序后第`n/2 - 1`个元素（向下取整，与numpy.median不同）
- 支持广播机制（本算子第一阶段暂不支持，后续可扩展）

## 2 需求分析

### 2.1 外部组件依赖
不涉及外部组件依赖。

### 2.2 内部适配模块
适配Aclnn直调接口，当前阶段暂不支持和图模式调用，后续可扩展。

### 2.3 需求模块设计
#### 2.3.1 算子原型
1) 原型设计

|名称|类别|dtype|format|shape|介绍|
|---|---|---|---|---|---|
|input|输入|fp16/fp32/int32/int64|ND|all|输入张量|
|dim|输入|int|-|-|计算中位数的维度，默认为None|
|keepdim|输入|bool|-|-|是否保持输出维度，默认为False|
|output|输出|同input|ND|同输入（keepdim=True）或减少一维（keepdim=False）|输出中位数张量|

2) 相关约束
Atlas 800I/T A2、Atlas 300I A3训练/推理产品支持float16、float32、int32、int64数据类型。

## 3 需求详细设计

### 3.1 使能方式

|上层框架|涉及的框架勾选|
|---|---|
|TF训练/推理|<br/>|
|Pytorch训练/推理|√|
|ATC推理|√|
|Aclnn直调|√|
|OPAT调优|<br/>|
|SGAT子图切分|<br/>|

### 3.2 需求总体设计

#### 3.2.1 整体流程图
```mermaid
graph TD
    A[Host Side] --> B[InferShape Derive Output Shape]
    B --> C[Tiling Calculate Core Params]
    C --> D[Launch NPU Kernel]
    D --> E[Kernel Side]
    E --> F[CopyIn: Load Data to UB]
    F --> G[Compute: Sort UB Data]
    G --> H[Compute: Extract Median Value]
    H --> I[CopyOut: Save Result to GM]
    I --> J[Return to Host]
```

#### 3.2.2 host侧设计：

1) InferShape实现
- 当`dim=None`时：输出形状为标量（空shape）
- 当`dim`为指定维度且`keepdim=True`时：输出形状与输入相同，指定维度位置为1
- 当`dim`为指定维度且`keepdim=False`时：输出形状为输入形状移除指定维度后的形状

**示例**：
- 输入shape: [2, 3, 4, 5]，dim=3，keepdim=False → 输出shape: [2, 3, 4]
- 输入shape: [2, 3, 4, 5]，dim=3，keepdim=True → 输出shape: [2, 3, 4, 1]

2) Tiling策略
**核心思想**：按非计算维度进行分核，每个核处理一个完整的计算维度块。

**计算公式**：
```
// 输入参数
input_shape: [d0, d1, ..., dk, ..., dn-1]  // dk为计算维度
total_blocks = d0 * d1 * ... * dk-1 * dk+1 * ... * dn-1  // 总块数
block_size = dk  // 每个块的元素个数

// 硬件参数
core_num = GetCoreNum()  // 获取NPU核心数
ub_size = GetCoreMemSize(MEMORY_UB)  // 获取UB内存大小
max_block_size = ub_size / sizeof(dtype)  // 单个核单次能处理的最大块大小
```

**分核逻辑**：
- 如果`block_size <= max_block_size`：每个核处理`ceil(total_blocks / core_num)`个完整块
- 如果`block_size > max_block_size`：采用分块排序+归并方式（本算子第一阶段暂不支持，限制计算维度长度不超过max_block_size）

3) 分核策略
优先使用满核的原则：
- 如果`total_blocks % core_num == 0`：每个核处理`total_blocks / core_num`个块
- 如果`total_blocks % core_num != 0`：前`total_blocks % core_num`个核各多处理1个块

4) 数据分块和内存优化策略
- 每个核的输入数据大小：`block_size * sizeof(dtype)`
- 每个核的输出数据大小：`1 * sizeof(dtype)`
- UB内存分配：输入缓冲区`block_size * sizeof(dtype)`，无额外临时缓冲区
- 采用单buffer模式，不需要double buffer

5) tilingkey规划策略
本算子不需要tilingkey，所有情况走统一的核函数分支。

#### 3.2.3 kernel侧设计：

进行Init和Process两个阶段，其中Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

**核函数执行流程图**：
```mermaid
graph TD
    A[Init Phase] --> B[Get Tiling Params]
    B --> C[Calculate Block Range]
    C --> D[Process Phase]
    D --> E[Loop Over Blocks]
    E --> F[CopyIn: Load Block to UB]
    F --> G[Sort UB Data Ascending]
    G --> H[Calculate Median Position]
    H --> I[Extract Median Value]
    I --> J[CopyOut: Save Result to GM]
    J --> K[All Blocks Done]
    K --> L[Kernel Exit]
```

**核心实现细节**：
1) 数据类型处理：直接使用输入数据类型进行计算，不需要类型转换
2) CopyIn阶段：使用`Copy`接口将Global Memory中的数据连续搬入UB
3) 排序算法：采用Ascend C内置的`Sort`接口，性能优于手动实现的快速排序
4) 中位数计算：根据块大小直接索引排序后的数组
5) CopyOut阶段：使用`Copy`接口将结果从UB搬回Global Memory

### 3.3 支持硬件

|支持的芯片版本|涉及勾选|
|---|---|
|香橙派OrangePi AIpro|<br/>|
|Atlas 200I/500 A2推理产品|<br/>|
|Atlas 800I/T A2|√|
|Atlas 300I A3|√|

### 3.4 算子约束限制
- 不支持空张量输入
- 不支持负数维度和超出输入维度范围的dim参数
- 不支持同时在多个维度上计算中位数
- 计算维度长度不超过UB内存能容纳的最大元素数（float16: 128K，float32: 64K）
- 第一阶段暂不支持广播机制

## 4 特性交叉分析

## 5 可维可测分析

### 5.1 精度标准/性能标准

|验收标准|描述(不涉及说明原因)|标准来源|
|---|---|---|
|精度标准|与PyTorch `torch.median` 结果完全一致|PyTorch 2.1.0官方实现|
|性能标准|不低于同等条件下CPU实现性能的2倍|Intel Xeon Platinum 8375C CPU @ 2.90GHz|

### 5.2 兼容性分析
新算子，不涉及兼容性分析

### 5.3 测试用例设计
**功能测试用例**：
1. 1D张量测试：shape=[100], dim=0, keepdim=False/True
2. 2D张量测试：shape=[32, 64], dim=0/1, keepdim=False/True
3. 3D张量测试：shape=[8, 16, 32], dim=0/1/2, keepdim=False/True
4. 4D张量测试：shape=[2, 4, 8, 16], dim=0/1/2/3, keepdim=False/True
5. 5D张量测试：shape=[1, 2, 4, 8, 16], dim=0/1/2/3/4, keepdim=False/True
6. 边界情况测试：shape=[1], shape=[2], shape=[3], dim=0
7. 数据类型测试：float16, float32, int32, int64

**精度测试用例**：
- 随机生成100组不同形状、不同数据类型的输入
- 与PyTorch `torch.median` 结果进行逐元素对比
- 要求所有元素完全相等（整数类型）或绝对误差≤1e-6（浮点类型）

**性能测试用例**：
- 测试不同输入形状的性能：shape=[1024, 1024], dim=0/1
- 测试不同数据类型的性能：float16 vs float32
- 与CPU实现进行性能对比