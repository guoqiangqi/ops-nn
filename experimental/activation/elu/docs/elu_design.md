# Elu算子AscendC实现设计文档

## 一、 需求背景

### 1.1 需求来源

通过社区任务完成开源仓Elu算子贡献的需求

### 1.2 背景介绍

#### 1.2.1 Elu算子实现优化

基于Elu算子历史TBE版本使用AscendC 编程语言进行优化
Elu算子（TBE）实现路径

/usr/local/Ascend/cann-9.0.0/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/

dynamic/elu.py

#### 1.2.2 Elu算子现状分析

通过对Elu算子TBE版本的功能分析，当前支持的能力如下：

- 输入张量`x`支持`float16`、`float32`和`bfloat16`三种数据类型。当输入数据类型为`bfloat16`/`float16`时，将输入转换为`float`进行计算，最后再转换回`bfloat16`。

- 输入参数`alpha`、`scale`、`input_scale`、支持`float`数据类型。

- Elu的函数表达式为 
  
  $f(x) =
  \begin{cases} 
  \text{scale} \cdot x & \text{if } x > 0 \\ 
  \text{scale} \cdot \alpha \cdot (e^{\text{input\_scale} \cdot x} - 1) & \text{if } x \leq 0 
  \end{cases}$

Elu算子TBE版本的整体流程图如下图所示:

![](./images/main.png)

Elu算子有2种计算函数实现，分别为`elu_compute`和`elu_compute_inf_nan`

- `elu_compute`用于处理常规情况

- `elu_compute_inf_nan`用于处理alpha为inf，-inf和nan的情况

`elu_compute`函数流程图如下

![](./images/compute.png)

`elu_compute_inf_nan`函数流程图

![](./images/infnan.png)

## 二、 需求分析

### 2.1 外部组件依赖

不涉及外部组件适配

### 2.2 内部适配模块

内部aclnn接口已有，其他tiling，kernel，graph图需要适配

### 2.3 需求模块设计

#### 2.3.1 AscendC算子原型

| 名称          | 类别  | dtype          | format | shape | 介绍       |
| ----------- | --- | -------------- | ------ | ----- | -------- |
| input       | 输入  | fp16/fp32/bf16 | ND     | all   | 输入tensor |
| alpha       | 输入  | float          | ND     | (1,)  | 属性输入     |
| scale       | 输入  | float          | ND     | (1,)  | 属性输入     |
| input_scale | 输入  | float          | ND     | (1,)  | 属性输入     |
| output      | 输出  | fp16/fp32/bf16 | ND     | 同输入   | 输出tensor |

- 相关约束:
  输入和输出的数据类型保持一致。

## 三、 需求详细设计

### 3.1 使能方式

| 上层框架             | 涉及的框架 |
| ---------------- | ----- |
| **TF训练/推理**      | 不涉及   |
| **PyTorch训练/推理** | 不涉及   |
| **ATC推理**        | 不涉及   |
| **Aclnn直调**      | 涉及    |
| **OPAT调优**       | 不涉及   |
| **SGAT子图切分**     | 不涉及   |

### 3.2 需求总体设计

#### 3.2.1 host侧设计

##### 3.2.1.1 分核策略

`AscendC::CompareScalar`函数要求数据256字节对齐，故将`BLOCK_SIZE`设置为256;

优先使用满核，如果数据能均分则无大小核之分，否则需要将余出的数据块分配到前几个核上。

##### 3.2.1.2 数据分块和内存优化策略

在开启`double buffer`的前提下，为了充分使用UB空间，选择尽可能大的tile尺寸。

当数据类型为`bfloat16/float16`时，需要为各组输入输出的que申请额外的`float32`类型的buffer（大小为2倍tile尺寸），用于数据类型转换与计算。

当数据类型为`float32`时，tile尺寸为`ubSize/6`；当数据类型为`bfloat16/float16`时，tile尺寸为`ubSize/11`。

##### 3.2.1.3 tilingKey规划策略

未进行tilingkey划分，在kernel侧利用输入数据的类型来走不同的分支。

#### 3.2.2 kernel侧设计

##### 3.2.2.1 kernel侧实现描述

Elu算子包含Init和Process两个阶段，其中Init负责相关参数的初始化，Process包括数据搬入、计算和搬出。

当输入类型为`float16/bfloat16`时需要转换为`float32`进行运算，再将运算结果转换为原类型。

##### 3.2.2.2 AscendC实现流程图

![](./images/kernel.png)

##### 3.2.2.3 TBE与AscendC实现流程图存在的差异点和原因

TBE算子存在冗余分支，AscendC实现将其进行了合并

### 3.3 支持硬件

| 支持的芯片版本               | 是否支持 |
| --------------------- | ---- |
| 香橙派OrangePi AIpro     | 不支持  |
| Atlas 200I/500 A2推理产品 | 不支持  |
| Atlas 800I/T A2       | 支持   |

### 3.4 算子约束限制

- 输入数据类型为`float16`、`float32`、`bfloat16`

## 四、 特性交叉分析

无

## 五、 可维可测分析

### 5.1 精度标准/性能标准

| 验收标准 | 描述       | 来源  |
| ---- | -------- | --- |
| 精度标准 | 不低于tbe版本 |     |
| 性能标准 | 不低于tbe版本 |     |

### 5.2 兼容性分析

- 新算子，不涉及兼容性分析