# 一、需求背景

## 1.1 需求来源

通过社区任务完成开源仓KlDivLossGrad算子贡献的需求。

## 1.2 背景介绍

### 1.2.1 KlDivLossGrad算子实现优化
基于KlDivLossGrad算子历史TBE版本，使用Ascend C编程语言进行优化。

KlDivLossGrad算子（TBE）实现路径和相关API路径

算子原型：/usr/local/Ascend/cann-9.0.0/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/kl_div_loss_grad.py

算子信息库：/usr/local/Ascend/cann-9.0.0/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json

### 1.2.2 KlDivLossGrad算子现状分析

基于KlDivLossGrad算子TBE版本的功能分析，当前支持的能力如下：

输入`grad`、`input`、`target`均支持`float16`、`float32`和`bfloat16`三种数据类型。当输入数据类型为`bfloat16`/`float16`时，将输入转换为`float`进行计算，最后再转换回`bfloat16`。

三个输入张量支持广播机制。通过`tbe.broadcast`将三个张量广播至最大形状。

属性`log_target`为`true`时，先使用`tbe.vexp`将输入`target`取指数函数，再进行计算。

KlDivLossGrad的数学表达式为：$y = -\left(grad \times target\right)$ 。其中，乘法使用`tbe.vmul`，取负号通过使用`tbe.vmuls`乘以-1.0实现。

属性`reduction`可取`"none"`|`"mean"`|`"sum"`|`"batchmean"`。当`reduction`为`"mean"`时，输出`y`被除以`input`包含的元素个数；当`reduction`为`"batchmean"`时，输出`y`被除以`input`形状第一维的大小（即batch尺寸）；`reduction`为`"none"`或`"sum"`时，`y`保持不变。张量除以标量转变为使用`tbe.vmuls`将张量乘以标量的倒数。

KlDivLossGrad算子TBE版本的整体流程图如下图所示：

```mermaid
---
config:
  flowchart:
    curve: linear
---
flowchart TD
	bg((开始))
  bf{bfloat16/float16?}
  bg --> bf
  cb[cast到float32]
  bf --是--> cb
  bd[广播]
  cb --> bd
  bf --否--> bd
  lt{log_target?}
  bd --> lt
  ex["target = exp(target)"]
  lt --是--> ex
  c["res = -(target * grad)"]
  ex --> c
  lt --否--> c
  rd{reduction?}
  c --> rd
  m["res = res / input.numel()"]
  bm["res = res / input.shape[0]"]
  bf2{bfloat16/float16?}
  rd --mean--> m
  rd --"sum/none"--> bf2
  rd --batchmean--> bm
  m --> bf2
  bm --> bf2
  bc[cast回原类型]
  bf2 --是--> bc
  ed((结束))
  bc --> ed
  bf2 --否--> ed
```

# 二、需求分析

## 2.1 外部组件依赖

不涉及外部组件依赖。

## 2.2 内部适配模块

适配Aclnn接口和图模式调用。

## 2.3 需求模块设计

### 2.3.1 Ascend C算子原型

#### 1) 原型设计

|    **名称**    | **类别** |        **dtype**         | **format** |      **shape**        |                              **介绍**                              |
| :------------: | :------: | :----------------------: | :--------: | :-------------------: | :----------------------------------------------------------------: |
|    **grad**    | 必选输入 | float16/float32/bfloat16 |     ND     |       任意形状        | 上游梯度张量。                                                     |
|   **input**    | 必选输入 | float16/float32/bfloat16 |     ND     |       任意形状        | 预测输出张量。                                                     |
|   **target**   | 必选输入 | float16/float32/bfloat16 |     ND     |       任意形状        | 真实标签张量。                                                     |
|     **y**      | 必选输出 | float16/float32/bfloat16 |     ND     | 与输入input形状一致 | input的梯度张量。                                                     |
| **reduction**  | 可选属性 |          string          |     -      |           -           | 归约模式，支持"none"、"mean"、"sum"、"batchmean"，默认为"mean"。 |
| **log_target** | 可选属性 |           bool           |     -      |           -           | target是否为对数概率。                                            |

#### 2) 相关约束

- 三个输入和输出的数据类型一致。
- 三个输入的形状满足广播机制。
- 由相应的正向算子KLDivV2可知，`input`和`target`形状一致。`grad`在`reduction`为`"none"`时，形状与`input`相同，其余情况只包含一个元素。

# 三、需求详细设计

## 3.1 使能方式

Aclnn直调。

## 3.2 需求总体设计

### 3.2.1 host侧设计

#### 3.2.1.1 分核策略

优先使用满核的原则，结合32B内存对齐规则：

- 如果核间能均分，可视作无大小核区分，大核小核数据块一致；
- 如果核间不能均分，需要将余出的数据块分配到前几个核上。

#### 3.2.1.2 数据分块和内存优化策略

充分使用UB空间的原则。在确保地址对齐的前提下，选择尽可能大的tile尺寸。开启double buffer。

当`reduction`为`"none"`时，需要为`grad`、`target`和`y`申请que。其余情况只需为`target`和`y`申请que，`grad`中的唯一元素通过`GlobalTensor::GetValue()`获取。

计算过程中无需额外buffer来存储中间结果。

当数据类型为`bfloat16`时，需要为各组输入输出的que申请额外的`float32`类型的buffer（大小为2倍tile尺寸），用于数据类型转换与计算。

当数据类型为`float32`时，tile尺寸计算公式为

$$
  \text{tile\_size} = \begin{cases} 
  \text{ub\_size} / 6 & \text{if } \text{reduction} = \text{none} \\
  \text{ub\_size} / 4 & \text{otherwise}
  \end{cases}
$$

当数据类型为`bfloat16`/`float16`时，tile尺寸计算公式为

$$
  \text{tile\_size} = \begin{cases} 
  \text{ub\_size} / 12 & \text{if } \text{reduction} = \text{none} \\
  \text{ub\_size} / 8 & \text{otherwise}
  \end{cases}
$$

#### 3.2.1.3 tilingKey规划策略

使用tiling模板编程设置tiling key。设置两个模板参数

- `logTarget`：`bool`类型模板参数。等于算子属性`log_target`。
- `broadcast`：`bool`类型模板参数。当`reduction`不为`"none"`时，为`true`。

#### 3.2.1.4 tiling结构体其他成员

设置`float`类型成员`coff`，将`input`形状相关参数传递给kernel。

$$
  \text{coff} = \begin{cases} 
  \text{input.numel()} & \text{if } \text{reduction} = \text{mean} \\
  \text{input.shape[0]} & \text{if } \text{reduction} = \text{batchmean} \\
  \text{1.0} & \text{otherwise}
  \end{cases}
$$

### 3.2.2 kernel侧设计

#### 3.2.2.1 kernel侧实现描述

根据算子属性的不同组合，共有四种运算逻辑的实现。

- ComputeImpl：当`log_target`为`false`，`reduction`为`"none"`时使用，使用`Mul`将`grad`和`target`相乘，使用`Muls`取负值。
- ComputeImplLog：当`log_target`为`true`，`reduction`为`"none"`时使用，先用`Exp`对`target`取指数，后同ComputeImpl。
- ComputeImplBroadCast：当`log_target`为`false`，`reduction`不为`"none"`时使用，使用`Muls`将`target`和`grad`相乘，使用`Muls`将结果乘以`-coff`。
- ComputeImplBroadCastLog：当`log_target`为`true`，`reduction`不为`"none"`时使用，先用`Exp`对`target`取指数，后同ComputeImplBroadCast。

### 3.2.2.2 Ascend C实现流程图

```mermaid
---
config:
  flowchart:
    curve: linear
---
flowchart TD
  Start((开始)) --> InitGM["设置偏移量"]
  InitGM --> InitAlloca["分配Que/Buf"]
  InitAlloca --> InitBrdCheck{"broadcast?"}
  InitBrdCheck -- 是 --> InitPolicy["读取Grad中的唯一元素"]
  InitPolicy --> InitCoff["设置coff"]
  InitBrdCheck -- 否 --> Loop{"还有待处理数据？"}
  InitCoff --> Loop
  Loop -- 否 --> End((结束))
  Loop -- 是 --> CopyGradCheck{"broadcast?"}
  CopyGradCheck -- 否 --> CopyGrad["CopyIn grad"]
  CopyGradCheck -- 是 --> CopyTarget["CopyIn target"]
  CopyGrad --> CopyTarget
  CopyTarget --> Bf16Check{"bfloat16/float16?"}
  
  Bf16Check -- 是 --> CastTarget["Cast target到fp32"]
  CastTarget --> BrdBfCheck{"broadcast?"}
  BrdBfCheck -- 否 --> CastGradBf["Cast grad到fp32"]
  CastGradBf --> CompNoBrdBf["ComputeImpl[Log]"]
  BrdBfCheck -- 是 --> CompBrdBf["ComputeImplBroadCast[Log]"]
  CompNoBrdBf --> CastY["Cast y回原类型"]
  CompBrdBf --> CastY
  
  Bf16Check -- 否 --> BrdCheck{"broadcast?"}
  BrdCheck -- 否 --> CompNoBrd["ComputeImpl[Log]"]
  CompNoBrd --> CopyOutY["CopyOut y"]
  BrdCheck -- 是 --> CompBrd["ComputeImplBroadCast[Log]"]
  CompBrd --> CopyOutY
  CastY --> CopyOutY
  
  CopyOutY --> Loop
```

### 3.2.2.3 Ascend C实现流程图与TBE流程图存在差异点和原因

TBE算子使用了broadcast，这在Ascend C中是无法使用的。根据可能的实际情况进行特化，得到4种计算步骤，对应4种impl。

## 3.3 支持硬件

|      支持的芯片版本       | 涉及勾选 |
| :-----------------------: | :------: |
|   香橙派OrangePi AIpro    |          |
| Atlas 200I/500 A2推理产品 |          |
|      Atlas 800I/T A2      |    √     |

## 3.4 算子约束限制

不支持除标量外的广播。

# 四、特性交叉分析

无

# 五、可维可测分析

## 5.1 精度标准/性能标准

| 验收标准 | 描述(不涉及说明原因) | 标准来源 |
| :-----: | :----------------: | :------: |
| 精度标准 |   不低于TBE版本   |          |
| 性能标准 |   不低于TBE版本   |          |

## 5.2 兼容性分析

新算子，不涉及兼容性分析
