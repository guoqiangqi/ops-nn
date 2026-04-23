# 1需求背景（required）

## 1.1需求来源

通过社区任务完成开源仓SmoothL1LossGradV2算子Ascend C版本实现的需求。

## 1.2背景介绍

### 1.2.1 SmoothL1LossGradV2算子实现优化

基于SmoothL1LossGradV2算子历史TBE版本使用Ascend C编程语言进行优化。

SmoothL1LossGradV2算子（TBE）实现路径和相关API路径：  

- kernel实现：
  /usr/local/Ascend/8.5.0.alpha001/opp_legacy/built-in/op_impl/ai_core/tbe/impl/dynamic/smooth_l1_loss_grad_v2.py  

- 算子原型：
  /usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/reduce_ops.h

- 算子信息库：
  /usr/local/Ascend/8.5.0.alpha001/opp_legacy/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json

- 算子功能：
  计算aclnnSmoothL1Loss api的反向传播，支持mean、sum、none三种reduction方式

### 1.2.2 smooth_l1_loss_grad_v2算子现状分析

基于smooth_l1_loss_grad_v2算子TBE版本的功能分析，当前支持的能力如下： 
输入支持：

- predict：支持float16、float32、bfloat16三种数据格式，支持动态形状/动态秩
- label：支持float16、float32、bfloat16三种数据格式，支持动态形状/动态秩
- dout：支持float16、float32、bfloat16三种数据格式，支持动态形状/动态秩

输入x支持float16和float32两种数据格式，输入axes支持int32和int64两种数据格式。内部计算精度根据平台能力自适应选择float16或float32。  
  在数值稳定处理方面，在float16计算精度下采用数值稳定算法防止指数计算溢出，实现策略为x = x - 9，然后计算exp(x)，接着进行sum(exp)计算，再进行log(sum)计算，最后通过result = result + 9完成偏移补偿，从而保证float16精度下的计算稳定性。  

Smooth L1 Loss函数的定义为：

$$
\text{SmoothL1Loss}(x) = 
\begin{cases} 
0.5 \times \dfrac{x^2}{\sigma}, & \text{if } |x| < \sigma \\
|x| - 0.5 \times \sigma, & \text{otherwise}
\end{cases} 
$$

其中 $x = \text{predict} - \text{label}$，$\sigma$ 是控制平滑区域的超参数。

Smooth L1 Loss函数对 $x$ 的梯度（导数）为：

$$
\frac{d}{dx} \text{SmoothL1Loss}(x) = 
\begin{cases} 
\dfrac{x}{\sigma}, & \text{if } |x| < \sigma \\
\text{sign}(x), & \text{otherwise}
\end{cases}
$$

**TBE实现方式：**  
通过组合基本算子完成计算流程：

1. 计算差值：`x = vsub(predict, label)`

2. 计算三个条件分量：使用`vcmpsel`实现分段函数

3. 合并梯度分量并乘以上游梯度

4. 根据reduction参数进行相应处理  
   
     

SmoothL1LossGradV2算子TBE版本的整体流程图如下图所示：
![](https://gitcode.com/yano0702/figures/blob/main/mermaid_20260306_8892e9.png)
![](https://s3.bmp.ovh/2026/03/06/4FV5uysE.png)
SmoothL1LossGradV2 Compute接口具体实现如下图所示：
![](https://gitcode.com/yano0702/figures/blob/main/e4ac6630c2f42540.png)
![](https://s3.bmp.ovh/imgs/2026/01/13/e4ac6630c2f42540.png)


# 2需求分析

## 2.1 外部组件依赖

不涉及外部组件依赖。

## 2.2 内部适配模块

适配Aclnn接口和图模式调用。

### 2.3.1 算子原型

#### 1) 原型设计

| 名称        | 类别   | dtype                    | format   | shape            | 介绍                                |
|:---------:|:----:|:------------------------:|:--------:|:----------------:|:---------------------------------:|
| predict   | 必选输入 | float16/float32/bfloat16 | NCHW,NC1HWC0,NHWC,ND       | 任意形状（支持动态形状/动态秩） | 预测值张量                             |
| label     | 必选输入 | float16/float32/bfloat16 | NCHW,NC1HWC0,NHWC,ND       | 任意形状（支持动态形状/动态秩） | 标签值张量                             |
| dout      | 必选输入 | float16/float32/bfloat16 | NCHW,NC1HWC0,NHWC,ND       | 任意形状（支持动态形状/动态秩） | 上游梯度张量                            |
| gradient  | 必选输出 | float16/float32/bfloat16 | NCHW,NC1HWC0,NHWC,ND | 同predict         | 梯度输出张量                            |
| sigma     | 可选属性 | float                    | ---      | ---              | 控制平滑区域的参数，默认1.0                   |
| reduction | 可选属性 | string                   | ---      | ---              | 归约方式："none"、"mean"、"sum"，默认"mean" |

#### 2)相关约束

- 输入predict、label、dout支持自动广播

- 输入支持动态形状和动态秩

- 输出gradient的形状和数据类型与predict保持一致

- sigma参数必须为正数

- reduction参数只能为"none"、"mean"、"sum"之一

# 3 需求详细设计

## 3.1 使能方式

Aclnn直调。

## 3.2 需求总体设计

### 3.2.1  host侧设计：

host侧流程图如下图所示
![](https://s3.bmp.ovh/imgs/2026/01/13/88d2c8822bd5dca1.png)

#### 1)tiling策略：

由于SmoothL1LossGradV2是element-wise with broadcast操作，Host侧设计相对简化：

1. **获取输入参数：**
   
   - 获取输入predict的shape和数据类型
   
   - 获取sigma和reduction参数

2. **计算总元素数：**
   
   - 根据predict形状计算总元素数：`total_elements = product(shape)`

3. **确定计算数据类型：**
   
   - 检测硬件是否支持float32计算
   
   - 若支持则使用float32，否则使用float16

4. **内存分配策略：**
   
   - 输入输出数据均需要32B对齐
   
   - 计算每个核心处理的数据块大小

#### 2)分核策略

采用element-wise算子的标准分核策略：  

1. 计算总数据块数：
   
   total_blocks = (total_elements * element_size + 31) / 32

2. 计算每个核心基础处理块数:
   
   blocks_per_core = total_blocks / core_num

3. 计算余数块数：
   
   remainder_blocks = total_blocks % core_num

4. 核间分配:
   
   前`remainder_blocks`个核心处理`blocks_per_core+1`块数据，其余核心处理`blocks_per_core`块数据

5. 边界条件处理：
   
   若单个数据块大小超过UB容量，调整分块策略，若总元素数小于核心数，调整核心使用数

#### 3)数据分块和内存优化策略

1. **获取硬件参数：**
   
   - 获取UB内存大小
   
   - 考虑Double Buffer机制（BUFFER_NUM=2）

2. **根据数据类型计算单次可处理元素数：**
   
   - float32：每32B可处理8个元素
   
   - float16：每32B可处理16个元素
   
   - bfloat16：每32B可处理16个元素

3. **计算tile大小：**
   
     tile_size = (ub_size / 32) / buffer_num * elements_per_32B

4. **确保对齐要求：**
   
   - 确保tile_size满足32B对齐要求
   
   - 确保输入输出地址对齐

#### 4)TilingKey规划策略

由于SmoothL1LossGradV2的计算模式相对固定，采用标准化的TilingKey生成策略：

         tilingKey = GET_TPL_TILING_KEY(0)

### 3.2.2 kernel侧设计：

#### 3.2.2.1 Kernel侧实现描述

Kernel侧实现采用Ascend C标准编程模型，严格遵循分阶段执行流程：

![](https://s3.bmp.ovh/imgs/2026/01/13/bf4d57e226fc2f28.png)

Kernel侧核心分为`Init`初始化阶段和`Process`计算阶段，其中`Process`阶段严格拆分为**数据搬入（CopyIn）、核心计算（Compute）、数据搬出（CopyOut）** 三个子阶段，整体逻辑与Sqrt标准算子对齐，且完全对齐TBE版数据类型约束（仅支持float16/float32），具体实现如下：  

##### 1. Init初始化阶段

- 核心目标：完成输入输出地址绑定、TilingData参数读取、参数合法性校验；

- 关键操作：
  
  1. 校验predict、label、dout、gradient指针非空
  
  2. 校验数据类型为float16/float32/bfloat16
  
  3. 从TilingData中读取计算参数：
     
     - `total_elements`：总元素数
     
     - `tile_size`：单次处理元素数
     
     - `sigma`：平滑参数
     
     - `reduction_type`：归约类型
     
     - `compute_dtype`：计算数据类型
  
  4. 绑定输入输出GM地址

##### 2. Process计算阶段

- **整体循环结构：**
  
  for 每个tile:
  
      CopyIn: 从GM读取predict、label、dout数据到UB
      Compute: 计算梯度
      CopyOut: 将结果写回GM分阶段详细实现：  

###### （1）CopyIn数据搬入阶段

- 核心目标：从GM读取predict、label、dout数据到Unified Buffer（UB），按`tileDataNum`分块；

- 关键操作：
  
  1. 计算当前tile在GM中的起始地址
  
  2. 使用Gather指令读取数据到UB
  
  3. 根据数据类型设置合适的mask
  
  4. 如果支持vector化加载，使用vector化指令提高效率

###### （2）Compute核心计算阶段

- 核心目标：实现Smooth L1 Loss梯度计算，严格保证精度要求

- 关键操作（分数据类型适配）：
  
  1. 计算差值：`x = predict - label`
  
  2. 计算绝对值：`x_abs = |x|`
  
  3. 计算三个条件分量：
     
     - 条件1：当 `x <= -sigma` 时，`smooth1 = -1.0`
     
     - 条件2：当 `x >= sigma` 时，`smooth2 = 1.0`
     
     - 条件3：当 `|x| < sigma` 时，`smooth3 = x / (sigma + epsilon)`
  
  4. 合并梯度分量：`smooth = smooth1 + smooth2 + smooth3`
  
  5. 乘以上游梯度：`gradient = smooth × dout`
  
  6. 处理NaN值：将NaN替换为0
  
  7. 如果`reduction="mean"`，除以总元素数

###### （3）CopyOut数据搬出阶段

- 核心目标：将计算结果写回GM；

- 关键操作：
  
  1. 计算输出地址偏移
  
  2. 使用Scatter指令将数据从UB写回GM
  
  3. 确保写操作对齐和正确性

- 基于`schMode`（调度模式）实现编译期分支选择，与Host侧TilingKey联动：
  
  - `schMode=0`（fp32）：实例化`ReduceLogSumExp<float>`类执行计算；
  - `schMode=1`（fp16）：实例化`ReduceLogSumExp<float16>`类执行计算；

- 核函数启动时，直接复用Host侧Tiling设置的`BlockDim`（核心数），保证核间数据分配与Host侧分核策略一致。

#### 3.2.2.2 AscendC实现流程图

![](https://gitcode.com/yano0702/figures/blob/master/deepseek_mermaid_20260313_d0d189.png)

## 3.3支持硬件

| 支持的芯片版本               | 涉及勾选 |
|:---------------------:|:----:|
| 香橙派OrangePi AIpro     |      |
| Atlas 200I/500 A2推理产品 |      |
| Atlas 800I/T A2       | √    |

## 3.4算子约束限制

1. **广播约束：** 输入predict、label、dout支持广播，但需满足广播规则

2. **形状约束：** 输出gradient的形状与predict保持一致

3. **参数约束：**
   
   - sigma参数必须为正数
   
   - reduction参数只能为"none"、"mean"、"sum"之一

4. **数据类型约束：** 仅支持float16、float32、bfloat16三种数据类型

# 4特性交叉分析

- **与SmoothL1Loss算子的关系：** 本算子是SmoothL1Loss算子的梯度版本，用于反向传播计算

- **与L1LossGrad算子的关系：** 当sigma趋近于0时，SmoothL1LossGrad近似于L1LossGrad

- **与L2LossGrad算子的关系：** 当sigma趋近于无穷大时，SmoothL1LossGrad近似于L2LossGrad

# 5可维可测分析

## 5.1精度标准/性能标准

| 验收标准 | 描述(不涉及说明原因) | 标准来源 |  
|:----:|:----:|:----:|
精度标准|不低于TBE版本   
性能标准|不低于TBE版本   

## 5.2兼容性分析

新算子，不涉及兼容性分析