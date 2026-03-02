
## 需求背景

### 需求来源

通过社区任务完成开源仓算子贡献的需求

### 背景介绍

算子功能: 计算ELU反向传播，计算公式：

- 当 activation > 0 时：gradient_output = gradient_input × 1
- 当 activation ≤ 0 时：gradient_output = gradient_input × (activation + 1)

1. elu_grad算子实现优化
   - kernel实现：
      - /usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/elu_grad.py
   - 算子原型：
      - /usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/
   - 算子信息库：
      - /usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json

2. elu_grad算子现状分析
   1. TBE算子支持的数据类型和数据格式
      - elu_grad算子输入数据input_data支持FLOAT16、FLOAT32数据类型，'ND', 'NCHW', 'NHWC', 'NC1HWC0'数据格式的输入。
      - 输出数据类型与输入数据类型保持一致。
   2. TBE算子实现描述
      1. 输入与初始化
        接收两个输入张量：
        grads: 上游传递的梯度值
        activations: ELU激活函数的输出值
        定义常数：num_zero = 0.0，num_one = 1.0
        获取输入梯度的数据类型(dtype)和形状(shape)
      2. 数据类型处理
        检查是否为float16类型且硬件支持float32运算
        如果满足条件，将grads和activations转换为float32类型进行计算
        否则保持原有数据类型

      3. 梯度计算（分三种情况）
           1. 情况A：硬件版本>=200且为float32类型
              1. 计算：add_res = activations + 1
              2. 创建掩码：mask_temp = (activations ≤ 0)  
              3. 选择运算：res_mask = mask_temp ? add_res : 1
              4. 最终梯度：res = res_mask * grads
           2. 情况B：硬件支持vmins操作
              1. 计算最小值：min_res = min(activations, 0)
              2. 加1运算：add_res = min_res + 1
              3. 最终梯度：res = add_res * grads
           3. 情况C：回退方案
              1. 将标量0和1广播为与输入相同形状的张量
              2. 计算最小值：min_res = min(activations, 广播后的0)
              3. 加1运算：add_res = min_res + 广播后的1
              4. 最终梯度：res = add_res * grads
              5. 输出处理
                  - 如果初始类型为float16，将结果转换回float16
                  - 返回计算得到的梯度张量res

   3. TBE算子实现流程图
      - elu_grad算子TBE版本的整体流程图如下图所示：

```mermaid
flowchart TD
    Start([开始]) --> Init[初始化参数<br>num_zero=0.0, num_one=1.0]
    
    Init --> CheckType{"数据类型检查<br>dtype == float16<br>且支持float32?"}
    
    CheckType -->|是| Convert[类型提升<br>grads, activations → float32]
    CheckType -->|否| KeepType[保持原数据类型]
    
    Convert --> CheckHardware{"硬件版本>=200<br>且dtype_present==float32?"}
    KeepType --> CheckHardware
    
    CheckHardware -->|是| BranchA[分支A计算]
    CheckHardware -->|否| CheckVMins{支持vmins操作?}
    
    CheckVMins -->|是| BranchB[分支B计算]
    CheckVMins -->|否| BranchC[分支C计算]
    
    subgraph BranchA [分支A: 向量比较方案]
        A1[add_res = activations + 1]
        A2["mask_temp = (activations ≤ 0)"]
        A3["res_mask = mask_temp ? add_res : 1"]
        A4[res = res_mask * grads]
        
        A1 --> A2 --> A3 --> A4
    end
    
    subgraph BranchB [分支B: vmins方案]
        B1["min_res = min(activations, 0)"]
        B2["add_res = min_res + 1"]
        B3["res = add_res * grads"]
        
        B1 --> B2 --> B3
    end
    
    subgraph BranchC [分支C: 广播方案]
        C1[广播0和1为张量]
        C2["min_res = min(activations, 0张量)"]
        C3["add_res = min_res + 1张量"]
        C4["res = add_res * grads"]
        
        C1 --> C2 --> C3 --> C4
    end
    
    BranchA --> CheckConvert{需要类型转换?}
    BranchB --> CheckConvert
    BranchC --> CheckConvert
    
    CheckConvert -->|dtype != dtype_present| ConvertBack[转换为原类型]
    CheckConvert -->|否| Output[输出梯度res]
    
    ConvertBack --> Output
    Output --> End([结束])
```

## 需求分析

1. 外部组件依赖
   <!-- 根据实际情况选择已适配的外部依赖 -->
2. 内部适配模块
   <!-- 根据实际情况选择已适配的内部模块 -->
3. 需求模块设计
   1. AscendC算子原型
      <!-- 除《算子任务书》中不要求适配的部分外，其他TBE算子对齐 -->
   2. AscendC算子相关约束
      <!-- 填写与TBE算子相比缺失那些功能 -->

## 需求详细设计

### 使能方式

参考ops-nn/math/elu_grad。

### 需求总体设计

#### host侧设计

1. 分核策略
   1. 优先使用满核的原则。
   2. 如果核间能均分，可视作无大小核区分，大核小核数据块一致；
   3. 如果核间不能均分，需要将余出的数据块分配到前几个核上。
   4. 数据量很小时，直接使用单核处理，不再用多核。

2. 数据分块和内存优化策略
   单core内切分策略
   1. 充分使用UB空间的原则。
   2. 需要考虑不同硬件的UB大小不同、是否开启double buffer、kernel侧API实现过程中是否需要临时数据的储存，综合考虑单核内切分的大小。

3. tilingKey规划策略
   1. 只用一个tilingKey。

#### kernel侧设计

   1. kernel侧实现描述
      - 进行Init和Process两个阶段，其中Process包括搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。
      - 从GM搬入 grads 和 activations 到UB中。
      - 计算：
        - 使用Mins指令计算tmp0 = Mins(activation, 0)
        - 使用Adds指令计算tmp1 = tmp0 + 1
        - 使用Mul指令计算tmp2 = tmp1 * grads
      - 将UB中的out tensor搬出到Global Memory中。
   2. AscendC实现流程图
   elu_grad算子流程见下图。

```mermaid
flowchart TD
    Start([开始]) --> LoadData[从Global Memory搬入数据<br>• grads<br>• activations<br>到Unified Buffer中]

    LoadData --> ComputeStart[开始计算]

    ComputeStart --> MinsCompute["Mins指令计算<br>tmp0 = min(activation, 0)"]

    MinsCompute --> AddsCompute[Adds指令计算<br>tmp1 = tmp0 + 1]

    AddsCompute --> MulCompute[Mul指令计算<br>tmp2 = tmp1 * grads]

    MulCompute --> StoreData[将UB中的输出张量<br>搬出到Global Memory中]

    StoreData --> End([结束])
```

#### AscendC实现流程图与TBE流程图存在的差异点和原因

### 支持硬件

| 产品                                                                            | 是否支持 |
| :------------------------------------------------------------------------------ | :------: |
| <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term> |    √     |

### 算子约束限制

| 参数名      | 类别     | 描述       | 数据类型         | 数据格式                |
| :---------- | :------- | :--------- | :--------------- | :---------------------- |
| grads       | 输入张量 | 输入张量。 | FLOAT16, FLOAT32 | ND, NCHW, NHWC, NC1HWC0 |
| activations | 输入张量 | 输入张量。 | FLOAT16, FLOAT32 | ND, NCHW, NHWC, NC1HWC0 |
| out         | 输出张量 | 输出张量。 | FLOAT16, FLOAT32 | ND, NCHW, NHWC, NC1HWC0 |

## 特性交叉分析

无

## 可维可测分析

### 精度标准/性能标准

精度不低于TBE，性能不低于TBE

### 兼容性分析

无
