# **需求背景**

## **需求来源**

基于L2Loss算子历史TBE版本，使用Ascend C编程语言进行改造与优化，以提升算子在昇腾芯片上的执行效率和泛化能力。

L2Loss算子实现路径为：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl

L2Loss算子实现中的API路径：/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/tbe/dsl

## **TBE源码分析**

通过对L2Loss算子TBE版本的源码（l2_loss_compute 与 l2_loss）进行分析，当前支持的能力与核心逻辑如下：

1. **支持的数据类型**：输入 x 支持 bfloat16、float16、float32 三种数据类型。输出 y 类型与输入保持一致。  
2. **全局规约求和**：根据TBE源码中 input_axis 的构造以及 REDUCE_MODE_REDUCE_ALL 的设置，L2Loss是对整个输入Tensor的所有元素进行规约求和，不保留维度（输出为标量或长度为1的Tensor）。  
3. **高精度与计算逻辑**：  
   * 数学公式为：$L2Loss = \sum \frac{x^2}{2}$。  
   * TBE实现中将其转换为：$\sum (x \times \frac{1}{\sqrt{2}})^2$。  
   * **精度保护**：为了防止平方和累加过程中的精度溢出，在支持 float32 atomic_add 与 vmul 的非Ascend310P硬件上，即使输入为 float16 或 bfloat16，也会在计算前将输入强转为 float32。  
   * 计算完成后，如果原始输出数据类型为 float16 或 bfloat16，再通过 cast_to 或 round 将结果转换回对应类型。

L2Loss算子TBE实现整体流程图如下:
![image.png](https://raw.gitcode.com/user-images/assets/7649531/15603a73-8af9-4e0c-b57d-0bce87515fd2/image.png 'image.png')
# **需求分析**

## **外部组件依赖**

不涉及外部组件依赖。

## **内部适配模块**

适配Aclnn接口调用。

## **需求模块设计**

### **算子原型**

| **名称** | **类别** | **dtype** | **format** | **shape** | **介绍** |
|--|--|--|--|--|--|
| x | 输入 | fp16/fp32/bf16 | ND | all | 需要计算L2Loss的输入Tensor |
| y | 输出 | fp16/fp32/bf16 | ND | all | 计算L2Loss后的输出Tensor（标量结果） |

## **算子支持型号**

Atlas A2 训练系列产品 / Atlas 800I A2推理产品

# **需求详细设计**

## **使能方式**

| **上层框架** | **涉及的框架勾选** |
|--|--|
| TF训练/推理 | |
| Pytorch训练/推理 | |
| ATC推理 | √ |
| Aclnn直调 | √ |
| OPAT调优 | |
| SGAT子图切分 | |

# **需求总体设计**

### **host侧设计方案**

L2Loss是对全量数据进行ReduceSum，因此在host侧需要将Tensor的所有元素视作一个一维连续数组进行处理和数据切分。

**任务均分策略**：根据输入Tensor的总元素个数来计算总任务量，结合硬件的核数（coreNum）进行均分，确保各个计算核心能够均匀分配到数据块。

#### **1) 分核策略**

* **全量规约场景**：计算总数据量大小 total_elements。  
* 优先使用满核原则，将 total_elements 除以 coreNum。  
* 如果核间能均分，各核搬运的数据块一致。  
* 如果核间不能均分，将余出的数据量按最小数据粒度（如32 Bytes）分配到前几个大核上，确保每个核心处理的数据量对齐且不越界。

#### **2) 数据分块和内存优化策略**

* **UB内存大小获取**：通过获取平台UB内存的大小，合理划分Local Memory。由于L2Loss需要进行类型转换（Cast）、标量乘（Muls）、向量乘（Mul），需要为这些中间步骤分配临时Buffer。  
* **Tile块计算**：基于双缓冲（Double Buffer）机制，结合中间过程所需的Buffer数量（输入、Cast后FP32、乘法中间态），计算出单次可搬入UB的最大元素个数。  
* **全局求和（Atomic Add）**：因为是多核并行处理全量数据，每个核心在UB内部完成分块数据的 Muls -> Mul -> Local ReduceSum 计算后，需通过 Global Memory 上的 Atomic Add 操作，将各核的部分和（Partial Sum）累加到最终的输出地址中。

#### **3) tilingkey规划策略**

由于L2Loss本质是纯粹的全局求和（All Reduce），其行为逻辑唯一，无需划分不同tilingKey：

* **Key 0**：全量规约（All Reduce），对所有数据进行平方损失运算并求和。

### **kernel侧设计方案**

Kernel侧执行Init和Process两个阶段，Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

1. **初始化阶段**：读取Tiling参数，初始化Global Memory地址，并根据开启的流水线分配UB中的Queue以及中间计算用的LocalTensor。  
2. **精度保护机制**：根据TBE源码逻辑，若输入类型为 half (float16) 或 bfloat16，则在 Compute 阶段先将 Vector 中的数据Cast转换为 float32，然后再进行后续计算，以避免平方和累加时精度溢出。  
3. **计算阶段**：  
   * **Muls**: 调用Ascend C的 Muls 接口，将数据乘以 $\frac {1}{\sqrt {2}}$（即常数 0.70710678）。  
   * **Mul**: 调用 Mul 接口，将上述结果与自身相乘，完成平方操作。  
   * **Local Reduce**: 调用 Ascend C 的 ReduceSum API 完成该分块数据的本地求和。  
4. **输出阶段**：通过 SetAtomicAdd 或等效的全局累加指令，将当前核的本地规约结果累加到Global Memory的输出Tensor上。如果要求输出类型是FP16/BF16，在所有核心累加完成前/后需要进行类型 Cast 转换写回。

其流程图如下：
![image.png](https://raw.gitcode.com/user-images/assets/7649531/77150e0d-0d23-4317-800d-c37f30cb5ca4/image.png 'image.png')
## **支持硬件**

| **支持的芯片版本** | **涉及勾选** |
|--|--|
| 香橙派OrangePi AIpro | |
| Atlas 200I/500 A2推理产品 | |
| Atlas 800I/T A2 | √ |

## **算子约束限制**

不支持广播。

# **特性交叉分析可维可测分析**

## **精度标准/性能标准**

| **验收标准** | **描述(不涉及说明原因)** | **标准来源** |
|--|--|--|
| 精度标准 | 不低于TBE版本 | 历史TBE对标 |
| 性能标准 | 不低于TBE版本 | 历史TBE对标 |

## **兼容性分析**

新算子Ascend C化，不涉及对外接口的不兼容性分析。

## **关联的Issue**

暂无

## **测试**

不涉及

## **文档更新**

无

## **类型标签**

* [ ] Bug修复  
* [ ] 新特性  
* [ ] 性能优化  
* [ ] 文档更新  
* [x] 其他，请描述：社区任务算子设计文档