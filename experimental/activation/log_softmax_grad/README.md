# LogSoftmaxGrad

## 1. 需求背景

### 1.1 需求来源
通过社区任务完成开源仓算子贡献的需求

### 1.2 背景介绍

#### 1.2.1 LogSoftmaxGrad 算子实现优化
基于LogSoftmaxGrad算子历史TBE版本使用Ascend C编程语言进行优化。
LogSoftmaxGrad算子（TBE）实现路径和相关API路径
LogSoftmaxGrad算子实现路径为：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/log_softmax_grad.py
LogSoftmaxGrad算子实现中的API路径：/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/tbe/dsl

#### 1.2.2 LogSoftmaxGrad 算子现状分析
通过对LogSoftmaxGrad算子TBE版本的功能分析，当前支持的能力如下：
1) input_dy(grad), input_x(x), output_z(y) 支持 float16, float32, bfloat16 三种格式的输入。
2) 属性 axis 支持 int 输入或者 list int 输入，默认值是[-1]
3) LogSoftmaxGrad算子不需要对输入进行广播
4) 算子实现调用的tbe接口如下：
    - tbe.cast_to: 数据类型转换
    - tbe.vexp: 计算指数函数
    - tbe.sum: 轴向归约求和
    - tbe.broadcast: 广播归约结果
    - tbe.vmul: 向量乘法
    - tbe.vsub: 向量减法
5) 计算公式如下：
`output_z = input_dy - exp(input_x) * reduce_sum(input_dy, axis)`
其中 input_x 是 LogSoftmax 前向输出(对数形式)，input_dy 是上游梯度，axis 是归约轴。

6) LogSoftmaxGrad算子TBE版本的整体流程：
    - 输入预处理：检查 grad 和 x 的 shape，必要时进行广播
    - 精度提升：当输入为 float16 且平台支持时，提升到 float32 计算
    - 计算 exp(x)：由于 x 是 logsoftmax 输出，exp(x) 即为 softmax 输出
    - 轴向归约：计算 sum(grad, axis, keepdims=True)
    - 广播归约结果：将归约后的值广播回原始 shape
    - 计算最终梯度：grad_x = grad - exp(x) * sum(grad)
    - 精度还原：如果启用了精度提升且输出要求 float16，转换回 float16

## 2. 需求分析

### 2.1 外部组件依赖
不涉及外部组件依赖。

### 2.2 内部适配模块
适配Aclnn接口和图模式调用。

### 2.3 需求模块设计

#### 2.3.1 AscendC 算子原型
| 参数名    | 输入/输出/属性 | 数据类型             | 数据格式  | 描述                     |
|-----------|---------------|---------------------|----------|--------------------------|
| grad      | 输入          | fp16/fp32/bf16      | ND       | 上游梯度                  |
| x         | 输入          | fp16/fp32/bf16      | ND       | LogSoftmax前向输出        |
| axis      | 属性          | listInt             | listInt  | 可选输入，默认值[-1]      |
| y         | 输出          | fp16/fp32/bf16      | ND       | 输入梯度                  |

#### 2.3.2 AscendC 算子相关约束
- Atlas A2 训练系列产品/Atlas 800I A2推理产品支持float16、float32、bfloat16
- grad、x、y 三个张量的 shape 和 dtype 必须完全一致
- 属性axis当前仅支持单轴归约，默认为[-1]
- 张量最大维度数为 8
- 数据需满足 32 字节对齐要求

## 3. 需求详细设计

### 3.1 使能方式
| 上层框架         | 涉及的框架勾选 |
|------------------|----------------|
| FF训练/推理      |                |
| ytorch训练/推理  |                |
| TCT推理          | ✓              |
| Achm直调         | ✓              |
| OPAT调优         |                |
| SGAT子图切分     |                |

### 3.2 需求总体设计

#### 3.2.1 host 侧设计
**tiling策略：**
在tiling函数中会做参数校验，保证输入输出shape完全相同。
获取张量总元素数 totalElements 和归约轴大小 axisSize，计算总行数 totalRows = totalElements / axisSize。

1) 分核策略
根据totalRows进行分核，优先使用满核的原则；
计算每个核处理的行数：rowsPerCore = totalRows / coreNum，remainderRows = totalRows % coreNum；
如果核间能均分，可视作无大小核区分，大核小核数据块一致；
如果核间不能均分，需要将余出的行分配到前几个核上（Big Cores）；
如果totalRows < CoreNum，则设置实际使用的核数为totalRows；
对于单行字节数小于32字节的情况，需调整核数以确保每个核分配的数据满足32字节对齐要求。

2) 数据分块和内存优化策略
充分使用UB空间的原则。
算子总共是两个输入和一个输出，需要临时Buffer存储中间计算结果。
对于float32类型，需要8个Buffer：2输入队列×2(双缓冲) + 1输出队列×2(双缓冲) + 2临时Buffer = 8
对于float16/bfloat16类型，需要10个Buffer：2输入队列×2 + 1输出队列×2 + 4临时Buffer(用于float32精度提升计算) = 10
将UB均分为相应份数，并对齐32字节，计算出每个UB块的数据数量 tileDataNum。
tileDataNum 强制对齐为 axisSize 的倍数，确保每个tile包含完整的行，避免跨行切分。
对于bfloat16和half类型，需要在计算之前进行cast操作提升到float32精度。

3) tilingkey规划策略
当前实现使用单一 tilingkey = 0（LOG_SOFTMAX_GRAD_SCH_MODE_0）

**数据检测：**
对不支持AscendC::Cast() bfloat16向float32转换的硬件在tiling阶段直接失败，并打印报错提示。

#### 3.2.2 kernel 侧设计
进行Init和Process两个阶段，其中Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

1) 根据tiling数据初始化当前核的数据范围。
   根据核索引 blockIdx 判断当前核是 Big Core 还是 Small Core，计算数据偏移量 globalBufferOffset。
   设置 Global Memory 指针，初始化输入输出队列和临时Buffer。

2) 数据类型处理：
   如果输入数据类型为float32，直接计算；
   如果输入数据类型为float16/bfloat16，需先cast到float32进行计算，最后再cast回原精度。

3) 处理流程：
   - CopyIn阶段：将grad和x从GM拷贝到UB的输入队列
   - Compute阶段：执行核心计算
     * Step 1: 计算 exp(x)，其中 x 是 logsoftmax 输出
     * Step 2: 按行归约 grad，对每一行计算 sum_grad_i = Σ(grad[i,j])
     * Step 3: 广播 sum_grad_i 到整行
     * Step 4: 计算 exp(x) * sum(grad)
     * Step 5: 计算最终梯度 grad_x = grad - exp(x) * sum(grad)
     * 特殊情况：当 axisSize == 1 时，直接输出 0
   - CopyOut阶段：将结果从UB拷贝回GM

4) 内存优化：
   float16/bfloat16路径中，临时Buffer被复用以减少UB占用。
   使用双缓冲机制实现CopyIn、Compute、CopyOut的流水线并行。

5) 关键优化点：
   - 行级归约：每次处理一行，避免跨行数据依赖
   - 标量累加：使用标量循环累加，确保数值稳定性
   - Buffer复用：减少UB空间占用
   - 精度保护：float16/bfloat16自动提升到float32计算

### 3.3 支持硬件

| 支持的芯片版本              | 涉及的勾选 |
|----------------------------|-----------|
| 香橙派OrangePi AIpro       |            |
| Atlas 200I/500 A2推理产品  |            |
| Atlas 800I/T A2            | ✓         |

### 3.4 算子约束限制
- 输入输出shape必须相同
- 不支持广播
- 属性axis当前仅支持单轴归约，默认为[-1]
- 三个张量dtype必须一致
- 张量最大维度数 ≤ 8
- 数据需满足 32 字节对齐要求
- 如果当前硬件不支持AscendC::Cast() bfloat16向float32转换，则会报错

## 4. 特性交叉分析

### 4.1 与前向 LogSoftmax 算子的交叉
LogSoftmaxGrad 的输入 x 必须是前向 LogSoftmax 算子的输出，两者的 axis 参数必须一致。
前向 LogSoftmax 的数值精度直接影响反向梯度的准确性，建议前向和反向使用相同 dtype。

### 4.2 与训练框架的交叉
通过 PyTorch 的 torch.nn.functional.log_softmax 的 backward 方法调用。
当启用混合精度训练（AMP）时，本算子内部会自动提升到 float32 计算，确保数值稳定性。
LogSoftmax 通常与 NLLLoss 配合使用，可融合为 CrossEntropyLoss。

### 4.3 与其他梯度算子的交叉
LogSoftmaxGrad 和 SoftmaxGrad 计算公式不同但数学等价：
- LogSoftmaxGrad: `grad_x = grad - exp(x) * sum(grad)`
- SoftmaxGrad: `grad_x = softmax * (grad - sum(grad * softmax))`

## 5. 可维可测分析

### 5.1 精度标准/性能标准
| 验收标准 | 描述                                                      | 标准来源 |
|---------|----------------------------------------------------------|---------|
| 精度标准 | 不低于TBE版本。float32最大绝对误差≤1e-5，float16/bfloat16最大绝对误差≤1e-3 |          |
| 性能标准 | 不低于TBE版本                                              |          |

**测试方法**：
使用 CPU 参考实现（NumPy）作为 Golden 参考，在相同输入数据上分别运行 CPU 和 NPU 实现，计算输出差异的最大绝对误差。

**特殊场景测试**：
- 极小值场景：logsoftmax 输出接近 0
- 大负值场景：logsoftmax 输出很小
- 大 axisSize 场景：测试归约累加的数值稳定性
- 边界情况：axisSize = 1

### 5.2 兼容性分析
新算子，不涉及兼容性分析
