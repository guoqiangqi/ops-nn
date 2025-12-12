# LogSoftmaxGrad

## 1. 需求背景

### 1.1 需求来源
通过社区任务完成开源仓算子贡献的需求

### 1.2 背景介绍

#### 1.2.1 LogSoftmaxGrad 算子实现优化
基于LogSoftmaxGrad算子历史TBE版本使用Ascend C编程语言进行优化。
LogSoftmaxGrad算子（TBE）实现路径和相关API路径
LogSoftmaxGrad算子实现路径为：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic
LogSoftmaxGrad算子实现中的API路径：/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/tbe/dsl

#### 1.2.2 LogSoftmaxGrad 算子现状分析
通过对LogSoftmaxGrad算子TBE版本的功能分析，当前支持的能力如下：
1) input_dy, input_x, output_z 支持 float16, float, bfloat16 三种格式的输入。
2) 属性 axis 支持 int 输入或者 list int 输入，默认值是-1
3) LogSoftmaxGrad算子不需要对输入进行广播
4) 算子实现调用的tbe接口如下：
    - tbe.cast_to
    - tbe.vexp
    - tbe.reduce_sum
    - tbe.broadcast
    - tbe.vmul
    - tbe.vsub
5) 计算公式如下：
`output_z = input_dy - exp(input_x) * reduce_sum(input_dy, axis)`
6) LogSoftmaxGrad算子TBE版本的整体流程图如下图所示：
![TBE LogSoftmaxGrad 流程图](https://raw.gitcode.com/user-images/assets/7649531/cde80842-a4f0-4ceb-883d-e0d279a5d54f/image.png 'image.png')

## 2. 需求分析

### 2.1 外部组件依赖
不涉及外部组件依赖。

### 2.2 内部适配模块
适配Aclnn接口和图模式调用。

### 2.3 需求模块设计

#### 2.3.1 AscendC 算子原型
| 参数名    | 输入/输出/属性 | 数据类型             | 数据格式  | 描述                     |
|-----------|---------------|---------------------|----------|--------------------------|
| input_dy  | 输入          | fp16/fp32/bf16      | ND       |                          |
| input_x   | 输入          | fp16/fp32/bf16      | ND       |                          |
| axis      | 属性          | int                 | listInt  | 可选输入，默认值[-1]      |
| output_z  | 输出          | fp16/fp32/bf16      | ND       |                          |

#### 2.3.2 AscendC 算子相关约束
- Atlas A2 训练系列产品/Atlas 800I A2推理产品float16、float32、bfloat16
- 关于属性axis，如果是多个 reduce 轴，这些 reduce 轴必须连续，比如输入是5维的，那 axis 可以是[2], [-1], [2, 3], 
但是不能是[2, 4]这种不连续的，因为这样的reduce操作不符合算子语义。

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
在tiling函数中会做参数校验，保证输入输出shape完全相同，并且axis里面的reduce轴都是连续的。
然后根据输入属性axis对当前shape进行合轴操作，这样任意shape合轴完成后，就只剩三个轴，形状如下：
`[mergedDim0, mergedDim1, mergedDim2]`
- 如果axis中指定的最小reduce轴是0，那么 mergedDim0 = 1
- 如果axis中指定的最小reduce轴是0，那么 mergedDim2 = 1

通过平台信息获取UbSize和CoreNum。
1) 分核策略
根据mergedDim0进行分核，优先使用满核的原则；
如果核间能均分，可视作无大小核区分，大核小核数据块一致；
如果核间不能均分，需要将余出的数据块分配到前几个核上；
如果mergedDim0 < CoreNum，则设置实际使用的核数为mergedDim0；
2) 数据分块和内存优化策略
充分使用UB空间的原则。
算子总共是两个输入和一个输出，input_dy需要进行累加和reduce操作，所以给他开启double buffer，分配2块UB空间，给reduce操作留一块空间，input_x和output_z各1块空间，总共5块，将UB均分为5份，并对齐BLOCK_SIZE，计算出每个UB块的数据数量。
对于bfloat16和half类型，需要再计算之前就做cast操作，这里将搬入的UB空间和Cast结果的UB空间复用，搬入时将数据放到UB块的后半部分，再cast到整个UB块。
单个UB块内是一个二维数据，`[dim1Tile, dim2Tile]`，dim1Tile最大值是256，dim2Tile是64个float，kernel内根据dim1Tile切分mergedDim1，循环搬入input_dy，然后累加到当前UB块上，最后对当前UB块进行转置并按行reduce操作，即可得到reduce的值，这样便能充分利用UB空间。
3) tilingkey规划策略
- 如果mergedDim1值为1，即不需要进行reduce操作，tilingkey为0，此时不需要考虑维度，直接将tensor拍平即可，然后均分到每个核处理
- 其他情况，tilingkey为1；

**数据检测：**
对不支持AscendC::Cast() bfloat16向float32转换的硬件进行直接在tiling策略时失败，并打印报错提示。

#### 3.2.2 kernel 侧设计
进行Init和Process两个阶段，其中Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。
1) 根据不同的tilingkey实例化不同的核函数对象。
2) 根据golden实现，所有数据都需要cast为float32计算，如果当前数据类型不是float32,则搬入数据后就进行cast操作，并且复用空间，图上空间有限，就没有画出来。
3) 根据mergedDim0计算当前核需要处理那些数据，计算出start和end，开启第一层循环。
4) 根据mergedDim1和dim2Tile确定第二层循环的循环次数。
5) tilingKey0 的流程如下：
这种情况将公式化简得：`output_z = (input_dy - 1) * exp(input_x)`
![AscendC LogSoftmaxGrad tilingKey0 流程图](https://raw.gitcode.com/user-images/assets/7649531/ff2a4674-612b-4743-b7f5-a40ceb024d34/image.png 'image.png')
6) tilingKey1 的流程如下：
![AscendC LogSoftmaxGrad tilingKey1 流程图]![image.png](https://raw.gitcode.com/user-images/assets/7649531/00c05de6-0e47-4b49-8849-18431d9e133d/image.png 'image.png')

### 3.3 支持硬件

| 支持的芯片版本              | 涉及的勾选 |
|----------------------------|-----------|
| 香橙派OrangePi AIpro       |            |
| Atlas 200I/500 A2推理产品  |            |
| Atlas 800I/T A2            | ✓         |

### 3.4 算子约束限制
- 输入输出shape必须相同
- 不支持广播
- 属性axis为多个轴时，轴必须连续
- 如果当前硬件不支持AscendC::Cast() bfloat16向float32转换，则会报错

## 4. 特性交叉分析
无

## 5. 可维可测分析

### 5.1 精度标准/性能标准
| 验收标准 | 描述(不涉及说明原因) | 标准来源 |
|---------|------------------- -|---------|
| 精度标准 | 不低于TBE版本       |          |
| 性能标准 | 不低于TBE版本       |          |

### 5.2 兼容性分析
新算子，不涉及兼容性分析
