# 1需求背景（required）
## 1.1需求来源
通过社区任务完成开源仓 SigmoidCrossEntropyWithLogitsGradV2 算子贡献的需求。
## 1.2背景介绍
### 1.2.1 SigmoidCrossEntropyWithLogitsGradV2算子实现优化
基于 SigmoidCrossEntropyWithLogitsGradV2 算子 TBE 版本，使用 Ascend C 编程语言进行重构与优化，旨在提升算子在 Ascend 910B 等新一代硬件上的执行效率与开发灵活性。

SigmoidCrossEntropyWithLogitsGradV2算子（TBE）实现路径和相关API路径  
kernel实现：
/usr/local/Ascend/8.5.0.alpha001/opp_legacy/built-in/op_impl/ai_core/tbe/impl/dynamic/sigmoid_cross_entropy_with_logits_grad_v2.py   
算子信息库：
/usr/local/Ascend/8.5.0.alpha001/opp_legacy/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json

### 1.2.2 SigmoidCrossEntropyWithLogitsGradV2算子现状分析
基于 SigmoidCrossEntropyWithLogitsGradV2 算子 TBE 版本的功能分析，当前支持的能力与核心策略如下：  
 - 输入输出能力：
   - 支持输入 predict (x), target, dout 为 float16、float32 和 bfloat16 三种数据格式；
   - 支持可选输入 weight 和 pos_weight，且支持与主输入不同的形状（通过广播机制适配），例如 pos_weight 为标量或短向量；
   - 支持 ND（任意维度）格式，支持动态形状（Dynamic Shape）输入。
 - 核心计算表达式：
   - 算子基于 Sigmoid 交叉熵 的导数推导，根据是否输入 pos_weight 分为两条数学路径：
    1. 路径 A（存在 pos_weight）：gradient = ((log_weight + 1 - target) * sigmoid(predict) - log_weight) * dout  
    此路径包含多次乘加运算，TBE 通过组合 vmul, vadd, vsub 实现。
    2. 路径 B（不存在 pos_weight）：gradient = (sigmoid(predict) - target) * dout  
   此路径为标准 Sigmoid 导数形式，计算量较小。
 - 计算精度与类型安全保证：
   - 高精度计算模式：无论输入是 float16 还是 bfloat16，算子内部强制将数据 Cast 为 float32 进行核心计算（Sigmoid、Exp、Mul、Add），以保证梯度计算的精度，避免低精度下的下溢或舍入误差；
   - 输出类型对齐：计算结束后，将结果转换回原始输入类型。对于 bfloat16，特别采用了 Round 操作以符合 BF16 的截断标准；对于 float16 则直接 Cast。
 - 形状与广播处理能力：
   - 利用 shape_util.unify_broadcast_shapes 自动推导所有输入的最大公共形状；
   - 利用 tbe.broadcast 接口，支持将标量或低维度的 pos_weight/weight 自动扩展，适配主输入的维度，实现逐元素的加权计算。

SigmoidCrossEntropyWithLogitsGradV2算子TBE版本的整体流程图如下图所示：
![exported_image (1).png](https://s3.bmp.ovh/imgs/2026/01/13/0e53e4f98664e106.png 'exported_image (1).png')
sigmoid_cross_entropy_with_logits_grad_v2_compute接口具体实现如下图所示：
![exported_image.png](https://s3.bmp.ovh/imgs/2026/01/13/5377ab83d321dbfe.png 'exported_image.png')


# 2需求分析
## 2.1 外部组件依赖
不涉及外部组件依赖。
## 2.2 内部适配模块
适配Aclnn接口和图模式调用。
### 2.3.1 算子原型
#### 1) 原型设计
| 名称       | 类别       | dtype                  | format | shape                     | 介绍                                                                 |
|:---------:|:---------:|:----------------------:|:------:|:------------------------:|:--------------------------------------------------------------------:|
| predict          | 必选输入   | float16/float32/bfloat16 | ND     | 任意形状 | 预测值 logits，作为梯度计算的主体                   |
| target       | 必选输入   | float16/float32/bfloat16	                  | ND     | 任意形状| 真实标签值，需与 predict 广播兼容 |
| dout       | 必选输入   | float16/float32/bfloat16	                  | ND     | 任意形状| 上游传回的梯度 |
| weight          | 可选输入   | float16/float32/bfloat16 | ND     | 任意形状                | 样本权重，若存在则对梯度进行加权 |
| pos_weight  | 可选输入   | float16/float32/bfloat16                   | ND    | 任意形状                      | 正样本权重，用于调节正负样本不平衡  |
| gradient  | 必选输出   | float16/float32/bfloat16                   | ND    | 任意形状                      | 计算得到的梯度结果  |
| reduction  | 属性   | String                   | ---    | ---                      | 归约模式，支持 "mean", "sum", "none"。默认为 "mean"  |
#### 2)相关约束
输入数据类型必须一致。  
广播约束：各输入 Shape 必须满足广播规则。本 Ascend C 实现重点支持标量广播（Scalar to Tensor）和向量广播（Vector to Tensor），对于复杂的维度非对齐广播（如 Mx1 对 1xN），建议依赖框架层的 Broadcast 算子预处理。

# 3 需求详细设计
## 3.1 使能方式
Aclnn直调。
## 3.2 需求总体设计
### 3.2.1  host侧设计：
#### 3.2.1.1  tiling策略（基础切分）   
由于该算子本质为 Element-wise（逐元素）计算（即使包含广播，逻辑上也映射为逐元素），采用线性切分策略。  
获取 Shape 信息：在 Host 侧获取 predict 的 Shape，计算总元素个数 totalLength。  
计算归一化系数 (Global Scale)： 解析 reduction 属性；TBE 在编译期计算系数，Ascend C 移至 Host 侧计算，避免 Kernel 侧除法；若 reduction == "mean"，计算 globalScale = 1.0 / totalLength；若 reduction == "sum" 或 "none"，globalScale = 1.0。  
判断可选输入状态：检查 weight 是否存在（指针非空或 Shape 有效），设置 TilingData 标志位 has_weight；检查 pos_weight 是否存在，设置 TilingData 标志位 has_pos_weight。  
  
#### 3.2.1.2  分核策略  
优先使用满核的原则，结合32B内存对齐规则：  
如果核间能均分，可视作无大小核区分，大核小核数据块一致；  
如果核间不能均分，需要将余出的数据块分配到前几个核上。  
输入数据大小计算（基于输出元素数分核，对齐32B内存）：  
totalOutputBlockNum = (outputDataNum * inputBytes + BLOCK_SIZE - 1) / BLOCK_SIZE // 输出总块数（32B对齐）
everyCoreOutputBlockNum = totalOutputBlockNum / coreNum // 每个核心基础处理块数
tailBlockNum = totalOutputBlockNum % coreNum // 需要额外处理块的核数
smallCoreDataNum = (everyCoreOutputBlockNum * BLOCK_SIZE) / inputBytes // 小核处理元素数
bigCoreDataNum = ((everyCoreOutputBlockNum + 1) * BLOCK_SIZE) / inputBytes // 大核处理元素数
前tailBlockNum个核心处理bigCoreDataNum个输出元素，其余核心处理smallCoreDataNum个输出元素。  
核心数边界约束：若单块数据量（tileDataNum）≥输入总数据量（inputNum），强制核数=1，避免资源浪费；若核心数超过输入总块数（inputLengthAlgin32/BLOCK_SIZE），核数取输入总块数。
#### 3.2.1.3  数据分块和内存优化策略
充分使用UB空间的原则，兼顾Double Buffer机制和不同精度适配：  
需要考虑不同硬件的UB大小不同、开启double buffer（BUFFER_NUM=2）、不同数据类型（float32/float16）的内存占用，综合考虑单核内切分的大小。  
根据UB内存大小和数据类型，优化数据搬运和计算效率：  
1. 获取UB内存大小：ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize)  
2. 按数据类型分配UB分块数（保证精度要求）：
   - float32：UB_DATA_NUM_FLOAT=4U（精度1e-4）
   - float16：UB_DATA_NUM_FLOAT16=8U（精度1e-3）
3. 计算分块基础参数（兼容不同数据类型）：  
tileBlockNum = (ubSize / BLOCK_SIZE) / ubDataNumber / BUFFER_NUM // 考虑Double Buffer的单核块数
tileDataNum = (tileBlockNum * BLOCK_SIZE) / inputBytes // 单核单次处理元素数（inputBytes为数据类型字节数）
4. 计算32B对齐的输入总长度：
inputLengthAlgin32 = (((inputNum * inputBytes) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE
5. 计算单核分块数量：  
smallTileNum = (smallCoreDataNum * reduceNum) / tileDataNum // 小核分块数
finalSmallTileNum = (smallCoreDataNum * reduceNum % tileDataNum == 0) ? smallTileNum : smallTileNum + 1 // 小核最终分块数
bigTileNum = (bigCoreDataNum * reduceNum) / tileDataNum // 大核分块数
finalBigTileNum = (bigCoreDataNum * reduceNum % tileDataNum == 0) ? bigTileNum : bigTileNum + 1 // 大核最终分块数
对于每个核心，按照tileDataNum大小分块处理数据，每次搬运tileDataNum个元素，总共处理reduceNum个元素进行归约计算；若为动态形状（如axes非int32常量、维度为未知值），设置默认分块参数（inputNum/outputDataNum=-1，tileDataNum默认按float32计算）兜底。
#### 3.2.1.4  tilingkey规划策略
由于SigmoidCrossEntropyWithLogitsGradV2算子的计算模式相对固定，结合AscendC标准TilingKey生成规范，采用极简的标准化策略：  
tilingKey = GET_TPL_TILING_KEY(0) // 基于模板的标准化TilingKey，替代自定义拼接逻辑
同时需将BlockDim设置为实际使用的核心数（coreNum），保证核数分配正确。

数据检测：
仅支持float32/float16/bfloat16，若输入其他类型（如int64/double），直接返回不支持的错误日志并终止Tiling流程。  

### 3.2.2 kernel侧设计：
#### 3.2.2.1 Kernel侧实现描述
Kernel侧核心分为`Init`初始化阶段和`Process`计算阶段，其中`Process`阶段严格拆分为**数据搬入（CopyIn）、核心计算（Compute）、数据搬出（CopyOut）** 三个子阶段，整体逻辑与Sqrt标准算子对齐，且完全对齐TBE版数据类型约束（仅支持float16/float32/bfloat16），具体实现如下：  

##### 1. Init初始化阶段
- 核心目标：完成输入输出地址绑定、TilingData参数读取、Pipe/Queue 初始化、参数合法性校验；
- 关键操作：
  1. GET_TILING_DATA 获取 Host 侧参数；
  2. 初始化 inQueueFP16 用于存放输入；
  3. 初始化 calcQueueFP32 用于高精度计算（保证精度对齐 TBE）；
  4. 广播 Buffer：若广播模式为 Mode 2 (Vector)，需申请额外的 LocalTensor，大小与 Tile Size 一致，用于存放 Broadcast 指令扩展后的数据。

##### 2. Process计算阶段
循环逻辑：for (int32_t i = 0; i < tileNum; i++) { CopyIn(i) -> Compute(i) -> CopyOut(i) } 

###### （1）CopyIn数据搬入阶段
- 主输入：predict, target, dout 按 Tile 大小正常搬运。
- 广播输入 (pos_weight / weight)：
  1. Mode 0 (None): 随主输入 offset 和 size 正常搬运；
  2. Mode 1 (Scalar): 仅搬运 1 个元素到 UB；
  3. Mode 2 (Vector): 每次处理 Tile 时，将对应的向量数据搬运至 UB（或如果向量较小，在 Init 阶段一次性搬入常驻 UB）。

###### （2）Compute核心计算阶段
- 核心目标：执行 FP32 精度的梯度计算公式。
- 关键操作（分数据类型适配）：
  1. 精度转换：使用 Cast 将 FP16/BF16 输入转为 FP32：
  2. Sigmoid 计算：
     - 实现公式  σ(x) = 1 / (1 + e^(-x))；
     - Muls(-1.0) -> Exp -> Adds(1.0)；
     - 优化点：使用 Reciprocal 指令替代 TBE 中的 broadcast(1) + Div 组合，提高效率。
  3. 广播数据准备：
     - 若 pos_weight_bcast_mode == 2 (Vector)，调用 Broadcast 指令将搬入的短数据扩充填满整个 Tile Buffer。
  4. 梯度公式分支：
     - Branch A（Has PosWeight）：
       - 若 Mode 1 (Scalar): 使用 Muls, Adds (标量运算)；
       - 若 Mode 0/2 (Tensor): 使用 Mul, Add (向量运算)；
       - 公式：gradient = ((log_weight + 1 - target) * sigmoid(predict) - log_weight) * dout
     - Branch B（Default）:
       - 公式：gradient = (sigmoid(predict) - target) * dout
  5. 应用样本权重：逻辑同上，根据广播模式选择 Muls 或 Mul。
  6. Reduction Mean 处理：
     - 使用 Muls(res, res, tiling.globalScale)。此步骤替代了 TBE 中 get_cof_by_shape 的逻辑。
  7. 输出转换：使用 Cast 将 FP32 结果转回原始数据类型。

###### （3）CopyOut数据搬出阶段
- 关键操作：使用 DataCopy 将最终结果搬运至 gradientGm。

##### 3. 核函数调度与模板化适配
- 设计思路：为了复用代码逻辑并支持多种数据类型（float16, float32, bfloat16），Kernel 侧算子类采用 C++ 模板编程 (template`<typename T>`) 实现。Host 侧根据输入 Tensor 的实际数据类型，分发到具体的模板实例。
- 具体实现策略：
  1. 算子类模板定义：定义统一的算子入口类 KernelSigmoidGrad`<typename T>`。其中 T 代表输入/输出的数据类型，在 Compute 阶段，无论 T 是什么，都会统一 Cast 到 float (FP32) 进行高精度计算，最后再 Cast 回 T。
  2. 调度分发逻辑：在核函数入口（extern "C" `__global__ __aicore__` void）处，通过判断 TilingData 中传递的或者 GM 指针隐含的数据类型信息，使用 switch-case 或 if-else 分支进行模板实例化调用.
  3. 核心数 (BlockDim) 同步：核函数启动时，直接复用 Host 侧 Tiling 计算出的 BlockDim（即实际使用的核心数 tile_num 或 used_core_num），确保 Device 侧启动的 AI Core 数量与数据切分策略严格一致，避免多核空转或数据处理遗漏。
  4. 广播模式透传：广播模式（标量/向量广播）的逻辑控制不通过模板特化实现（以避免编译产物过大），而是通过 Host 侧 Tiling 计算出的 bcast_mode 标志位，在 Kernel 内部通过 if 分支动态选择执行路径（Muls vs Mul vs Broadcast）。

#### 3.2.2.2 AscendC实现流程图  
![exported_image (2).png](https://s3.bmp.ovh/imgs/2026/01/13/6569ca5f3bda0726.png 'exported_image (2).png')
#### 3.2.2.3 AscendC实现流程图与TBE流程图存在差异点和原因
1. Reduction 系数计算位置：
   - TBE：使用 Python 辅助函数 get_cof_by_shape 在编译期/构图期计算；
   - Ascend C：在 Host 侧 Tiling 函数 中计算 globalScale = 1.0 / N，通过 TilingData 传入 Kernel，Kernel 内仅执行一次标量乘法；
   - 原因：避免在 AI Core 上执行标量除法和循环计数，充分利用 Host 算力，符合 Ascend C 开发规范。
2. 除法实现方法：
   - TBE：构造全 1 Tensor (broadcast(const(1))) 然后调用 vdiv。
   - Ascend C：直接使用 Reciprocal (倒数) 指令。
   - 原因：Reciprocal 指令性能优于 Div，且无需浪费 UB 空间存储全 1 Tensor。

## 3.3支持硬件
| 支持的芯片版本 | 涉及勾选 |
|:----:|:----:|
香橙派OrangePi Alpro
Atlas 200I/500 A2 推理产品    
Atlas 800I/T A2   |√
## 3.4算子约束限制
- 广播限制：暂不支持涉及非对齐 Shape 的复杂广播（如 [3, 1] 广播到 [3, 4]），建议此类场景由框架层插入 Broadcast 算子。
- 精度约束：内部计算必须使用 float32 以保证精度对齐 TBE 版本。  
# 4特性交叉分析
无
# 5可维可测分析
## 5.1精度标准/性能标准
| 验收标准 | 描述(不涉及说明原因) | 标准来源 |  
|:----:|:----:|:----:|
精度标准|不低于TBE版本|TBE版本对标
性能标准|不低于TBE版本|TBE版本对标   
## 5.2兼容性分析
新算子，不涉及兼容性分析