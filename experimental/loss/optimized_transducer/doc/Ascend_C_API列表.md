# 第1章 Ascend C API列表

## 概述

Ascend C提供一组类库API，开发者使用标准C++语法和类库API进行编程。Ascend C编程类库API分为：

### Kernel API

用于实现算子核函数的API接口，包括：

- **基本数据结构**：kernel API中使用到的基本数据结构，比如GlobalTensor和LocalTensor
- **基础API**：实现对硬件能力的抽象，开放芯片的能力，保证完备性和兼容性。标注为ISASI（Instruction Set Architecture Special Interface，硬件体系结构相关的接口）类别的API，不能保证跨硬件版本兼容
- **高阶API**：实现一些常用的计算算法，用于提高编程开发效率，通常会调用多种基础API实现。高阶API包括数学库、Matmul、Softmax等API。高阶API可以保证兼容性

### Host API

- **高阶API配套的Tiling API**：kernel侧高阶API配套的Tiling API，方便开发者获取kernel计算时所需的Tiling参数
- **Ascend C算子原型注册与管理API**：用于Ascend C算子原型定义和注册的API
- **Tiling数据结构注册API**：用于Ascend C算子TilingData数据结构定义和注册的API
- **平台信息获取API**：在实现Host侧的Tiling函数时，可能需要获取一些硬件平台的信息，来支撑Tiling的计算，比如获取硬件平台的核数等信息

### 算子调测API

用于算子调测的API，包括孪生调试，性能调测等。

> **注意**：进行Ascend C算子Host侧编程时，需要使用基础数据结构和API，请参考基础数据结构与接口；完成算子开发后，需要使用Runtime API完成算子的调用，请参考"acl API（C&C++）"。

## 基础 API

### 标量计算 API

| 接口名                       | 功能描述          |
| ------------------------- | ------------- |
| ScalarGetCountOfValue     | 获取标量中值为指定值的位数 |
| ScalarCountLeadingZero    | 计算标量前导零的个数    |
| ScalarCast                | 标量类型转换        |
| CountBitsCntSameAsSignBit | 计算符号位相同的位数    |
| ScalarGetSFFValue         | 获取SFF值        |
| ToBfloat16                | 转换为Bfloat16格式 |
| ToFloat                   | 转换为Float格式    |

### 矢量计算 API

#### 基础算术

| 接口名        | 功能描述                                         |
| ---------- | -------------------------------------------- |
| Exp        | 按元素取指数                                       |
| Ln         | 按元素取自然对数                                     |
| Abs        | 按元素取绝对值                                      |
| Reciprocal | 按元素取倒数                                       |
| Sqrt       | 按元素做开方                                       |
| Rsqrt      | 按元素做开方后取倒数                                   |
| Not        | 按元素做按位取反                                     |
| Relu       | 按元素做线性整流Relu                                 |
| Add        | 按元素求和                                        |
| Sub        | 按元素求差                                        |
| Mul        | 按元素求积                                        |
| Div        | 按元素求商                                        |
| Max        | 按元素求最大值                                      |
| Min        | 按元素求最小值                                      |
| Adds       | 矢量内每个元素与标量求和                                 |
| Muls       | 矢量内每个元素与标量求积                                 |
| Maxs       | 源操作数矢量内每个元素与标量相比，如果比标量大，则取源操作数值，比标量的值小，则取标量值 |
| Mins       | 源操作数矢量内每个元素与标量相比，如果比标量大，则取标量值，比标量的值小，则取源操作数值 |
| LeakyRelu  | 按元素做带泄露线性整流Leaky ReLU                        |
| Axpy       | 源操作数中每个元素与标量求积后和目的操作数中的对应元素相加                |

#### 逻辑计算

| 接口名        | 功能描述              |
| ---------- | ----------------- |
| And        | 针对每对元素执行按位与运算     |
| Or         | 针对每对元素执行按位或运算     |
| ShiftLeft  | 对源操作数中的每个元素进行左移操作 |
| ShiftRight | 对源操作数中的每个元素进行右移操作 |

#### 复合计算

| 接口名             | 功能描述                                               |
| --------------- | -------------------------------------------------- |
| AddRelu         | 按元素求和，结果和0对比取较大值                                   |
| AddReluCast     | 按元素求和，结果和0对比取较大值，并进行精度转换                           |
| AddDeqRelu      | 依次计算按元素求和、结果进行deq量化后再进行relu计算                      |
| SubRelu         | 按元素求差，结果和0对比取较大值                                   |
| SubReluCast     | 按元素求差，结果和0对比取较大值，并进行精度转换                           |
| MulAddDst       | 按元素将src0Local和src1Local相乘并和dstLocal相加              |
| MulCast         | 按元素求积，并进行精度转换                                      |
| FusedMulAdd     | 按元素将src0Local和dstLocal相乘并加上src1Local               |
| FusedMulAddRelu | 按元素将src0Local和dstLocal相乘并加上src1Local，将结果和0作比较，取较大值 |

#### 比较指令

| 接口名               | 功能描述                           |
| ----------------- | ------------------------------ |
| Compare           | 逐元素比较两个tensor大小                |
| Compare（结果存放入寄存器） | 逐元素比较两个tensor大小，计算结果存放入寄存器中    |
| CompareScalar     | 逐元素比较一个tensor中的元素和另一个Scalar的大小 |

#### 选择指令

| 接口名        | 功能描述                                                         |
| ---------- | ------------------------------------------------------------ |
| Select     | 根据selMask的比特位值选取元素                                           |
| GatherMask | 以内置固定模式对应的二进制或者用户自定义输入的Tensor数值对应的二进制为gather mask，从源操作数中选取元素 |

#### 精度转换指令

| 接口名     | 功能描述                          |
| ------- | ----------------------------- |
| Cast    | 根据源操作数和目的操作数Tensor的数据类型进行精度转换 |
| CastDeq | 对输入做量化并进行精度转换                 |

#### 归约指令

| 接口名             | 功能描述                           |
| --------------- | ------------------------------ |
| ReduceMax       | 在所有的输入数据中找出最大值及最大值对应的索引位置      |
| ReduceMin       | 在所有的输入数据中找出最小值及最小值对应的索引位置      |
| ReduceSum       | 对所有的输入数据求和                     |
| WholeReduceMax  | 每个repeat内所有数据求最大值以及其索引index    |
| WholeReduceMin  | 每个repeat内所有数据求最小值以及其索引index    |
| WholeReduceSum  | 每个repeat内所有数据求和                |
| BlockReduceMax  | 对每个repeat内所有元素求最大值             |
| BlockReduceMin  | 对每个repeat内所有元素求最小值             |
| BlockReduceSum  | 对每个repeat内所有元素求和               |
| PairReduceSum   | 相邻两个（奇偶）元素求和                   |
| RepeatReduceSum | 每个repeat内所有数据求和（不支持mask逐bit模式） |

#### 数据转换

| 接口名            | 功能描述                                        |
| -------------- | ------------------------------------------- |
| Transpose      | 可实现16*16的二维矩阵数据块的转置和[N,C,H,W]与[N,H,W,C]互相转换 |
| TransDataTo5HD | 数据格式转换，一般用于将NCHW格式转换成NC1HWC0格式              |

#### 数据填充

| 接口名            | 功能描述                                        |
| -------------- | ------------------------------------------- |
| Duplicate      | 将一个变量或一个立即数，复制多次并填充到向量                      |
| Brcb           | 给定一个输入张量，每一次取输入张量中的8个数填充到结果张量的8个datablock中去 |
| CreateVecIndex | 以firstValue为起始值创建向量索引                       |

#### 数据分散/数据收集

| 接口名    | 功能描述                                    |
| ------ | --------------------------------------- |
| Gather | 给定输入的张量和一个地址偏移张量，根据偏移地址将输入张量按元素收集到结果张量中 |

#### 掩码操作

| 接口名           | 功能描述               |
| ------------- | ------------------ |
| SetMaskCount  | 设置mask模式为Counter模式 |
| SetMaskNorm   | 设置mask模式为Normal模式  |
| SetVectorMask | 用于在矢量计算时设置mask     |
| ResetMask     | 恢复mask的值为默认值（全1）   |

#### 量化设置

| 接口名         | 功能描述            |
| ----------- | --------------- |
| SetDeqScale | 设置DEQSCALE寄存器的值 |

### 数据搬运 API

| 接口名                   | 功能描述                        |
| --------------------- | --------------------------- |
| DataCopy              | 普通数据搬运、增强数据搬运、切片数据搬运、随路格式转换 |
| DataCopyPad           | 提供数据非对齐搬运的功能                |
| SetPadValue           | 设置DataCopyPad接口填充的数值        |
| Copy                  | 数据拷贝                        |
| LoadData              | 包括Load2D和Load3D数据加载功能       |
| LoadDataWithTranspose | 实现带转置的2D格式数据从A1/B1到A2/B2的加载 |
| LoadDataWithSparse    | 稀疏数据加载                      |
| LoadUnzipIndex        | 加载GM上的压缩索引表到内部寄存器           |
| LoadDataUnzip         | 解压缩数据加载                     |
| SetAippFunctions      | 设置图片预处理（AIPP）相关参数           |
| LoadImageToLocal      | 将图像数据从GM搬运到A1/B1，可完成图像预处理操作 |

### 内存管理与同步控制 API

#### TPipe

| 接口名         | 功能描述                 |
| ----------- | -------------------- |
| TPipe       | 用来管理全局内存等资源的框架       |
| GetTPipePtr | 获取框架当前管理全局内存的TPipe指针 |

#### TBufPool

| 接口名      | 功能描述                                  |
| -------- | ------------------------------------- |
| TBufPool | 可以手动管理或复用Unified Buffer/L1 Buffer物理内存 |

#### TQue

| 接口名  | 功能描述                  |
| ---- | --------------------- |
| TQue | 提供入队出队等接口，通过队列完成任务间同步 |

#### TQueBind

| 接口名      | 功能描述                               |
| -------- | ---------------------------------- |
| TQueBind | 绑定源逻辑位置和目的逻辑位置，确定内存分配的位置、插入对应的同步事件 |

#### TBuf

| 接口名  | 功能描述        |
| ---- | ----------- |
| TBuf | 管理临时变量占用的内存 |

#### SPM Buffer

| 接口名            | 功能描述                     |
| -------------- | ------------------------ |
| InitSpmBuffer  | 初始化SPM Buffer            |
| WriteSpmBuffer | 将需要溢出暂存的数据拷贝到SPM Buffer中 |
| ReadSpmBuffer  | 从SPM Buffer读回到local数据中   |

#### Workspace

| 接口名                | 功能描述               |
| ------------------ | ------------------ |
| GetUserWorkspace   | 获取用户使用的workspace指针 |
| SetSysWorkSpace    | 设置系统workspace的指针   |
| GetSysWorkSpacePtr | 获取系统workspace指针    |

#### 同步控制

| 接口名                           | 功能描述                                              |
| ----------------------------- | ------------------------------------------------- |
| TQueSync                      | 提供同步控制接口                                          |
| IBSet                         | 设置某一个核的标志位，与IBWait成对出现                            |
| IBWait                        | 核之间的同步等待指令，等待某一个核操作完成                             |
| SyncAll                       | 多核同步（硬同步和软同步）                                     |
| InitDetermineComputeWorkspace | 初始化GM共享内存的值                                       |
| WaitPreBlock                  | 通过读GM地址中的值，确认是否需要继续等待                             |
| NotifyNextBlock               | 通过写GM地址，通知下一个核当前核的操作已完成                           |
| SetNextTaskStart              | 在SuperKernel的子Kernel中调用，调用后的指令可以和后续其他的子Kernel实现并行 |
| WaitPreTaskEnd                | 在SuperKernel的子Kernel中调用，调用前的指令可以和前序其他的子Kernel实现并行 |

### ISASI接口列表

| 接口名                    | 功能描述                                                  |
| ---------------------- | ----------------------------------------------------- |
| ProposalConcat         | 将连续元素合入Region Proposal内对应位置                           |
| ProposalExtract        | 与ProposalConcat功能相反，从Region Proposals内将相应位置的单个元素抽取后重排 |
| RpSort16               | 根据Region Proposals中的score域对其进行排序                      |
| MrgSort4               | 将已经排好序的最多4条region proposals队列，排列并合并成1条队列              |
| Sort32                 | 排序函数，一次迭代可以完成32个数的排序                                  |
| MrgSort                | 将已经排好序的最多4条队列，合并排列成1条队列                               |
| GetMrgSortResult       | 获取MrgSort或MrgSort4已经处理过的队列里的Region Proposal个数         |
| Gatherb                | 给定一个输入的张量和一个地址偏移张量，根据偏移地址将输入张量收集到结果张量中                |
| Scatter                | 给定一个连续的输入张量和一个目的地址偏移张量，根据偏移地址生成新的结果张量后将输入张量分散到结果张量中   |
| Mmad                   | 完成矩阵乘加操作                                              |
| MmadWithSparse         | 完成矩阵乘加操作，传入的左矩阵A为稀疏矩阵                                 |
| SetHF32Mode            | 设置MMAD的HF32模式                                         |
| SetHF32TransMode       | 设置MMAD的HF32取整模式                                       |
| SetMMLayoutTransform   | 设置MMAD的M/N方向                                          |
| Conv2D                 | 计算给定输入张量和权重张量的2-D卷积                                   |
| Gemm                   | 根据输入的切分规则，将给定的两个输入张量做矩阵乘                              |
| SetFixPipeConfig       | DataCopy过程中进行随路量化时，设置量化流程中tensor量化参数                  |
| SetFixpipeNz2ndFlag    | DataCopy过程中进行随路格式转换（NZ2ND）时，设置NZ2ND相关配置               |
| SetFixpipePreQuantFlag | DataCopy过程中进行随路量化时，设置量化流程中scalar量化参数                  |
| SetFixPipeClipRelu     | DataCopy过程中进行随路量化后，设置ClipRelu操作的最大值                   |
| SetFixPipeAddr         | DataCopy过程中进行随路量化后，设置element-wise操作时LocalTensor的地址    |
| InitConstValue         | 初始化LocalTensor（TPosition为A1/A2/B1/B2）为某一个具体的数值        |
| CheckLocalMemoryIA     | 监视设定范围内的UB读写行为                                        |

### 原子操作接口

| 接口名                  | 功能描述                                        |
| -------------------- | ------------------------------------------- |
| SetAtomicMax         | 原子操作函数，设置后续从VECOUT传输到GM的数据是否执行原子比较，将最大值写入GM |
| SetAtomicMin         | 原子操作函数，设置后续从VECOUT传输到GM的数据是否执行原子比较，将最小值写入GM |
| SetStoreAtomicConfig | 设置原子操作使能位与原子操作类型                            |
| GetStoreAtomicConfig | 获取原子操作使能位与原子操作类型的值                          |

### 资源管理

| 接口名                | 功能描述                                                          |
| ------------------ | ------------------------------------------------------------- |
| CubeResGroupHandle | 用于在分离架构中通过软同步控制AIC和AIV之间进行通讯，实现AI Core计算资源分组                  |
| GroupBarrier       | 当同一个CubeResGroupHandle中的两个AIV任务之间存在依赖关系时，可以使用GroupBarrier控制同步 |
| KfcWorkspace       | 通信空间描述符，管理不同CubeResGroupHandle的消息通信区划分                        |

## 高阶 API

### 数学库 API

| 接口名   | 功能描述       |
| ----- | ---------- |
| Tanh  | 双曲正切函数     |
| Asin  | 反正弦函数      |
| Sin   | 正弦函数       |
| Acos  | 反余弦函数      |
| Cos   | 余弦函数       |
| Atan  | 反正切函数      |
| Atan2 | 两个参数的反正切函数 |
| Sinh  | 双曲正弦函数     |
| Cosh  | 双曲余弦函数     |
| Asinh | 反双曲正弦函数    |
| Acosh | 反双曲余弦函数    |
| Atanh | 反双曲正切函数    |

### 激活函数 API

| 接口名              | 功能描述                                  |
| ---------------- | ------------------------------------- |
| FasterGeluV2     | 实现FastGeluV2版本的一种激活函数                 |
| GeGLU            | 采用GeLU作为激活函数的GLU变体                    |
| Gelu             | GELU激活函数                              |
| LogSoftMax       | 对输入tensor做LogSoftmax计算                |
| ReGlu            | 一种GLU变体，使用Relu作为激活函数                  |
| Sigmoid          | 按元素做逻辑回归Sigmoid                       |
| Silu             | 按元素做Silu运算                            |
| SimpleSoftMax    | 使用计算好的sum和max数据对输入tensor做softmax计算    |
| SoftMax          | 对输入tensor按行做Softmax计算                 |
| SoftmaxFlash     | SoftMax增强版本                           |
| SoftmaxFlashV2   | SoftmaxFlash增强版本，对应FlashAttention-2算法 |
| SoftmaxFlashV3   | SoftmaxFlash增强版本，对应Softmax PASA算法     |
| SoftmaxGrad      | 对输入tensor做grad反向计算的一种方法               |
| SoftmaxGradFront | 对输入tensor做grad反向计算的一种方法               |
| SwiGLU           | 采用Swish作为激活函数的GLU变体                   |
| Swish            | 神经网络中的Swish激活函数                       |

### Matmul API

| 接口名             | 功能描述    |
| --------------- | ------- |
| Matmul          | 矩阵乘法    |
| MultiCoreMatmul | 多核矩阵乘法  |
| BatchMatmul     | 批处理矩阵乘法 |

### 归约操作 API

| 接口名       | 功能描述   |
| --------- | ------ |
| ReduceMax | 归约求最大值 |
| ReduceMin | 归约求最小值 |
| ReduceSum | 归约求和   |

### 排序 API

| 接口名  | 功能描述 |
| ---- | ---- |
| Sort | 排序函数 |

### 数据填充 API

| 接口名              | 功能描述   |
| ---------------- | ------ |
| ArithProgression | 生成等差数列 |

### 数据过滤 API

| 接口名    | 功能描述 |
| ------ | ---- |
| Filter | 数据过滤 |

### 比较选择 API

| 接口名           | 功能描述 |
| ------------- | ---- |
| CompareSelect | 比较选择 |

### 变形 API

| 接口名     | 功能描述 |
| ------- | ---- |
| Reshape | 数据变形 |

### 索引操作 API

| 接口名     | 功能描述 |
| ------- | ---- |
| Gather  | 索引收集 |
| Scatter | 索引分散 |

### Hccl API

| 接口名               | 功能描述   |
| ----------------- | ------ |
| HcclAllReduce     | 全归约操作  |
| HcclReduceScatter | 归约分散操作 |
| HcclAllGather     | 全收集操作  |

### 工具类 API

| 接口名   | 功能描述  |
| ----- | ----- |
| Utils | 工具类函数 |

### 卷积 API

| 接口名          | 功能描述   |
| ------------ | ------ |
| Conv2D       | 2D卷积   |
| Conv3D       | 3D卷积   |
| ConvBackprop | 卷积反向传播 |

### C++标准库 API

| 接口名 | 功能描述       |
| --- | ---------- |
| Std | C++标准库相关接口 |

## Host API

### 原型注册与管理

| 接口名            | 功能描述                                    |
| -------------- | --------------------------------------- |
| OP_ADD         | 注册算子的原型定义                               |
| OpDef          | 用于算子原型定义                                |
| OpParamDef     | 用于算子参数定义                                |
| OpAttrDef      | 用于算子属性定义                                |
| OpAICoreDef    | 用于定义AI处理器上相关实现信息，并关联Tiling实现、Shape推导等函数 |
| OpAICoreConfig | 用于配置AI Core配置信息                         |
| OpMC2Def       | 用于在host侧配置通算融合算子的通信域名称                  |

### Tiling数据结构注册

| 接口名            | 功能描述                                        |
| -------------- | ------------------------------------------- |
| TilingData结构定义 | 定义一个TilingData的类，添加所需的成员变量                  |
| TilingData结构注册 | 注册定义的TilingData结构体并和自定义算子绑定                 |
| ContextBuilder | 提供一系列的API接口，支持手动构造TilingContext类来验证Tiling函数 |

### 模板参数定义

| 接口名                    | 功能描述                         |
| ---------------------- | ---------------------------- |
| GET_TPL_TILING_KEY     | Tiling模板编程时，自动生成TilingKey    |
| ASCENDC_TPL_SEL_PARAM  | Tiling模板编程时，自动生成并配置TilingKey |
| DEVICE_IMPL_OP_PTILING | 在Tiling下沉场景中，生成Tiling下沉的注册类  |

### 平台信息获取

| 接口名                    | 功能描述                            |
| ---------------------- | ------------------------------- |
| PlatformAscendC        | 提供获取硬件平台信息的功能                   |
| PlatformAscendCManager | 基于Kernel Launch算子工程，提供获取平台信息的功能 |

### 框架能力接口

| 接口名    | 功能描述                             |
| ------ | -------------------------------- |
| 框架能力接口 | 为方便API形式直调算子，提供单算子API执行依赖的底层框架接口 |

### 基础核函数接口

| 接口名     | 功能描述                               |
| ------- | ---------------------------------- |
| 基础核函数接口 | 为方便API形式直调算子，提供实现aclnn前缀接口的基础核函数接口 |

## 算子调测 API

| 接口名                 | 功能描述         |
| ------------------- | ------------ |
| DumpTensor          | 打印Tensor数据   |
| printf              | 打印调试信息       |
| assert              | 断言           |
| DumpAccChkPoint     | 打印检查点数据      |
| Trap                | 陷阱指令         |
| PrintTimeStamp      | 打印时间戳        |
| GmAlloc             | 全局内存分配       |
| ICPU_RUN_KF         | CPU运行内核函数    |
| ICPU_SET_TILING_KEY | 设置Tiling Key |
| GmFree              | 全局内存释放       |
| SetKernelMode       | 设置Kernel模式   |
| TRACE_START         | 性能仿真起始位置打点   |
| TRACE_STOP          | 性能仿真终止位置打点   |
| MetricsProfStart    | 设置性能数据采集信号启动 |
| MetricsProfStop     | 设置性能数据采集信号停止 |
