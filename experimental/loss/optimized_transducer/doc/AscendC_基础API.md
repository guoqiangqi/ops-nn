# 第4章 基础API

## 概述

基础API实现对硬件能力的抽象，开放芯片的能力，保证完备性和兼容性。标注为ISASI（Instruction Set Architecture Special Interface，硬件体系结构相关的接口）类别的API，不能保证跨硬件版本兼容。

## 4.1 标量计算

### 4.1.1 ScalarGetCountOfValue

**功能说明**：获取一个uint64_t类型数字的二进制中0或者1的个数。

**函数原型**：

```cpp
template <int countValue>  
__aicore__ inline int64_t ScalarGetCountOfValue(uint64_t valueIn)
```

**参数说明**：

- `countValue`：模板参数，0或1，表示统计0的个数还是1的个数
- `valueIn`：被统计的二进制数字

**返回值**：valueIn中0或者1的个数

### 4.1.2 ScalarCountLeadingZero

**功能说明**：计算一个uint64_t类型数字前导0的个数。

**函数原型**：

```cpp
__aicore__ inline int64_t ScalarCountLeadingZero(uint64_t valueIn)
```

### 4.1.3 ScalarCast

**功能说明**：对标量的数据类型进行转换。

**函数原型**：

```cpp
template <typename T, typename U, RoundMode roundMode> 
__aicore__ inline U ScalarCast(T valueIn)
```

## 4.2 矢量计算

### 4.2.1 基础算术

#### Exp

**功能说明**：按元素取指数。

#### Ln

**功能说明**：按元素取自然对数。

#### Abs

**功能说明**：按元素取绝对值。

#### Reciprocal

**功能说明**：按元素取倒数。

#### Sqrt

**功能说明**：按元素做开方。

#### Rsqrt

**功能说明**：按元素做开方后取倒数。

#### Add

**功能说明**：按元素求和。

#### Sub

**功能说明**：按元素求差。

#### Mul

**功能说明**：按元素求积。

#### Div

**功能说明**：按元素求商。

#### Max

**功能说明**：按元素求最大值。

#### Min

**功能说明**：按元素求最小值。

#### Adds

**功能说明**：矢量内每个元素与标量求和。

#### Muls

**功能说明**：矢量内每个元素与标量求积。

#### LeakyRelu

**功能说明**：按元素做带泄露线性整流Leaky ReLU。

#### Axpy

**功能说明**：源操作数中每个元素与标量求积后和目的操作数中的对应元素相加。

### 4.2.2 逻辑计算

#### And

**功能说明**：针对每对元素执行按位与运算。

#### Or

**功能说明**：针对每对元素执行按位或运算。

#### ShiftLeft

**功能说明**：对源操作数中的每个元素进行左移操作。

#### ShiftRight

**功能说明**：对源操作数中的每个元素进行右移操作。

### 4.2.3 复合计算

#### AddRelu

**功能说明**：按元素求和，结果和0对比取较大值。

#### AddReluCast

**功能说明**：按元素求和，结果和0对比取较大值，并进行精度转换。

#### FusedMulAdd

**功能说明**：按元素将src0Local和dstLocal相乘并加上src1Local。

#### FusedMulAddRelu

**功能说明**：按元素将src0Local和dstLocal相乘并加上src1Local，将结果和0作比较，取较大值。

### 4.2.4 比较指令

#### Compare

**功能说明**：逐元素比较两个tensor大小。

#### CompareScalar

**功能说明**：逐元素比较一个tensor中的元素和另一个Scalar的大小。

### 4.2.5 选择指令

#### Select

**功能说明**：根据selMask的比特位值选取元素。

#### GatherMask

**功能说明**：以内置固定模式对应的二进制或者用户自定义输入的Tensor数值对应的二进制为gather mask，从源操作数中选取元素。

### 4.2.6 精度转换指令

#### Cast

**功能说明**：根据源操作数和目的操作数Tensor的数据类型进行精度转换。

#### CastDeq

**功能说明**：对输入做量化并进行精度转换。

### 4.2.7 归约指令

#### ReduceMax

**功能说明**：在所有的输入数据中找出最大值及最大值对应的索引位置。

#### ReduceMin

**功能说明**：在所有的输入数据中找出最小值及最小值对应的索引位置。

#### ReduceSum

**功能说明**：对所有的输入数据求和。

#### WholeReduceMax

**功能说明**：每个repeat内所有数据求最大值以及其索引index。

#### WholeReduceSum

**功能说明**：每个repeat内所有数据求和。

#### BlockReduceSum

**功能说明**：对每个repeat内所有元素求和。

### 4.2.8 数据转换

#### Transpose

**功能说明**：可实现16*16的二维矩阵数据块的转置和[N,C,H,W]与[N,H,W,C]互相转换。

#### TransDataTo5HD

**功能说明**：数据格式转换，一般用于将NCHW格式转换成NC1HWC0格式。

### 4.2.9 数据填充

#### Duplicate

**功能说明**：将一个变量或一个立即数，复制多次并填充到向量。

#### CreateVecIndex

**功能说明**：以firstValue为起始值创建向量索引。

### 4.2.10 数据分散/数据收集

#### Gather

**功能说明**：给定输入的张量和一个地址偏移张量，根据偏移地址将输入张量按元素收集到结果张量中。

### 4.2.11 掩码操作

#### SetMaskCount

**功能说明**：设置mask模式为Counter模式。

#### SetMaskNorm

**功能说明**：设置mask模式为Normal模式。

#### SetVectorMask

**功能说明**：用于在矢量计算时设置mask。

#### ResetMask

**功能说明**：恢复mask的值为默认值（全1）。

### 4.2.12 量化设置

#### SetDeqScale

**功能说明**：设置DEQSCALE寄存器的值。

## 4.3 数据搬运

### 4.3.1 DataCopy

**功能说明**：数据搬运接口，支持普通数据搬运、增强数据搬运、切片数据搬运、随路格式转换。

**函数原型**：

```cpp
template <typename DstT, typename SrcT>
__aicore__ inline void DataCopy(const LocalTensor<DstT>& dstLocal, const LocalTensor<SrcT>& srcLocal, uint32_t blockCount)
```

### 4.3.2 LoadData

**功能说明**：包括Load2D和Load3D数据加载功能。

### 4.3.3 LoadDataWithTranspose

**功能说明**：实现带转置的2D格式数据从A1/B1到A2/B2的加载。

### 4.3.4 LoadImageToLocal

**功能说明**：将图像数据从GM搬运到A1/B1，搬运过程中可以完成图像预处理操作。

## 4.4 内存管理与同步控制

### 4.4.1 TPipe

**功能说明**：用来管理全局内存等资源的框架。

**主要接口**：

- `Init()`：初始化
- `Destroy()`：销毁
- `InitBuffer()`：初始化缓冲区
- `Reset()`：重置

### 4.4.2 GetTPipePtr

**功能说明**：获取框架当前管理全局内存的TPipe指针。

### 4.4.3 TBufPool

**功能说明**：可以手动管理或复用Unified Buffer/L1 Buffer物理内存。

### 4.4.4 TQue

**功能说明**：提供入队出队等接口，通过队列完成任务间同步。

**主要接口**：

- `AllocTensor()`：分配Tensor
- `FreeTensor()`：释放Tensor
- `EnQue()`：入队
- `DeQue()`：出队

### 4.4.5 TQueBind

**功能说明**：绑定源逻辑位置和目的逻辑位置，确定内存分配的位置、插入对应的同步事件。

### 4.4.6 TBuf

**功能说明**：管理临时变量占用的内存。

### 4.4.7 同步控制接口

#### IBSet

**功能说明**：设置某一个核的标志位，与IBWait成对出现。

#### IBWait

**功能说明**：核之间的同步等待指令，等待某一个核操作完成。

#### SyncAll

**功能说明**：多核同步（硬同步和软同步）。

#### WaitPreBlock

**功能说明**：通过读GM地址中的值，确认是否需要继续等待。

#### NotifyNextBlock

**功能说明**：通过写GM地址，通知下一个核当前核的操作已完成。

## 4.5 Kernel Tiling

### 4.5.1 GET_TILING_DATA

**功能说明**：获取Tiling数据。

### 4.5.2 GET_TILING_DATA_WITH_STRUCT

**功能说明**：获取带结构的Tiling数据。

### 4.5.3 REGISTER_TILING_DEFAULT

**功能说明**：注册默认Tiling。

### 4.5.4 REGISTER_TILING_FOR_TILINGKEY

**功能说明**：为指定的TilingKey注册Tiling。

## 约束说明

- 操作数地址偏移对齐要求请参见第2章通用约束
- 使用Ascend C数据计算和数据搬运接口时，目的操作数和源操作数地址偏移对齐要求需要保持一致
- 如果Ascend C指令接口中已说明操作数起始地址对齐要求，则以具体指令中的说明为准
