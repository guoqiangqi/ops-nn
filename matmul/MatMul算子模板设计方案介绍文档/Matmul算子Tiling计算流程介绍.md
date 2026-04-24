# MatMul算子Tiling计算流程介绍

面对不同网络应用中的Matmul算子，在大多数情况下，NPU Local Memory的存储无法完整容纳其输入和输出尺寸数据，需要逐次搬运一部分输入进行计算再搬出，随后搬运下一部分输入进行计算，直至得到完整的最终结果。将大矩阵分为小块数据再将其分配到加速器单元上供计算和cache读取的过程，被称为**Tiling**。本文将**以Atlas A2 训练系列产品/Atlas A2 推理系列产品为例**，介绍Matmul算子的Tiling计算流程。

静态shape场景下的Tiling过程，由于输入的大小都是已知的，每次搬运多少数据、总共需要搬运多少次均可以在编译时直接计算出来。但是在动态Shape场景下，输入的Shape是未知的，无法直接计算出来每次搬运的块大小，以及总共循环多少次。所以需要通过很多的循环次数变量，搬运大小变量来保存这些数据。在运行时，确定具体的输入shape大小后，才能计算确定数据切分算法的相关参数，包括单次搬运的块大小、共计搬运多少次等参数，将其传递给Kernel，这一过程被称为**Tiling实现**。Tiling的设计，为充分利用昇腾芯片的加速器单元和各级存储层次，减少带宽瓶颈具有重要意义。

Tiling实现即为根据算子shape等信息来确定切分算法相关参数的过程，这里的算子shape等信息可以理解为是Tiling实现的输入，切分算法相关参数可以理解为是Tiling实现的输出。算子的输入、输出以及属性信息作为Tiling实现的输入，经过Tiling计算后，获取TilingData数据结构、blockDim变量、用于选择不同的kernel实现分支的TilingKey、算子workspace的大小等参数，作为Tiling实现的输出。

## 单核Tiling接口

单核的Matmul tiling会将用户设置的singleM、singleN、singleK切分为多份baseM、baseN、baseK供MatmulAPI计算。

Matmu API在取矩阵数据和写数据时，需要感知到原始矩阵的内存排布，所以需要设置OrgShape，但实际参与Matmul计算的shape可以是原始shape中的一部分，所以需要设置singleM,singleN, singleK。

在单核的情况下，single,singleN,singleK会透传给singleCoreM、singleCoreN、singleCoreK。

在融合算子的开发中，可能会占用一部分L1、LOC、UB的空间做其他业务需求，于是留给Matmul的空间需要相应减少，使用SetBufferSpace可以限制Matmul tiling切分的大小。

## 多核Tiling接口

多核的tiling切分中，Matmultiling会根据用户设置的可用核数，将singleM、singleN、singleK切分为多份singleCoreM、singleCoreN、singleCoreK，再将每一份singleCoreM、singleCoreN、singleCoreK切分为多份baseM、baseN、baseK。

用户可以根据业务需要，限制部分singleCore shape的部分维度的大小，比如使用SetSingleShape限制singleCoreM的大小，如不设置或设置singleCoreN为-1，则singleCoreN会默认取值为singleN的大小

## Tiling实现基本流程

Tiling实现开发的流程图如下。

<img src="https://raw.gitcode.com/user-images/assets/7665709/6a4a41a5-b4c1-49b5-9078-2e8e84613b0d/8d20c6a4-436a-48a7-a24b-71d4ee1aa03b.jpg" alt="Tiling流程图.jpg" style="zoom: 50%;" />

下面介绍matmul类算子的通用Tiling流程，其中部分流程以mat_mul_v3算子为例。

1. 首先完成算子TilingData的设计定义。目前，Matmul类算子常用的TilingData已有统一封装，包含了Tiling基本参数、L2cache切分参数、运行时参数等信息，可参考 [matmul/mat_mul_v3/op_kernel/mat_mul_v3_tiling_data.h](https://gitcode.com/cann/ops-nn/blob/master/matmul/mat_mul_v3/op_kernel/mat_mul_v3_tiling_data.h) 。

2. 注册算子TilingFunc，该步需要定义实现matmul算子的tiling实现入口函数，包含`XXXTilingFunc`和`TilingPrepareForXXX`两个函数，由定义宏IMPL_OP_OPTILING进行注册。

    ```c++
    // matmul/mat_mul_v3/op_host/op_tiling/mat_mul_v3_tiling.cpp
    IMPL_OP_OPTILING(MatMulV3)
        .Tiling(MatmulV3TilingFunc)
        .TilingParse<MatmulV3CompileInfo>(TilingPrepareForMatmulV3)
        .GenSimplifiedKey(GenSimplifiedKey);
    ```

3. 实现算子Tiling函数。目前，Matmul类算子统一使用执行Tiling流程的TilingBaseClass基类实现整个Tiling流程，其提供DoTiling入口函数，通过补充该入口函数中调用的各个执行函数完成算子Tiling的自定义实现。Tiling流程大致可分为**获取平台和算子参数信息**、**检查Tiling是否支持**、**实现Tiling通路算法**、**设置TilingKey**、**设置Workspace大小**和**Tiling后处理**等几个步骤。DoTiling入口函数可参考[common/inc/op_host/tiling_base.h](https://gitcode.com/cann/ops-nn/blob/master/common/inc/op_host/tiling_base.h)，mat_mul_v3算子base模板的tiling实现可参考[matmul/mat_mul_v3/op_host/op_tiling/matmul_v3_base_tiling.cpp](https://gitcode.com/cann/ops-nn/blob/master/matmul/mat_mul_v3/op_host/op_tiling/matmul_v3_base_tiling.cpp)。



## Tiling Key

Tiling Key是一个算子内为了区分不同的实现而将kernel代码进行区分的方法，该方法类似于C++的Template模板参数机制，可减少不必要的cache未命中耗时，有助于优化单次调用kernel的性能。Tiling Key标识不同的kernel实现分支，与kernel一一对应，由host侧设置选择。

### mat_mul_v3

对于**Atlas A2 训练系列产品/Atlas A2 推理系列产品**，当前mat_mul_v3支持的算子模板与Tiling Key对应关系如下：

![image.png](https://raw.gitcode.com/user-images/assets/7665709/f35d2670-3e8b-4cb8-8b08-5d5a01b36204/image.png 'image.png')

| 模板参数      | 宏名称                                  | 取值 |
| ------------- | --------------------------------------- | ---- |
| LoadMode      | MAT_MUL_V3_BASE_FULLLOAD                | 0    |
|               | MAT_MUL_V3_AL1_FULLLOAD                 | 1    |
|               | MAT_MUL_V3_BL1_FULLLOAD                 | 2    |
| SplitCoreMode | MAT_MUL_V3_BASE_SPLIT_K                 | 0    |
|               | MAT_MUL_V3_SINGLE_CORE_SPLIT_K          | 2    |
|               | MAT_MUL_V3_DETERMINISTIC_SPLIT_K        | 3    |
|               | MAT_MUL_V3_MULTI_CORE_SPLIT_K           | 4    |
|               | MAT_MUL_V3_SINGLE_CORE_NKM_SPLIT_K      | 5    |
|               | MAT_MUL_V3_SINGLE_CORE_SPLIT_K_GM_TO_L1 | 6    |
| FixOpti       | MAT_MUL_V3_BASE_FIXOPTI                 | 0    |
|               | MAT_MUL_V3_BASE_ENABLE_ALIGNOUT         | 1    |
|               | MAT_MUL_V3_VEC_NZ2ND_UNALIGNOUT         | 2    |
| MixNd2Nz      | MAT_MUL_V3_MIXND2NZ_TRUE                | 0    |
|               | MAT_MUL_V3_MIXND2NZ_FALSE               | 1    |
|               | MAT_MUL_V3_MIXND2NZ_TRUE_PARALLEL       | 2    |
| SpecialOpt    | MAT_MUL_V3_K_NOT_SHIFT                  | 0    |
|               | MAT_MUL_V3_K_SHIFT                      | 1    |
| FP32ADDMM     | FP32_ADDMM_DISABLE                      | 0    |
|               | FP32_ADDMM_ENABLE                       | 1    |



## Tiling Data

Tiling Data中包含了切分算法的相关参数，如数据维度、每次搬运的块大小、总共循环多少次等信息，以C++结构体的方式定义、访问和修改。以下列出了matmul计算过程中的关键Tiling参数、数据类型及其含义说明，完整的Tiling data信息可参阅[Tiling结构体说明文档](https://developer.huawei.com/consumer/cn/doc/hiai-References/cannkit-tcubetiling-structure-0000002123077278)。

| 参数名称                              | 数据类型 | 说明                                                         |
| ------------------------------------- | -------- | ------------------------------------------------------------ |
| usedCoreNum                           | int      | 使用的AI Core核数，请根据实际情况设置，取值范围为：[1, 硬件平台最大核数] |
| M, N, K                               | int      | A、B、C矩阵原始输入的大小维度                                |
| singleCoreM, singleCoreN, singleCoreK | int      | A、B、C矩阵单核内维度。多核处理时不对K进行切分，有singleCoreK = K、singleCoreM <= M、singleCoreN <= N |
| baseM, baseN, baseK                   | int      | A、B、C矩阵参与一次矩阵乘指令的维度，需要按分形对齐并满足以下约束：baseM * baseN * sizeof(Output_dtype) <= L0C_size、baseM * baseK * sizeof(Input_dtype) <= L0A_size、baseK * baseN * sizeof(Input_dtype) <= L0B_size |
| depthA1, depthB1                      | int      | A、B矩阵片全载A2/B2的份数，depthA1为baseM * baseK的整数倍，depthB1为baseN * baseK的整数倍，取值大于0 |
| stepM, stepN                          | int      | stepM表示左矩阵在A1中缓存的bufferM方向上baseM的倍数，stepN表示右矩阵在B1中缓存的bufferN方向上baseN的倍数，取值大于0 |
| iterateOrder                          | int      | 一次Iterate会计算出[baseM, baseN]大小的C矩阵分片，Iterate完成后，Matmul会自动偏移下一次Iterate输出的C矩阵位置，iterateOrder表示自动偏移的顺序：0表示先往M轴方向偏移再往N轴方向偏移、1表示先往N轴方向偏移再往M轴方向偏移 |

