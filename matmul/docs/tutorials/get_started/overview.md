总结文章

# 矩阵乘法matmul（标题TODO）

## 概述

矩阵乘法（Matrix Multiplication，MatMul）是线性代数中的核心运算。在过去的数十年中，矩阵乘法在图像处理、流体力学和航空航天等科学计算领域中扮演着至关重要的角色。随着近年来深度学习和大语言模型的兴起，矩阵乘法广泛应用于全连接层、卷积层和基于注意力机制的Transformer网络，并在当前热门的各类大模型中，作为关键基础算子，直接且深刻地影响模型推理时的精度性能，是当前各大AI加速算力提供厂商的重点优化对象。

本文面向Ascend C开发者，介绍矩阵乘法的基本计算过程和matmul当前在昇腾NPU计算架构中的实现与优化，帮助开发者快速上手ops-nn仓中matmul相关算子的开发与调测功能流程。



## 矩阵乘法基本计算过程

矩阵乘法的数学表达形式通常被定义为：
$$
C=A \times B + bias
$$
其中，$A$，$B$ 和 $C$ 分别是维度为 $(M, K)$, $(K, N)$ 和 $(M, N)$的矩阵。$bias$ 是维度为$(1, N)$或$(N)$的向量，对A*B结果矩阵的每一行，都采用该bias进行偏置。参与主要计算的$A$、$B$、$C$三个矩阵，在精度、存储格式、尺寸、连续性等多个维度上存在不同的实际应用需求，从而泛化出在计算和访存特征上各不相同的众多变种。为了充分优化算子性能，极致发挥硬件能力，当前各类加速器硬件一般采用统一的计算粒度，开发者将各种矩阵乘法运算高效映射至这一固定尺寸的硬件加速单元上，同时充分利用各级Cache的作用，提升命中率，保证硬件算力有效发挥。

## 昇腾910B平台介绍

TODO



## Host侧Tiling开发

host侧获取Tiling参数的关键步骤流程如下:

1. 创建Tiling对象：传入硬件平台信息创建PlatformAscendC对象，然后创建Tiling对象，硬件平台信息可以通过GetPlatformInfo获取。

    ```c++
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    matmul_tiling::MatmulApiTiling cubeTiling(ascendcPlatform);
    ```

2. 设置A、B、C、Bias的内存逻辑位置、格式和数据类型。

    ```c++
    cubeTiling.SetAType(AscendC::TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
    cubeTiling.SetBType(AscendC::TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
    cubeTiling.SetCType(AscendC::TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    cubeTiling.SetBiasType(AscendC::TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    ```

3. 设置矩阵shape信息。

    ```c++
    cubeTiling.SetShape(M, N, K);
    cubeTiling.SetOrgShape(M, N, K); // 设置原始完整的形状M、N、K
    ```

4. 设置可用空间大小信息：设置Matmul计算时可用的L1 Buffer/L0C Buffer/Unified Buffer空间大小，-1表示AI处理器对应Buffer的大小。

    ```c++
    cubeTiling.SetBufferSpace(-1, -1, -1);
    ```

5. 按需设置其他参数，比如设置bias参与计算。

    ```c++
    cubeTiling.EnableBias(true);
    ```

6. 调用GetTiling接口，获取Tiling信息。

    ```c++
    MatmulCustomTilingData tiling;
    if (cubeTiling.GetTiling(tiling.cubeTilingData) == -1){
        return ge::GRAPH_FAILED;
    }
    ```



| API                          | 功能描述                                                     |
| ---------------------------- | ------------------------------------------------------------ |
| SetAType、SetBType           | 设置A、B矩阵的位置、数据格式、数据类型、是否转置等信息       |
| SetCType、SetBiasType        | 设置C矩阵和bias的位置、数据格式、数据类型等信息              |
| SetShape                     | 设置MatMul单次计算的形状singleM、singleN、singleK，单位为元素个数 |
| SetOrgShape                  | 设置MatMul计算时的原始完整尺寸M、N、K，单位为元素个数        |
| SetBias                      | 设置Bias是否参与运算                                         |
| SetFixSplit                  | 设置固定的baseM、baseN、baseK，单位为元素个数                |
| SetBufferSpace               | 设置MatMul计算时可用的L1/L0C/UB空间大小，单位为字节          |
| SetTraverse                  | 设置遍历方式为M轴优先还是N轴优先                             |
| GetBaseM、GetBaseN、GetBaseK | 获取baseM、baseN、baseK值                                    |
| GetTiling                    | 获取Tiling参数                                               |





## Kernel侧核函数开发

Kernel侧使用Matmul API完成矩阵乘法运算的步骤如下: 

1. 创建Matmul对象。该步骤分为以下两种场景：

    1. 纯Cube模式（只有矩阵计算）场景下，建议在代码中定义ASCENDC_CUBE_ONLY宏，避免额外的性能开销。
    2. 默认为MIX模式（包含矩阵计算和矢量计算），该场景下通常不定义ASCENDC_CUBE_ONLY宏，如果在程序中使用了ASCENDC_CUBE_ONLY宏，则必须使用ASCEND_IS_AIC宏和ASCEND_IS_AIV宏将Cube计算和Vector计算隔离开。

    ```c++
    // 纯Cube模式（只有矩阵计算）场景下，需要设置该代码宏，并且必须在#include "lib/matmul_intf.h"之前设置
    #define ASCENDC_CUBE_ONLY
    #include "lib/matmul_intf.h"
    typedef AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, half> aType;
    typedef AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, half> bType;
    typedef AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float> cType;
    typedef AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float> biasType;
    AscendC::Matmul<aType, bType, cType, biasType> mm;
    ```

    创建对象时需要传入A、B、C、Bias的参数类型信息， 类型信息通过MatmulType来定义，包括：内存逻辑位置、数据格式、数据类型。

2. 初始化操作。

    ```c++
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tiling); // 初始化
    ```

3. 设置左矩阵A、右矩阵B、Bias。

    ```c++
    mm.SetTensorA(gm_a); // 设置左矩阵A
    mm.SetTensorB(gm_b); // 设置右矩阵B
    mm.SetBias(gm_bia);  // 设置Bias
    ```

4. 完成矩阵乘操作。该步骤可通过以下两种方式实现：
    1. 调用lterate完成单次迭代计算，叠加while循环完成单核全量数据的计算。其中，选择Iterate()方式，可以自行控制迭代次数，完成所需数据量的计算，方式比较灵活。

        ```c++
        while (mm.Iterate()) {
            mm.GetTensorC(gm_c);
        }
        ```

    2. 调用lterateAll，可完成单核上所有数据的计算，无需循环迭代，使用比较简单。

        ```c++
        mm.IterateAll(gm_c);
        ```

5. 结束矩阵乘操作。

    ```c++
    mm.End();
    ```

相关API说明

| API        | 功能描述                                                     |
| ---------- | ------------------------------------------------------------ |
| Init       | 初始化Matmul对象，传入tiling参数和tpipe对象                  |
| SetTensorA | 设置矩阵乘的左矩阵A                                          |
| SetTensorB | 设置矩阵乘的右矩阵B                                          |
| SetBias    | 设置矩阵乘的Bias                                             |
| Iterate    | 每调用一次Iterate，会计算出一片baseM*baseN的C矩阵            |
| IterateAll | 调用IterateAll，会计算出singleCoreM*singleCoreeN的C矩阵，迭代顺序可通过tiling参数iterateOrder调整 |
| End        | 一个matmul计算结束时需要调用一次End函数                      |
| SetTail    | 在不改变tiling的场景下，重新设置本地计算的singleM/singleN/singleK |
| GetTensorC | 配合Iterate使用，获取一块C矩阵片                             |



## 矩阵乘法优化策略



### L1划分



### L0划分



### pipeline



### 计算bound和访存bound



### MixNd2Nz

