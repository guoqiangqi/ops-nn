# MatMul算子高效计算策略综述


矩阵乘法（Matrix Multiplication，MatMul）是线性代数中的核心运算。在过去的数十年中，矩阵乘法在图像处理、流体力学和航空航天等科学计算领域中扮演着至关重要的角色。随着近年来深度学习和大语言模型的兴起，矩阵乘法广泛应用于全连接层、卷积层和基于注意力机制的Transformer网络，并在当前热门的各类大模型中，作为关键基础算子，直接且深刻地影响模型推理时的精度性能，是当前各大AI加速算力提供厂商的重点优化对象。

本文面向Ascend C开发者，**以Atlas A2 训练系列产品/Atlas A2 推理系列产品为例**，介绍矩阵乘法的基本计算过程和matmul当前在昇腾NPU计算架构中的实现与优化，帮助开发者快速上手ops-nn仓中matmul相关算子的开发与调测功能流程。

## Matmul基本计算流程

矩阵乘法的数学表达形式通常被定义为：
$$
C=A\times B+bias
$$
其中，A，B 和 C 分别是维度为 (M, K), (K, N) 和 (M, N)的矩阵。bias 是维度为(1, N)或(N)的向量，对A*B结果矩阵的每一行，都采用该bias进行偏置。参与主要计算的A、B、C三个矩阵，在精度、存储格式、尺寸、连续性等多个维度上存在不同的实际应用需求，从而泛化出在计算和访存特征上各不相同的众多变种。为了充分优化算子性能，极致发挥硬件能力，当前各类加速器硬件一般采用统一的计算粒度，开发者将各种矩阵乘法运算高效映射至这一固定尺寸的硬件加速单元上，同时充分利用各级Cache的作用，提升命中率，保证硬件算力有效发挥。

Matmul算子的调优与昇腾NPU硬件架构紧密相关，了解NPU中AI Core的计算及存储架构能够帮助开发者更好地理解算子实现，相关硬件架构知识，可参阅[CANN社区文档资料](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html)。

一次矩阵计算完整的数据流是，MTE2将输入数据从GM传入L1（一般会经过L2），MTE1进一步将数据从L1传入L0 A/B，Cube进行计算，结果在L0C累加，多次循环得到最后的结果通过Fixpipe再传回GM。在昇腾NPU计算架构中，进行矩阵乘法Matmul运算的基本流程如下伪代码所示，其包含了对硬件并行、Cache架构的考虑。其中的嵌套循环，由浅至深共可分为L2 cache划分、多核并行、核内并行、mmad指令四个执行维度。

```c++
for (uint64_t mTileIndex = 0; mTileIndex < mTileCntL2; mTileIndex++) { // L2 cache划分策略 - m
    for (uint64_t nTileIndex = 0; nTileIndex < nTileCntL2; nTileIndex++) { // L2 cache划分策略 - n
        Single Core Level Loop // 分核，每个核内
            Basic Block Level Loop // 对每个核分配基本块，每个基本块内
                for (uint64_t k_idx = 0; k_idx < k_loop; k_idx++) { // gm输入数据搬入l1
                    gm_to_l1();
                    for (uint64_t k_part_idx = 0; k_part_idx < k_part_loop; k_part_idx++) { // l1输入数据搬入l0，执行mmad
                        l1_to_l0_a();
                        l1_to_l0_b();
                        mmad();
                    }
                }
                l0c_to_gm();        // l0输出结果写回gm
    }
}
```

在Matmul算子优化中，缓存分块策略由多层次的关键参数具体确定。

- **singleCoreM**、**singleCoreN**、**singleCoreK**：规定单核处理的矩阵块大小，以元素为单位。在多核场景下，原始矩阵沿M轴、N轴和K轴切分到各核（singleCoreM <= M；singleCoreN <= N），K轴通常不切分（singleCoreK=K）。
- **baseM**、**baseN**、**baseK**：单核内，执行一次矩阵乘指令的shape大小，以元素为单位。在singleCoreM、singleCoreN、singleCoreK得到单核计算量后，考虑数据量过大、算子无法一次完整计算的情况，需要对其进行更加细致的切分。每次指令计算，取一个[baseM，baseK] * [baseK，baseN] 的基本块实际执行，输出 [baseM, baseN] 的部分结果，随后沿K方向来计算下一个矩阵块，当K方向所有矩阵块都计算完，再沿M或者N方向继续读取计算。该层级的参数直接影响计算粒度与L0缓存利用率，同时需满足l0硬件容量约束。
- **depthA1**、**depthB1**：L1中全载基本块的份数，depthA1为全载baseM * baseK的份数，depthB1为全载baseN * baseK的份数。
- **stepM**、**stepN**、**stepKa**，**stepKb**：stepM为左矩阵缓存的buffer M方向上baseM的倍数、stepN为右矩阵缓存的buffer N方向上baseN的倍数、stepKa为左矩阵缓存的buffer Ka方向上baseK的倍数、stepKb为右矩阵缓存的buffer Kb方向上baseK的倍数。由于一次性可以读取多行多列到内存中，那么当内存中的值都计算完后，沿M/N方向上进行移动来取下一块时就需要跳跃取，否则会导致内存重复读取和计算。stepM、stepN、stepKa，stepKb用于控制各维度上进行跳跃取值的步长值。

## 并行度

单个CUBE核的内存容量在大部分计算场景下不足以容纳矩阵乘法的输入数据，因此必须进行数据切分，以提升计算时的并行度。第一是进行多核间的切分，首先将数据分块搬至不同CUBE核上并行执行计算，同时在单个核内，还可通过优化流水排布等核内优化技术，提升pipeline并行度。

### 多核并行

SPMD（Single-Program Multiple-Data）是一种常用的并行计算的方法，即“一份代码，多处执行，处理的数据不同”，是提高计算速度的有效手段。具体到Ascend C编程模型中的应用，是将需要处理的数据拆分并同时在多个计算核心上运行，从而获取更高的性能。多个AI Core共享相同的指令代码，每个核上的运行实例唯一的区别是coreId不同，每个核通过不同的coreId来识别自己的身份。

AI Core是昇腾AI处理器的计算核心，昇腾AI处理器内部有多个AI Core（例如Atlas 800 A2硬件平台，包含24个AI Core）。为了提高算子的执行效率，充分利用硬件平台的计算资源，通常需要在算子中实现多核并行计算，即对输入矩阵数据进行切分，并将不同的数据块分配到不同的核上处理。

在Ascend C编程模型中，可通过SetBlockDim接口设置整个算子计算所用核数blockDim。下图中，设置整个算子计算所用核数BlockDim为5，则每块经过L2切分后的数据由5个AI Core并行完成计算，每个核处理4个基本块的数据。为了充分利用硬件资源，一般将BlockDim设置为硬件平台的核数，根据核数进行数据切分。

![image_894184668463917.png](https://raw.gitcode.com/user-images/assets/7665709/e7fa4afc-1a2e-4ff1-a1a5-be9773838732/image_894184668463917.png 'image_894184668463917.png')

对于左矩阵，沿着M轴进行切分，切分成多份的singleCoreM，单核上处理SingleCoreM * K大小的数据。

对于右矩阵，沿着N轴进行切分，切分成多份的singleCoreN，单核上处理K * SingleCoreN大小的数据。

在结果矩阵上，SingleCoreM * K大小的A矩阵和K * SingleCoreN大小的B矩阵相乘得到SingleCoreM * SingleCoreN大小的C矩阵，即为单核上输出的C矩阵大小。

对于M轴、N轴较小，但K轴维度较大的案例，单纯沿M/N维度使能多核并行策略切分基本块时，会导致负载不均衡，计算并行度和AI Core资源利用率不高。此时，可以增加多核间沿K轴的切分，从而将切分后的矩阵分配到更多核上并行处理，并在最后使能vector单元完成对中间结果的保序累加。多核切K能有效利用多核资源，尤其在K方向较大的场景下，通过并行化减少单核计算压力。由于需要利用vector单元进行累加，多核切K方案的头尾开销可能较重，因此在K轴不够大的场景下，应当少启动一些核，减少头尾开销，达到单算子耗时最优。有关多核切K的详细介绍，可参考mmv3多核切K模板。

### 核内并行

完成多核并行后，每个核将被分配到特定数目的基本块，执行mmad运算。这里采用的基本块方案是当前业界的一种通行做法。大多数情况下，核内并行的存储无法完整的容纳输入与输出，需要每次搬运一部分输入进行计算然后搬出，再搬运下一部分输入进行计算，直到得到完整的最终结果，也就是需要做核内的输入切分。基本块切分参数的选择，将影响搬运数据的效率。

算子搬运的总数据量为搬运的左矩阵和右矩阵数据量之和。根据矩阵乘法的算法，搬运左矩阵的次数为N / baseN，搬运右矩阵的次数为M / baseM，即搬运总数据量为：

$$
totalCnt = (N/baseN) \times M \times K + (M/baseM) \times K \times N
$$


基本块的选择原则为计算访存比最大，即在Cube计算量最大的情况下，访存的数据量最小。

### pipeline并行

在matmul基本计算流程中，pipeline并行也是一个常用的优化角度。算子计算中存在多次搬入搬出的场景，为充分利用硬件资源，实现多流水并行，因此可以引入double buffer技术。由于NPU架构中，MTE搬运单元与Cube、Vector计算单元之间独立可并行，可将数据搬运与计算并行执行以隐藏数据搬运时间并降低计算指令的等待时间，最终提高计算单元的利用效率，达成算子效率提升。double buffer通过将输入数据分成大小相等的两块，充分利用AI Core的硬件资源，实现数据搬入、计算、数据搬出的并行执行方式，实现计算与搬运的流水掩盖，从而在大部分情况下获得性能收益。

![image_313440410358303.png](https://raw.gitcode.com/user-images/assets/7665709/7030ece6-ae8d-4fe0-aa0c-447cf4d5edfe/image_313440410358303.png 'image_313440410358303.png')

设置matmul计算时的tiling参数depthA1 = 2 * stepKa 和 depthB1 = 2 * stepKb，可使能double buffer特性。开关double buffer的性能数据如下，测试用例数据为M=5120, N=5120, K=5120, 数据类型为fp16。
可以看到，开启double buffer后，MTE2和CUBE的流水并行利用率均有较大提升，总体计算耗时相对缩减约45.17%。

|               | 关闭Double Buffer | 开启Double Buffer |
| ------------- | ----------------- | ----------------- |
| 计算耗时 (us) | 1486.98           | 815.36            |
| MTE2利用率    | 52.03%            | 95.56%            |
| CUBE利用率    | 53.02%            | 93.64%            |
| FIXPIPE利用率 | 11.10%            | 11.93%            |

下图是开关l1 double buffer前后的使用msprof性能仿真工具获得的算子性能流水对比图。开启double buffer后，CUBE计算与MTE2计算的并行度也可见到提升。

![1000041510.png](https://raw.gitcode.com/user-images/assets/7665709/f69ee0c5-80e0-4bc2-b413-1ba440a2bf5d/1000041510.png '1000041510.png')

多数情况下，采用double buffer能有效提升Cube的利用率，缩减算子执行时间。然而，double buffer机制缓解Cube闲置问题，并不代表它总能带来整体的性能提升。例如：
- 当数据搬运时间较短，而Cube计算时间显著较长时，由于数据搬运在整个计算过程中的时间占比较低，double buffer机制带来的性能收益会偏小。
- 当原始数据较小且Cube可一次性完成所有数据量的计算时，强行使用double buffer会降低Cube计算资源的利用率，最终效果可能适得其反。

因此，double buffer的使用需综合考虑Cube算力、数据量大小、搬运与计算时间占比等多种因素。根据经验，l0开启double buffer后，可能导致重复搬入l0的次数增加，反而使得整体性能降低，在实际优化过程中，需要关注double buffer可能的负面影响。

## bound

在进行算子优化过程中，需要定位分析当前的计算瓶颈点，从而进行下一步优化。可按照昇腾NPU的硬件架构流水线，将算子瓶颈分为几种常见情况：cube bound、mte2 bound、fixpipe bound。
- cube bound：cube单元内的耗时主要由矩阵计算的实际计算性能决定，由于cube单元通常以最高的效率执行计算，当该流水线出现瓶颈时，通常意味着算子没有更多的优化空间了。
- mte2 bound：mte2单元负责存储单元与计算单元间的数据搬运，出现瓶颈问题时，通常与重复搬运现象及其他的搬运效率问题有关，是 matmul 算子最常见的瓶颈场景。对于matmul算子，M/N维度的大小、算子基本块划分方案都会影响数据计算时的重复搬运次数。此外，mte2数据搬运时，nd2nz转换带来的开销，非对齐shape的效率劣化也是导致形成mte2 bound的可能原因。
- fixpipe bound：fixpipe负责将cube计算出的结果从l0c上搬出，由于多次cube计算之间是沿着矩阵乘K轴累加的，一次矩阵乘的搬出会对应很多次矩阵乘运算。l0开启double buffer，可能会对fixpipe产生负面影响。此外，在K极小的情况下，fixpipe也可能形成bound，这时候往往是和cube之间的复合bound，即总和约等于100%，优化空间通常不大。

有一系列优化trick可以用于缓解上述的bound场景，场景的技术包括：mixnd2nz、A/B全载、Fixpipe boost。

### mixnd2nz

在matmul计算流程中，为了提升计算效率，通常需要在将数据搬运至L1的过程中，对其数据格式进行由nd格式至nz格式的转换，采用mte2的随路nd2nz API功能实现。但当内轴数据出现非256B对齐时，随路nd2nz指令的带宽利用率很低，算子性能很差，形成mte2 bound；此外，ND2NZ的搬运指令，参数srcDValue是uint16类型，最大值65535。当K>65535时，只能通过取ndNum= 1，在m方向循环调用搬运指令，降低了读取带宽；此外，nd2nz的随路转换也占用了一部分数据带宽。为了优化mte2效率，可选择将nd2nz放在vector核上预处理执行，使得matmul变成一个mix算子，主要通过MoveAlign指令一行行做搬运对齐，然后通过vcopy重排成NZ格式，可提升带宽利用率，提升算子性能。MixND2NZ 的核心是“单次预处理，全流程复用”：在算子启动时，通过 Vector 单元的指令，一次性完成全量数据的 nd2nz 格式转换与对齐，后续 Cube 计算过程中，MTE2 只需搬运纯数据，无需再执行随路转换，消除转换带来的持续开销。即使单次 Vector 转换的开销略高于单次 MTE2 随路转换，但在 K 方向多次循环的矩阵乘法场景中，一次性开销会被海量的循环次数摊薄，总开销远低于重复的随路转换，最终实现总耗时的大幅降低。

1、减少MTE2的ND2NZ的转换以及fixpipe的随路NZ2ND转换，从而减少MTE2及fixpipe的耗时。

2、充分利用vector。FAG融合算子中，vector的占比相对较少，并且可以被matmul掩盖，因此，适当用vector换matmul的耗时，是比较显著的优化。

mixnd2nz优化方案适用于mte2 bound特别严重的case，compute占比低。

### fixpipe boost

与mixnd2nz的优化思路类似，fixpipe boost的目的是优化将l0结果通过fixpipe搬回gm时的访存效率。fixpipe输出遇内轴非256B对齐时，走随路nz2nd指令带宽利用率低，可采用类似mixnd2nz的优化方案，用vector核做mixnz2nd来提升fixpipe效率和带宽利用率。

fixpipe boost 的核心逻辑是：关闭 fixpipe 的随路 nz2nd 转换，先将 nz 格式的结果从 l0c 回写到 gm，再通过 Vector 单元一次性完成全量数据的 nz2nd 格式转换，用 Vector 的一次性预处理开销，替代 Fixpipe 的持续转换开销，大幅提升回写带宽利用率。

### A/B 全载

当MatMul算子左、右矩阵输入存在一路输入较小，而另一路输入较大的场景时，可使能左、右矩阵全载模板。核心逻辑是：将尺寸较小的矩阵一次性全量加载到 L1 缓存中常驻，后续计算全程复用，减少小size输入的重复数据搬运开销。

全载性能收益点如下：
- 不分核全载时，aL1驻留L1，减少重复载入，主要适用于增量场景。
- aL1提前载入，不依赖MM API初始化，一定程度上减少软件头开销。
- aL1全载不需要经过L2，可使能disableCache，降低数据搬运Latency。

### L2 cache切分

为了计算得到(M, N)的结果矩阵，每次需要将GM中对应区域的矩阵输入数据逐次搬运至L2 cache、L1 buffer、L0A/L0B buffer用于Cube单元的计算，输出结果到L0C buffer中，再将结果通过Fixpipe搬回L1 buffer/L2 cache完成计算。在进行数据搬运时，matmul实现每个计算baseM * K * baseN的数据量，以基本块为单位，每次搬入baseM * K和K * baseN的输入数据，写回baseM * baseN的结果数据，依次计算所有基本块。可以预见的是，当M * N非常大时，baseM * baseN的分块计算会超出L2 cache的大小限制，访存数据可能无法命中L2 cache，造成低带宽效率。针对这一问题的解决方案，可继续对m*n的矩阵乘法进行分块，使能L2 cache切分策略，提升算子访存性能。

![image_913436087081107.png](https://raw.gitcode.com/user-images/assets/7665709/d299d15a-b1d4-487d-a241-c81f72dc8979/image_913436087081107.png 'image_913436087081107.png')

如图所示，在M方向切分3份数据，在N方向上切分2份数据，则整体分成6次计算完成，每次的计算量为[M/3, K]*[K, N/2]=[M/3, N/2]，每块数据仍然采用基本块方法完成计算。

对M、N维度进行多核切分，每个核一次计算baseM * K和K* baseN两个矩阵的乘积，得到大小为baseM * baseN的输出矩阵分块。这种情况下，共切分出 (M/baseM)*(N/baseN) 个分块，单核与总体的读取写出量和并行度如下：

|        | 单核                                  | 总体                                         |
| ------ | ------------------------------------- | -------------------------------------------- |
| 读取量 | $(baseM+baseN)\times K$               | $(1/baseN+1/baseM)\times M \times N\times K$ |
| 计算量 | $2\times baseM \times K \times baseN$ | $2\times M \times N \times K$                |
| 写出量 | $baseM\times baseN$                   | $M\times N$                                  |
| 并行度 | $(M/baseM)\times (N/baseN)$           | $(M/baseM)\times (N/baseN)$                  |

有关L2 cache切分的详细介绍，可参考mmv3 base模板。

### 单核切K

单核切K将传统的(m, n, k)的循环顺序转变为(m, k, n)的循环遍历顺序，从而将矩阵A的搬运提取到无关轴n外部，减少矩阵A的重复搬运。对比基础模板的数据搬运量(k * n * m)/baseM + (m * n * k)/baseN，单核切K模板可以显著降低输入输出的搬运量，但会增加输出的数据量 m * n * k/384 * dtype_size。

通过将搬入置换成搬出，并尽量减少至少的搬出，从而达到提升性能的目的。有关单核切K的详细介绍，可参考mmv3 单核切K模板。

## 总结

矩阵乘法作为 AI 计算的核心基石，其优化的核心始终围绕“高效”概念，通过精细化的数据流编排，让昇腾 NPU 的每一个硬件单元都能满负荷、无等待地运行，尽可能缓解流水线瓶颈情况。

本文基于昇腾 NPU 平台，首先介绍了matmul的基本计算流程和并行度概念，并将 MatMul 算子的性能瓶颈划分为 Cube Bound、MTE2 Bound、Fixpipe Bound 三大类，给出当前针对每一类瓶颈的一系列优化技术。开发者可通过学习本文，掌握matmul计算基本的概念、调优方向手段，进一步提升算子的泛化性、性能等关键指标。