# MatMul算子VCV场景性能优化实践与效果分析

## 引言

在算子性能优化和网络模型中，存在一种较为复杂的场景，即Cube计算的源数据来源于Vector计算的结果，同时Cube的计算结果还需要在Vector中进行处理，这类处理称为**VCV场景**（即Vector计算-Cube计算-Vector计算）。典型的VCV场景包括Matmul伪量化场景的MSD（Multi-Scale-Dequant）方案、Matmul伪量化场景的切K方案等。

本文**以Atlas A2 训练系列产品/Atlas A2 推理系列产品为例**，介绍如何在NPU上实现高性能VCV场景，一般需要关注以下几方面：

- **任务调度与多核并行**：实现访存友好的Cube和Vector核间流水调度。
- **Cube和Vector的核间负载均衡**：调整Cube、Vector的处理负载，达成总体最优。

## NPU架构基础知识

### 抽象硬件架构

AI Core是AI处理器的计算核心，AI处理器内部有多个AI Core。本章将介绍AI Core的并行计算架构抽象，如下图所示，该抽象架构屏蔽了不同硬件之间的差异。使用Ascend C编程时，基于抽象硬件架构可以简化硬件细节，显著降低开发门槛。如需了解更详细的硬件架构信息或原理，请参考下文[基本架构](#基本架构)。

**图 1**  抽象硬件架构 <a name="image1"></a>

![](figures/vcv_image1.png)

AI Core中包含**计算单元、存储单元、搬运单元**等核心组件。

- 计算单元包括了三种基础计算资源：Cube计算单元、Vector计算单元和Scalar计算单元。
- 存储单元包括内部存储和外部存储：
  - AI Core的内部存储，统称为Local Memory，对应的数据类型为LocalTensor。
  - AI Core能够访问的外部存储称之为Global Memory，对应的数据类型为GlobalTensor。

- DMA（Direct Memory Access）搬运单元：负责数据搬运，包括Global Memory和Local Memory之间的数据搬运，以及不同层级Local Memory之间的数据搬运。

AI Core内部核心组件及组件功能详细说明如下表。

<table><thead>
  <tr>
    <th>组件分类</th>
    <th>组件名称</th>
    <th>组件功能</th>
  </tr></thead>
<tbody>
  <tr>
    <td rowspan="3">计算单元</td>
    <td>Scalar</td>
    <td>执行地址计算、循环控制等标量计算工作，并把向量计算、矩阵计算、数据搬运、同步指令发射给对应单元执行。</td>
  </tr>
  <tr>
    <td>Vector</td>
    <td>负责执行向量运算。</td>
  </tr>
  <tr>
    <td>Cube</td>
    <td>负责执行矩阵运算。</td>
  </tr>
  <tr>
    <td>存储单元</td>
    <td>Local Memory</td>
    <td>AI Core的内部存储。</td>
  </tr>
  <tr>
    <td>搬运单元</td>
    <td>DMA（Direct Memory Access）</td>
    <td>负责数据搬运，包括Global Memory和Local Memory之间的数据搬运以及不同层级Local Memory之间的数据搬运。</td>
  </tr>
</tbody>
</table>

开发者在理解硬件架构的抽象时，需重点关注**异步指令流、同步信号流**、**计算数据流**三个过程：

- AI Core内部异步并行计算过程：Scalar计算单元读取指令序列，并将向量计算、矩阵计算、数据搬运指令发射给对应单元的指令队列，向量计算单元、矩阵计算单元、数据搬运单元异步的并行执行接收到的指令。该过程可参考[图1](#image1)中蓝色箭头所示的指令流。
  
- 不同指令间可能存在依赖关系，为保证不同指令队列间的指令按正确逻辑关系执行，Scalar计算单元也会给对应单元下发同步指令。各单元之间的同步过程可参考[图1](#image1)中绿色箭头所示的同步信号流。

- AI Core内部数据处理的基本过程：DMA搬入单元将数据从Global Memory搬运到Local Memory，Vector/Cube计算单元完成数据计算，并将计算结果写回Local Memory，DMA搬出单元将处理好的数据从Local Memory搬运回Global Memory。该过程可参考[图1](#image1)中红色箭头所示的数据流。

### 基本架构

以Atlas A2系列产品为例，硬件架构如下，本文只介绍关键模块，更多介绍请参考[《Ascend C算子开发》](https://hiascend.com/document/redirect/CannCommunityOpdevAscendC)中关于硬件实现相关的内容。

 ![](figures/vcv_image2.png)

- **计算单元**

    计算单元是AI Core中提供强大算力的核心单元，包含AIC和AIV两个独立的核，每个核有独立的Scalar，能独立加载代码段并执行。AIC与AIV的配比可以配置为1:1或1:2。此外，AIC包含FixPipe单元，支持随路格式转换和部分随路计算（如Bias累加、量化、激活等）。

- **存储单元**
  - GM（Global Memory）：外部数据存储区。
  - L2 Cache：Cube或Vector计算，外部输入数据缓存区。
  - L1 Buffer：矩阵计算，输入数据缓存区。
  - UB Buffer：Vector计算，向量输入/输出缓存区。
  - BT Buffer：存放矩阵计算中Bias数据，Cube随路Bias使用。
  - FB Buffer：存放量化、激活类参数，FixPipe随路计算使用。
  - L0A Buffer：Cube计算，A矩阵输入。
  - L0B Buffer：Cube计算，A矩阵输入。
  - L0C Buffer：Cube计算，C矩阵输出。

- **各存储单元推荐使用的数据排布格式**
  - L0A Buffer、L0B Buffer和L0C Buffer分别推荐采用以下分形格式（以Atlas A2 训练系列产品/Atlas A2 推理系列产品为例）：

    - L0A Buffer：FRACTAL\_ZZ
    - L0B Buffer：FRACTAL\_ZN
    - L0C Buffer：FRACTAL\_NZ

        ![](figures/vcv_image3.png)

        这些格式针对矩阵乘法等计算密集型任务进行优化，通过将矩阵划分成一些分形（Fractal Matrix），分形shape为16 x \(32B / sizeof\(AType\)\)，Cube计算一个cycle执行16 \* 16 \* 16个乘加运算，重排数据可以连续读取，硬件计算更加亲和，可显著提升计算效率。

  - L1 Buffer缓存推荐使用FRACTAL\_NZ格式。

        当L1 Buffer采用NZ格式时，数据搬运到L0A/L0B Buffer（需分别转换为ZZ和ZN格式）时，可降低格式转换开销。

  - Unified Buffer对数据格式没有要求。

## MatMul算子VCV场景编程实践

### 核间基础流水

本节以MatMul伪量化A16W4 PerGroup场景为例，介绍VCV场景的典型编程范式和常见的优化思路。

在A16W4伪量化场景中，MatMul的右矩阵（下文称为weight矩阵）为int4数据类型，左矩阵（下文称为A矩阵）为float16或bfloat16类型。weight矩阵存在一个对应的反量化参数（antiquant\_scale），该参数表示weight矩阵需要放大的倍数。在PerGroup场景中，weight矩阵在K轴方向按group size粒度分为若干个group，每个group都会设置相应反量化参数。如下图所示，相同颜色的weight矩阵和反量化参数执行乘法，乘法后的结果转换成float16或bfloat16类型，最终与A矩阵完成矩阵乘。

![](figures/vcv_image4.png)

在**Atlas A2 训练系列产品/Atlas A2 推理系列产品**NPU架构上，A16W4 PerGroup伪量化的经典反量化方案计算过程为：weight矩阵和antiquant\_scale乘法在Vector核上完成，然后搬出至HBM，最后与A矩阵在Cube核上完成矩阵乘。该方案需要将weight矩阵从HBM搬运至UB，转换成bfloat16数据类型后再搬运回HBM，最后再从HBM搬运至L1。整体瓶颈在于bfloat16的weight矩阵从UB搬运至HBM，再搬运回L1。因此该方案与非量化的A16W16 MatmMul计算相比，理论上不会存在性能收益，甚至大部分场景下搬运pattern不满足NPU亲和场景，导致性能负收益。

为解决这个问题，增量推理场景可以尝试使用MSD（Multi-Scale-Dequant）方案实现推理性能加速。该方案核心思路为：将A矩阵转换成 A\_B16 = x1 \* A1\_B4 + x2 \* A2\_B4 +  x1 \* A3\_B4，这样可以将A\_16和weight\_16的矩阵乘变换成\[A1\_B4; A2\_B4; A3\_B4\]和weight的矩阵乘，从而减少Vector反量化方案中频繁地进行weight矩阵搬运。虽然数学变换在求解x1、x2、x3和A\_B4会引入更多的计算复杂度，但是考虑decode场景下的数据特征，A矩阵往往比较小，因此算子整体计算复杂度会显著降低。

在一些典型场景中比较A16W16的非量化MatMul、A16W4 PerGroup量化Matmul-Vec反量化方案、A16W4 PerGroup量化Matmul-MSD方案的性能，可以得到下表（这里PerGroup量化采取对称量化方案，GroupSize取128）。

**表 1**  非量化、A16W16 PerGroup伪量化性能对比

|  m  |  k  |  n  |    A16W16(us)  |   A16W4-Vec反量化(us)  |  Vec反量化加速比   |  A16W4-MSD(us)|  MSD加速比   |
|-----|-----|-----|-----|-----|-----|-----|-----|
| 1 | 8192 | 12288 | 129 | 178 | 0.72 | 58 | 2.22 |
| 1 | 4096 | 8192 | 53 | 66  | 0.80    | 36     | 1.47   |
| 4    | 12288 | 8192  | 152   | 145     | 1.04    | 63     | 2.41  |
| 16   | 8192  | 24576 | 264  | 386 | 0.68 | 160  | 1.65   |

>**说明：** 加速比 =  A16W16性能 / A16W4性能

考虑泛化场景，在M轴较小的时候，MSD方案加速比平均能做到1.2+，在shape比较亲和时，加速比可以做到2+。

本文针对对称量化场景，对MSD计算过程做一些简单介绍。考虑第i个group的计算，包括如下过程：

1. 计算<sub>Amax</sub>

   ![](figures/vcv_formula1.png)

2. 计算tmp<sub>1</sub>

   ![](figures/vcv_formula2.png)

3. 计算A<sub>1</sub>

   ![](figures/vcv_formula3.png)

4. 计算tmp<sub>2</sub>

   ![](figures/vcv_formula4.png)

5. 计算A<sub>2</sub>

   ![](figures/vcv_formula5.png)

6. 计算tmp3

   ![](figures/vcv_formula6.png)

7. 计算A<sub>3</sub>

   ![](figures/vcv_formula7.png)

8. 构造矩阵A<sub>int</sub>

   ![](figures/vcv_formula8.png)

9. 计算C<sub>int</sub>

   ![](figures/vcv_formula9.png)

10. 计算C<sub>group</sub>

    ![](figures/vcv_formula10.png)

11. 计算C<sup>i</sup>

    ![](figures/vcv_formula11.png)

遍历完所有group后，C<sup>i</sup>为最终计算结果。

上述计算过程中，除了步骤9需要在Cube单元计算外，其余步骤均需要在Vector单元计算。假设步骤1\~步骤8为Vec1、步骤10\~步骤11为Vec2、步骤9为Cube，这就构成了Vec1-Cube-Vec2典型的VCV流程。

该场景的代码实现逻辑如下:

```python
for groupId in range(groupNum):
    if isAIV:
        Vec1
        SetAivToAic()
        WaitAicToAiv()
        Vec2;
    if isAIC:
        WaitAivToAic()
        Cube
        SetAicToAiv()
```

上述代码对应的流水可以表示如下：

![](figures/vcv_image5.png)

### 核间计算解耦流水

在VCV的基础流水中，可以明显看到Cube和Vector之间存在严重的数据依赖关系，导致Cube核与Vector核互相等待，存在大量空闲时间。通过分析上图流水，发现第二次计算的Vec1部分和第一次计算没有数据依赖关系，因此可以尝试将Vec1前置处理，实现计算解耦。对应的流水示意图如下：

![](figures/vcv_image6.png)

上述流程中Cube每次启动计算时, Vector也会同步计算下一次的Vec1和上一次的Vec2流程，实现CV无依赖的并行处理，可以更容易地达成Cube Bound或者Vector Bound。对应的代码实现逻辑如下：

```python
for groupId in range(groupNum):
    if isAIV:
        Vec1(groupId)
        SetAivToAic()
        if groupId > 1:
            WaitAicToAiv()
            Vec2(groupId - 1);
    if isAIC{
        WaitAivToAic()
        Cube(groupId)
        SetAicToAiv()
if isAIV:
    WaitAicToAiv()
    Vec2(groupId - 1);
```

根据不同的实际业务场景，综合考虑workspace占用和CV耗时的比例，在前置一次的基础上进一步增加Vec1前置次数比较容易实现。因此，本文对此不做过多讨论，仅讨论前置次数为1的场景。

### 核间计算前置流水

在MSD-PerGroup基础流水中，存在两个比较明显的问题：

- Vec1访存不友好，每次以GroupSize粒度进行MTE2搬运，当GroupSize<256时，无法实现Cache Line对齐。
- Vec1的计算需要启动所有核资源来处理M方向的所有数据，循环过程中存在高频的全核同步，这会带来较大的开销。

可以发现Vec1的计算相对NPU架构十分不友好，因此在VCV场景中还存在另一种思路，将计算不友好的流程完全前置，以少量的前置开销换取算子性能的整体正收益。

在本示例中，Vec1的计算结果被其他所有计算流程直接或间接依赖，且处理的数据量相对较少。因此，在实际计算过程中，可以将Vec1的计算过程整体前置，从Group的循环中单独抽离出来并暂存结果。这样既能减少全核同步次数1次，又能通过单次载入更多数据更好地发挥MTE2带宽，同时循环中的流水排布也会更容易处理。

经过上述方案的优化，流水排布如下：

![](figures/vcv_image7.png)

其对应代码实现逻辑如下：

```python
Vec1(All)
SyncAll()
for groupId in range(groupNum):
    if isAIV:
        WaitAicToAiv()
        Vec2(groupId);
    if isAIC{
        Cube(groupId)
        SetAicToAiv()
```
