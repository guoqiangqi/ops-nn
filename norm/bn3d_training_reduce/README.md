# BN3DTrainingReduce

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     √    |
|  <term>Atlas 推理系列产品</term>    |     √    |
|  <term>Atlas 训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：BN3DTrainingReduce是三维Batch Normalization（批归一化）训练前向的reduce（规约）阶段算子，与BN3DTrainingUpdate配对使用。对输入`x`的每个有效逻辑通道，在批次轴N与全部空间轴（5D NCDHW的D、H、W；4D NCHW的H、W）上分别求和与求平方和，输出统计量`sum`（Σx）与`square_sum`（Σx²），仅保留通道轴C。规约跨N进行、只保留C，区别于[INTrainingReduceV2](../in_training_reduce_v2/README.md)仅沿空间轴规约、保留N与C。输出为原始和，不做1/R缩放，均值与方差由下游`BN3DTrainingUpdate`阶段计算。
- 计算公式（以5D NCDHW为例）：

  $$
  sum_{c} = \sum_{n=0}^{N-1} \sum_{d=0}^{D-1} \sum_{h=0}^{H-1} \sum_{w=0}^{W-1} x_{(n,c,d,h,w)}
  $$

  $$
  squareSum_{c} = \sum_{n=0}^{N-1} \sum_{d=0}^{D-1} \sum_{h=0}^{H-1} \sum_{w=0}^{W-1} x_{(n,c,d,h,w)}^2
  $$

  其中$x$为输入特征图，$sum$、$squareSum$为per-C的统计量。`square_sum`是逐元素平方后求和，不是$(\sum x)^2$。FLOAT16、BFLOAT16输入先逐元素提升为FLOAT32，再执行平方与累加。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td><ul><li>支持空Tensor，仅支持通道轴为0，不支持N轴与空间规约轴为0：NCDHW/NCHW的C轴为0，或NDC1HWC0的C1轴、C0轴为0时，两个输出均为空Tensor且不执行规约；通道轴不为0时，N轴与全部空间规约轴的大小必须大于0，否则报错。</li><li>表示需要规约的输入特征图，对应公式中的`x`。</li><li>跨N轴与全部空间轴规约，仅C轴保留。</li><li>各数据格式支持的shape维度数不同，且不允许跨格式回退，详见<a href="#格式与shape支持矩阵">格式与shape支持矩阵</a>。</li></ul></td>
      <td>FLOAT16、FLOAT32、BFLOAT16</td>
      <td>NCDHW/NCHW/NDC1HWC0</td>
    </tr>
    <tr>
      <td>sum</td>
      <td>输出</td>
      <td><ul><li>输入`x`的通道轴为0时为空Tensor。</li><li>表示对x求和的结果，对应公式中的`sum`。</li><li>数据类型固定为FLOAT32，与输入x的dtype无关。</li><li>数据格式与输入x保持一致。</li><li>输入为NCDHW、NCHW时，逻辑shape为[C]。</li><li>输入为NDC1HWC0时，shape为[1, 1, C1, 1, 1, C0]。</li></ul></td>
      <td>FLOAT32</td>
      <td>NCDHW/NCHW/NDC1HWC0</td>
    </tr>
    <tr>
      <td>square_sum</td>
      <td>输出</td>
      <td><ul><li>输入`x`的通道轴为0时为空Tensor。</li><li>表示对x求平方和的结果，对应公式中的`squareSum`。</li><li>数据类型、shape、数据格式与输出sum保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>NCDHW/NCHW/NDC1HWC0</td>
    </tr>
  </tbody></table>

- <term>Atlas 训练系列产品</term>：`x`的数据类型支持FLOAT16、FLOAT32，不支持BFLOAT16；数据格式支持NDC1HWC0、NCHW。
- <term>Atlas 推理系列产品</term>：`x`的数据类型支持FLOAT16、FLOAT32，不支持BFLOAT16；数据格式支持NDC1HWC0、NCDHW。
- <term>Atlas 200I/500 A2 推理产品</term>：`x`的数据类型支持FLOAT16、FLOAT32，不支持BFLOAT16；数据格式仅支持NDC1HWC0。

### 格式与shape支持矩阵

输入`x`的通道轴位置与规约轴由原始格式（origin format）唯一确定，每种原始格式支持的shape维度数不同。维度数不满足下表要求时直接报错，不会回退到其他格式的解释方式，也不会按shape数值推测通道轴位置。

| 原始格式 | 输入shape维度数 | 输入shape | 通道轴 | 规约轴 | 输出shape |
| :--- | :---: | :--- | :--- | :--- | :--- |
| NCDHW | 2~5 | [N, C, ...] | 第2维 | 除第2维外的全部轴 | [C] |
| NDHWC | 仅5 | [N, D, H, W, C] | 第5维 | N、D、H、W | [C] |
| NDC1HWC0 | 仅6 | [N, D, C1, H, W, C0] | C1、C0 | N、D、H、W | [1, 1, C1, 1, 1, C0] |

- 原始格式仅支持上表三种，不支持ND与NCHW。原始格式为NCHW时不会按4维channel-first语义处理，而是直接报错。
- NDHWC仅作为原始格式参与语义推导，需由框架转换为下表其他运行时数据排布后执行，本算子不支持直接以NDHWC排布的数据进入计算。

原始格式决定语义（通道轴在哪、规约哪些轴），运行时数据排布（storage format）决定物理执行路径。本算子注册3种运行时数据排布 × 3种输入dtype共9组实现：

| 运行时数据排布 | 输入shape维度数 | 归一化后的规约模型（R1 × A × R0） | 每通道输出标量数 |
| :--- | :---: | :--- | :---: |
| NCDHW | 2~5 | R1=N、A=C、R0=后续全部轴之积 | 1 |
| NCHW | 仅4 | R1=N、A=C、R0=H*W | 1 |
| NDC1HWC0 | 仅6 | R1=N\*D、A=C1、R0=H\*W\*C0 | C0 |

- 三种排布共用同一套`R1-A-R0`归一化与同一份数据搬运实现，GM下标均为`r1*(A*R0) + a*R0 + r0`；差别仅在收尾：channel-first每通道横向归约成1个标量，NDC1HWC0按C0折叠成C0个标量。
- NCHW运行时数据排布对应原始格式NCDHW且维度数为4的场景，通道轴仍固定为第2维，规约语义不变。
- NDC1HWC0由本算子直接执行，不依赖框架插入TransData转换为channel-first。

## 约束说明

- 产品支持情况表按整个CANN包的可得性给出。本仓（ops-nn）只交付<term>Ascend 950PR/Ascend 950DT</term>的实现，表中其余产品由CANN包内既有实现提供。
- 本算子不提供aclnn接口，仅支持图模式调用。
- 输出`sum`、`square_sum`的数据类型恒为FLOAT32，与输入`x`的dtype无关；FLOAT16、BFLOAT16输入全程提升FLOAT32计算与累加。
- 输出为原始和（Σx、Σx²），不做1/R缩放；均值与方差由下游`BN3DTrainingUpdate`计算。
- 原始格式仅支持NCDHW、NDHWC、NDC1HWC0，且各自支持的shape维度数不同，详见[格式与shape支持矩阵](#格式与shape支持矩阵)。原始格式或维度数不满足要求时直接报错，不会按shape数值推测通道轴位置，也不会回退到其他格式的解释方式。
- 输入`x`为NDC1HWC0格式时，C0轴为保留轴不参与规约，输出逐(C1, C0)位置给出统计量。本算子不感知真实通道数C：NDC1HWC0的shape只带C1与C0，C无法从中还原，也没有属性传入，故最后一个C1分块中超出C的padding位置**照常参与累加**，其输出即为这些位置上输入值的和。框架按0填充padding时，对应输出自然为0；若填入非0值，输出会如实反映，需由调用方保证padding语义。
- NDC1HWC0的C0需同时满足两个条件，否则报错：其一，C0整除单条向量指令的FLOAT32通道数（<term>Ascend 950PR/Ascend 950DT</term>上为64）——C0折叠依赖“向量累加器的第L个lane恒对应`c0 = L % C0`”这一性质，C0不整除时该映射不成立；其二，C0个FLOAT32恰好占满整数个UB block（<term>Ascend 950PR/Ascend 950DT</term>上block为32字节，即C0须为8的倍数）——C0折叠的载入与写回偏移只按C0递进，C0不足一个block时访存地址无法对齐。二者合起来，<term>Ascend 950PR/Ascend 950DT</term>上支持的C0取值为8、16、32、64，覆盖框架实际产生的取值（浮点类型为16，1字节类型为32）。
- 空Tensor：仅支持通道轴为0。NCDHW、NCHW的C轴为0，或NDC1HWC0的C1轴、C0轴为0时，两个输出均为空Tensor，不执行规约计算（不下发规约Kernel），此时其余各轴取值不限。通道轴不为0时，N轴与全部空间规约轴（NCDHW的D、H、W，NCHW的H、W，NDC1HWC0的N、D、H、W）的大小必须大于0，为0则在Host Tiling阶段判非法并返回失败——因为此时输出非空却没有任何元素可累加。
- shape各维按INT64处理，单维大小与元素总数均不受INT32/UINT32限制，只要元素总数在INT64内可表达即可（溢出则在Host Tiling阶段报错，不静默回绕）；实际上限由设备内存决定。内核中仅有的32位字段是硬件搬运参数（`DataCopyExtParams`的`srcStride`为UINT32、`blockCount`为UINT16），二者均由Host侧看护：跨N字节间隔超出UINT32时回退为单行搬运（此时该字段不参与寻址），单次搬运行数不超过65535。
- 支持动态shape与动态rank：图编译期允许shape、rank未知，执行期以具体shape重新校验，具体shape不允许含负值维度。rank未知时，原始格式为NCDHW、NDHWC的输出shape为[-1]，原始格式为NDC1HWC0的输出shape为[1, 1, -1, 1, 1, -1]。
- 规约顺序随分核与切分策略变化，本算子不承诺跨实现或跨分核的bitwise一致。有限值场景下`sum`与`square_sum`需各自满足FLOAT32混合容差（rtol=2^-10、atol=2^-16）。
- 输入含NaN、Inf时，按IEEE 754语义传播到对应通道的两个输出；有限值平方或累加溢出FLOAT32时，允许输出Inf。

## 调用说明

| 调用方式   | 调用样例           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式调用  | [test_geir_bn3d_training_reduce](examples/arch35/test_geir_bn3d_training_reduce.cpp) | 通过[算子IR](op_graph/bn3d_training_reduce_proto.h)构图方式调用BN3DTrainingReduce算子。 |

本算子不提供aclnn接口。<term>Ascend 950PR/Ascend 950DT</term>上的`aclnnBatchNorm`仍通过BatchNormV3单算子实现，不经过BN3DTrainingReduce。
