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

- 算子功能：BN3DTrainingReduce是三维Batch Normalization（批归一化）训练前向的reduce（规约）阶段算子，与BN3DTrainingUpdate配对使用。对输入`x`的每个有效逻辑通道，在批次轴N与全部空间轴D、H、W上分别求和与求平方和，输出统计量`sum`（Σx）与`square_sum`（Σx²），仅保留通道轴C。规约跨N进行、只保留C，区别于[INTrainingReduceV2](../in_training_reduce_v2/README.md)仅沿空间轴规约、保留N与C。输出为原始和，不做1/R缩放，均值与方差由下游`BN3DTrainingUpdate`阶段计算。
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
      <td><ul><li>支持空Tensor，仅支持通道轴为0，不支持N轴与空间规约轴为0：NCDHW的第2维或NDHWC的第5维为0时，两个输出均为空Tensor且不执行规约；通道轴不为0时，N轴与全部空间规约轴的大小必须大于0，否则报错。</li><li>表示需要规约的输入特征图，对应公式中的<code>x</code>。</li><li>跨N轴与全部空间轴规约，仅C轴保留。</li><li>各数据格式支持的shape维度数不同，详见<a href="#格式与shape支持矩阵">格式与shape支持矩阵</a>。</li></ul></td>
      <td>FLOAT16、FLOAT32、BFLOAT16</td>
      <td>NCDHW/NDHWC</td>
    </tr>
    <tr>
      <td>sum</td>
      <td>输出</td>
      <td><ul><li>输入<code>x</code>的通道轴为0时为空Tensor。</li><li>表示对x求和的结果，对应公式中的<code>sum</code>。</li><li>数据类型固定为FLOAT32，与输入x的dtype无关。</li><li>数据格式与输入x保持一致。</li><li>逻辑shape为[C]。</li></ul></td>
      <td>FLOAT32</td>
      <td>NCDHW/NDHWC</td>
    </tr>
    <tr>
      <td>square_sum</td>
      <td>输出</td>
      <td><ul><li>输入<code>x</code>的通道轴为0时为空Tensor。</li><li>表示对x求平方和的结果，对应公式中的<code>squareSum</code>。</li><li>数据类型、shape、数据格式与输出sum保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>NCDHW/NDHWC</td>
    </tr>
  </tbody></table>

- <term>Ascend 950PR/Ascend 950DT</term>：`x`的数据类型支持FLOAT16、FLOAT32、BFLOAT16；数据格式支持NCDHW、NDHWC。
- 以下存量产品由CANN包内既有实现提供，其格式支持面保持不变：
- <term>Atlas 训练系列产品</term>：`x`的数据类型支持FLOAT16、FLOAT32，不支持BFLOAT16；数据格式支持NDC1HWC0、NCHW。
- <term>Atlas 推理系列产品</term>：`x`的数据类型支持FLOAT16、FLOAT32，不支持BFLOAT16；数据格式支持NDC1HWC0、NCDHW。
- <term>Atlas 200I/500 A2 推理产品</term>：`x`的数据类型支持FLOAT16、FLOAT32，不支持BFLOAT16；数据格式仅支持NDC1HWC0。

### 格式与shape支持矩阵

在<term>Ascend 950PR/Ascend 950DT</term>上，输入`x`支持的数据格式、shape维度数及规约轴如下。

| 数据格式 | 输入shape维度数 | 输入shape | 通道轴 | 规约轴 | 输出shape |
| :--- | :---: | :--- | :--- | :--- | :--- |
| NCDHW | 2~5 | [N, C, ...] | 第2维 | 除第2维外的全部轴 | [C] |
| NDHWC | 仅5 | [N, D, H, W, C] | 第5维 | N、D、H、W | [C] |

输入`x`的数据格式和shape维度数必须同时满足上表要求，否则报错。

## 约束说明

- 产品支持情况表按整个CANN包的可得性给出。本仓（ops-nn）只交付<term>Ascend 950PR/Ascend 950DT</term>的实现，表中其余产品由CANN包内既有实现提供。
- 输出`sum`、`square_sum`的数据类型恒为FLOAT32，与输入`x`的dtype无关；FLOAT16、BFLOAT16输入全程提升FLOAT32计算与累加。
- 输出为原始和（Σx、Σx²），不做1/R缩放；均值与方差由下游`BN3DTrainingUpdate`计算。
- 空Tensor：仅支持通道轴为0。NCDHW的第2维或NDHWC的第5维为0时，两个输出均为空Tensor；Host下发一个`blockDim=1`的no-op任务，Kernel根据`usedCoreNum=0`立即返回，不执行规约计算。此时其余各轴取值不限。通道轴不为0时，N轴与全部空间规约轴D、H、W的大小必须大于0，为0则在Host Tiling阶段判非法并返回失败——因为此时输出非空却没有任何元素可累加。
- shape各维按INT64处理，空间维乘积、元素总数、R0对齐及影响寻址或UB预算的派生字节数均在Host Tiling阶段做溢出检查，不允许静默回绕，无法安全表达时明确报错。仅参与累加槽数选择的`numSteps`/`totalChain`溢出时安全饱和到INT64_MAX；该启发式在此范围已得到同一槽数选择，不参与寻址。Kernel内部的`numChunks`为UINT32，Host会拒绝超过其上限的sub-R切分。硬件搬运参数同样受Host看护：跨N字节间隔超出`DataCopyExtParams.srcStride`的UINT32范围时回退为单行搬运（此时该字段不参与寻址），`blockCount`对应的单次搬运行数不超过65535。实际上限还受设备内存约束。
- 支持动态shape与动态rank：图编译期允许shape、rank未知，执行期以具体shape重新校验，具体shape不允许含负值维度。rank未知时，原始格式为NCDHW、NDHWC的输出shape为[-1]。
- 规约顺序随分核与切分策略变化，本算子不承诺跨实现或跨分核的bitwise一致。有限值场景下`sum`与`square_sum`按TTK的FLOAT32精度标准验收：逐元素混合容差rtol=2^-10、atol=2^-16，允许不满足该混合容差的元素比例不超过1%（ptol=0.01）。三方cross-check用于补充评估相对竞品的精度竞争力。
- Ascend 950 上的低通道超大规约会使用多核分段：每核结果写入私有workspace，同步后按固定顺序补偿归并；不使用非确定顺序的原子累加。该内部workspace由框架自动申请，不增加用户参数。
- 输入含NaN、Inf时，按IEEE 754语义传播到对应通道的两个输出；有限值平方或累加溢出FLOAT32时，允许输出Inf。

## 调用说明

本算子是图模式内部算子，仅提供算子IR构图入口，不提供aclnn对外接口。

| 调用方式   | 调用样例           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式调用  | [test_geir_bn3d_training_reduce](examples/arch35/test_geir_bn3d_training_reduce.cpp) | 通过[算子IR](op_graph/bn3d_training_reduce_proto.h)构图方式调用BN3DTrainingReduce算子。 |
