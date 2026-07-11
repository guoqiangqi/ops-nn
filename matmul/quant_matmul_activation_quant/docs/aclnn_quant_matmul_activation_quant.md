# aclnnQuantMatmulActivationQuantWeightNz

## 产品支持情况

| 产品                                                         |  是否支持   |
| :----------------------------------------------------------- |:-------:|
| <term>Ascend 950PR/Ascend 950DT</term>                       |    ✓    |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>       |    ×    |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>       |    ×    |
| <term>Atlas 200I/500 A2 推理产品</term>                       |    ×    |
| <term>Atlas 推理系列产品</term>                               |    ×    |
| <term>Atlas 训练系列产品</term>                               |    ×    |

## 功能说明

- 接口功能：融合量化的矩阵乘、激活以及动态量化计算。当前支持激活为gelu（包括gelu_tanh和gelu_erf），量化模式为MX [量化模式](../../../docs/zh/context/量化介绍.md)。最小支持输入维度为2维，最大支持输入维度为6维。相似接口有aclnnMm（仅支持2维Tensor作为输入的矩阵乘）和aclnnBatchMatMul（仅支持三维的矩阵乘，其中第一维是Batch维度）。

- 计算公式：

  - <term>Ascend 950PR/Ascend 950DT</term>、<term>Ascend 350</term>：

    支持MX[量化模式](../../../docs/zh/context/量化介绍.md)，不同量化模式对应的输入输出数据类型组合参见[约束说明](#约束说明)。

    <details>

    <summary><strong>QuantMatmul MX量化模式</strong></summary>

      $$
      out[m,n] = \sum_{j=0}^{kLoops-1} ((\sum_{k=0}^{gsK-1} (x1Slice * x2Slice))* (x1Scale[m/gsM, j] * x2Scale[j, n/gsN]))+bias[n]
      $$

      其中，gsM，gsN和gsK分别代表groupSizeM，groupSizeN和groupSizeK；x1Slice代表x1第m行长度为groupSizeK的向量，x2Slice代表x2第n列长度为groupSizeK的向量；K轴均从j*groupSizeK起始切片，j的取值范围为[0, kLoops)，kLoops = ceil(K / groupSizeK)，K为K轴长度，支持最后的切片长度不足groupSizeK。仅MX量化模式下包含bias。

    </details>

    <details>

    <summary><strong>激活计算公式</strong></summary>

      - gelu_tanh：

        $$
        out=GELU(self)=self × Φ(self)=0.5 * self * (1 + tanh( \sqrt{2 / \pi} * (self + 0.044715 * self^{3})))
        $$

      - gelu_erf：

        $$
        out=GELU(self)=0.5 * self * (1 + erf(self / \sqrt{2}))
        $$

    </details>

    <details>

    <summary><strong>动态量化计算公式</strong></summary>

      - 场景1，当scaleAlg为0时：
        - 将输入x在axis维度上按k = blocksize个数分组，一组k个数 $\{\{V_i\}_{i=1}^{k}\}$ 动态量化为 $\{mxscale1, \{P_i\}_{i=1}^{k}\}$, k = blocksize

        $$
        shared\_exp = floor(log_2(max_i(|V_i|))) - emax \\
        mxscale = 2^{shared\_exp}\\
        P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space blocksize\\
        $$

        - 量化后的 $P_{i}$ 按对应的 $V_{i}$ 的位置组成输出yOut，mxscale按对应的axis维度上的分组组成输出mxscaleOut。

        - emax: 对应数据类型的最大正则数的指数位。

            |   DataType    | emax |
            | :-----------: | :--: |
            |  FLOAT4_E2M1  |  2   |
            |  FLOAT4_E1M2  |  0   |
            | FLOAT8_E4M3FN |  8   |
            |  FLOAT8_E5M2  |  15  |

      - 场景2，当scaleAlg为1时，只涉及FP8类型：
        - 将长向量按块分，每块长度为k，对每块单独计算一个块缩放因子$S_{fp32}^b$，再把块内所有元素用同一个$S_{fp32}^b$映射到目标低精度类型FP8。如果最后一块不足k个元素，把缺失值视为0，按照完整块处理。
        - 找到该块中数值的最大绝对值:

          $$
          Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
          $$

        - 将FP32映射到目标数据类型FP8可表示的范围内，其中$Amax(DType)$是目标精度能表示的最大值:

          $$
          S_{fp32}^b = \frac{Amax(D_{fp32}^b)}{Amax(DType)}
          $$

        - 将块缩放因子$S_{fp32}^b$转换为FP8格式下可表示的缩放值$S_{ue8m0}^b$
        - 从块的浮点缩放因子$S_{fp32}^b$中提取无偏指数$E_{int}^b$和尾数$M_{fixp}^b$
        - 为保证量化时不溢出，对指数进行向上取整，且在FP8可表示的范围内：

          $$
          E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{如果} S_{fp32}^b \text{为正规数，且} E_{int}^b < 254 \text{且} M_{fixp}^b > 0 \\ E_{int}^b + 1, & \text{如果} S_{fp32}^b \text{为非正规数，且} M_{fixp}^b > 0.5 \\ E_{int}^b, & \text{否则} \end{cases}
          $$

        - 计算块缩放因子：$S_{ue8m0}^b=2^{E_{int}^b}$
        - 计算块转换因子：$R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$
        - 应用到量化的最终步骤，对于每个块内元素，$d^i = DType(d_{fp32}^i \cdot R_{fp32}^n)$，最终输出的量化结果是$\left(S^b, [d^i]_{i=1}^k\right)$，其中$S^b$代表块的缩放因子，这里指$S_{ue8m0}^b$，$[d^i]_{i=1}^k$代表块内量化后的数据。

    </details>

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用"aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnQuantMatmulActivationQuantWeightNz"接口执行计算。

```cpp
aclnnStatus aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize(
  const aclTensor *x1,
  const aclTensor *x2,
  const aclTensor *x1Scale,
  const aclTensor *x2Scale,
  const aclTensor *bias,
  aclTensor       *y,
  aclTensor       *yScale,
  bool             transposeX1,
  bool             transposeX2,
  int64_t          groupSize,
  const char      *activationType,
  int64_t          yDtype,
  const char      *quantMode,
  const char      *roundMode,
  int64_t          scaleAlg,
  double           dstTypeMax,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnQuantMatmulActivationQuantWeightNz(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize

- **参数说明：**

  <table style="table-layout: fixed; width: 1554px"><colgroup>
  <col style="width: 248px">
  <col style="width: 121px">
  <col style="width: 210px">
  <col style="width: 327px">
  <col style="width: 250px">
  <col style="width: 115px">
  <col style="width: 138px">
  <col style="width: 145px">
  </colgroup>
    <thead>
      <tr>
        <th>参数名</th>
        <th>输入/输出</th>
        <th>描述</th>
        <th>使用说明</th>
        <th>数据类型</th>
        <th>数据格式</th>
        <th>维度(shape)</th>
        <th>非连续Tensor</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>x1</td>
        <td>输入</td>
        <td>公式中的输入x1。</td>
        <td>
          <ul>
            <li>不支持空Tensor。</li>
            <li>支持最后两根轴转置情况下的<a href="../../../docs/zh/context/非连续的Tensor.md">非连续的Tensor</a>，其他轴方向不支持非连续的Tensor。</li>
            <li>transposeX1为false情况下x1各个维度表示：（batch, m, k），batch可不存在。</li>
            <li>transposeX1为true情况下x1各个维度表示：（batch, k, m），batch可不存在。</li>
          </ul>
        </td>
        <td>FLOAT8_E4M3FN、FLOAT8_E5M2</td>
        <td>ND</td>
        <td>2-6</td>
        <td>✓</td>
      </tr>
      <tr>
        <td>x2</td>
        <td>输入</td>
        <td>公式中的输入x2。</td>
        <td>
          <ul>
            <li>不支持空Tensor。</li>
            <li>NZ格式下，shape支持4-8维。</li>
            <li>transposeX2为true时x2各个维度表示：（batch, k1, n1, n0, k0），batch可不存在，k0 = 32，n0 = 16。</li>
            <li>transposeX2为false时x2各个维度表示：（batch, n1, k1, k0, n0），batch可不存在，k0 = 16，n0 = 32。</li>
            <li>x1 shape中的k和x2 shape中的k1需要满足ceil(k / k0) = k1，x2 shape中的n1与y的n需要满足ceil(n / n0) = n1。</li>
            <li>可使用aclnnCalculateMatmulWeightSizeV2接口以及aclnnTransMatmulWeight接口完成输入Format从ND到NZ格式的转换。</li>
          </ul>
        </td>
        <td>FLOAT8_E4M3FN</td>
        <td>NZ</td>
        <td>4-8</td>
        <td>✓</td>
      </tr>
      <tr>
        <td>x1Scale</td>
        <td>可选输入</td>
        <td>公式中的输入x1Scale。</td>
        <td>
          <ul>
            <li>不支持空Tensor。</li>
            <li>当x1Scale为FLOAT8_E8M0时，x1Scale为3维，各个维度表示：transposeX1为false时为(m, ceil(k / 64), 2)，transposeX1为true时为(ceil(k / 64), m, 2)。</li>
            <li>如果不使用该参数，传入nullptr。</li>
          </ul>
        </td>
        <td>FLOAT8_E8M0</td>
        <td>ND</td>
        <td>1、3</td>
        <td>✓</td>
      </tr>
      <tr>
        <td>x2Scale</td>
        <td>输入</td>
        <td>表示量化参数，公式中的输入x2Scale。</td>
        <td>
          <ul>
            <li>不支持空Tensor。</li>
            <li>当x2Scale为FLOAT8_E8M0时，x2Scale为3维，各个维度表示：transposeX2为false时为(ceil(k / 64), n, 2)，transposeX2为true时为(n, ceil(k / 64), 2)。</li>
          </ul>
        </td>
        <td>FLOAT8_E8M0</td>
        <td>ND</td>
        <td>1、3</td>
        <td>✓</td>
      </tr>
      <tr>
        <td>bias</td>
        <td>可选输入</td>
        <td>公式中的输入bias。</td>
        <td>
          <ul>
            <li>不支持空Tensor。</li>
            <li>shape支持1维(n,)或3维(batch, 1, n)，n与x2的n一致。</li>
            <li>当y的shape为2、4、5、6维时，bias的shape只支持1维(n,)。</li>
            <li>如果不使用该参数，传入nullptr。</li>
          </ul>
        </td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>1、3</td>
        <td>×</td>
      </tr>
      <tr>
        <td>y</td>
        <td>输出</td>
        <td>公式中的输出y，动态量化后的矩阵乘及激活计算结果。</td>
        <td>
          <ul>
            <li>不支持空Tensor。</li>
            <li>shape和矩阵乘计算结果一致，(batch, m, n)，batch可不存在。</li>
          </ul>
        </td>
        <td>FLOAT8_E4M3FN、FLOAT8_E5M2</td>
        <td>ND</td>
        <td>2-6</td>
        <td>-</td>
      </tr>
      <tr>
        <td>yScale</td>
        <td>输出</td>
        <td>动态量化后每个分组对应的量化尺度。</td>
        <td>
          <ul>
            <li>不支持空Tensor。</li>
            <li>shape在axis轴上为y对应轴的值除以blocksize向上取整，并对其进行偶数pad，pad填充值为0。</li>
            <li>当axis为非尾轴时，yScale输出需要对每两行数据进行交织处理。</li>
          </ul>
        </td>
        <td>FLOAT8_E8M0</td>
        <td>ND</td>
        <td>1-8</td>
        <td>-</td>
      </tr>
      <tr>
        <td>transposeX1</td>
        <td>输入</td>
        <td>表示x1的输入shape是否转置。</td>
        <td>-</td>
        <td>BOOL</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>transposeX2</td>
        <td>输入</td>
        <td>表示x2的输入shape是否转置。</td>
        <td>-</td>
        <td>BOOL</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>groupSize</td>
        <td>可选输入</td>
        <td>用于输入m、n、k方向上的量化分组大小。</td>
        <td>由3个方向的groupSizeM，groupSizeN，groupSizeK三个值拼接组成，每个值占16位，共占用int64_t类型groupSize的低48位（groupSize中的高16位的数值无效），计算公式见表格下方公式一。不支持groupSize的场景，传入0。</td>
        <td>INT64</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>activationType</td>
        <td>输入</td>
        <td>激活的类型。</td>
        <td>支持{"gelu_tanh", "gelu_erf"}。</td>
        <td>STRING</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>yDtype</td>
        <td>输入</td>
        <td>表示输出y的数据类型。</td>
        <td>支持取值292（FLOAT8_E4M3FN）、293（FLOAT8_E5M2）。</td>
        <td>INT64</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>quantMode</td>
        <td>输入</td>
        <td>量化的模式。</td>
        <td>支持{"mx"}。</td>
        <td>STRING</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>roundMode</td>
        <td>输入</td>
        <td>表示数据转换的模式，对应公式中的round_mode。</td>
        <td>
          <ul>
            <li>当dstType为FLOAT4_E2M1/FLOAT4_E1M2时，支持{"rint", "floor", "round"}。</li>
            <li>当dstType为FLOAT8_E4M3FN/FLOAT8_E5M2时，仅支持{"rint"}。</li>
            <li>传入空指针时，采用"rint"模式。</li>
          </ul>
        </td>
        <td>STRING</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>scaleAlg</td>
        <td>输入</td>
        <td>表示mxscaleOut的计算方法，对应公式中的scaleAlg。</td>
        <td>
          <ul>
            <li>支持取值0、1和2，取值为0代表场景1，为1代表场景2，为2代表场景3。</li>
            <li>当dstType为FLOAT4_E1M2时仅支持取值为0；当dstType为FLOAT4_E2M1时仅支持取值为0和2；当dstType为FLOAT8时仅支持取值为0和1。</li>
          </ul>
        </td>
        <td>INT64</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>dstTypeMax</td>
        <td>输入</td>
        <td>表示maxType的取值，对应公式中的Amax(DType)。</td>
        <td>
          <ul>
            <li>支持取值0.0和6.0-12.0，取值为0.0代表Amax(DType)为量化结果数据类型的最大值；取值为6.0-12.0代表Amax(DType)为传入值。仅支持在FLOAT4_E2M1和blocksize取32时设置该值。</li>
          </ul>
        </td>
        <td>DOUBLE</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>输出</td>
        <td>返回需要在Device侧申请的workspace大小。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td style="white-space: nowrap">executor</td>
        <td>输出</td>
        <td>返回op执行器，包含了算子计算流程。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
  </tbody></table>

  - 注：可选输入是指可选的量化参数，支持传入nullptr。

  - 公式一：<a name='f1'></a>

    $$
    groupSize = groupSizeK | groupSizeN << 16 | groupSizeM << 32
    $$

    <details>

    <summary><term>Ascend 950PR/Ascend 950DT</term>、<term>Ascend 350</term></summary>

    - x2支持最后两根轴转置情况下的[非连续的Tensor](../../../docs/zh/context/非连续的Tensor.md)，其他场景的[非连续的Tensor](../../../docs/zh/context/非连续的Tensor.md)不支持。
    - 支持groupSize传非0。
    </details>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1149px"><colgroup>
  <col style="width: 281px">
  <col style="width: 119px">
  <col style="width: 749px">
  </colgroup>
  <thead>
      <tr>
        <th>返回值</th>
        <th>错误码</th>
        <th>描述</th>
      </tr></thead>
      <tbody>
      <tr>
        <td>ACLNN_ERR_PARAM_NULLPTR</td>
        <td>161001</td>
        <td>传入的x1、x2、x1Scale或x2Scale是空指针。</td>
      </tr>
      <tr>
        <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
        <td rowspan="4">161002</td>
        <td>x1、x2、bias、x1Scale、x2Scale或y的数据类型和数据格式不在支持的范围之内。</td>
      </tr>
      <tr>
        <td>x1、x2、bias、x1Scale、x2Scale或y的shape不满足校验条件。</td>
      </tr>
      <tr>
        <td>x1、x2、bias、x1Scale、x2Scale或y是空tensor。</td>
      </tr>
      <tr>
        <td>传入的groupSize不满足校验条件。</td>
      </tr>
    </tbody></table>

## aclnnQuantMatmulActivationQuantWeightNz

- **参数说明：**

  <table style="table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 168px">
  <col style="width: 128px">
  <col style="width: 854px">
  </colgroup>
  <thead>
    <tr>
    <th>参数名</th>
    <th>输入/输出</th>
    <th>描述</th>
    </tr></thead>
  <tbody>
  <tr>
    <td>workspace</td>
    <td>输入</td>
    <td>在Device侧申请的workspace内存地址。</td>
  </tr>
  <tr>
    <td>workspaceSize</td>
    <td>输入</td>
    <td>在Device侧申请的workspace大小，由第一段接口aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize获取。</td>
  </tr>
  <tr>
    <td>executor</td>
    <td>输入</td>
    <td>op执行器，包含了算子计算流程。</td>
  </tr>
  <tr>
    <td>stream</td>
    <td>输入</td>
    <td>指定执行任务的Stream。</td>
  </tr>
    </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 确定性计算：
  - aclnnQuantMatmulActivationQuantWeightNz默认确定性实现。

<details>

<summary><term>Ascend 950PR/Ascend 950DT</term>、<term>Ascend 350</term></summary>

- **公共约束：**
  <a id="公共约束"></a>
  - x1仅支持ND格式，x2仅支持NZ格式。
  - 支持调用本接口前，通过[aclnnTransMatmulWeight](https://gitcode.com/cann/ops-math/blob/master/conversion/trans_data/docs/aclnnTransMatmulWeight.md)或[aclnnNpuFormatCast](https://gitcode.com/cann/ops-math/blob/master/conversion/npu_format_cast/docs/aclnnNpuFormatCast.md)对format为ND的x2处理得到NZ格式，在使用时必须使用0来填充以防引入脏数据。
  - transposeX1为false时x1的shape：(batch, m, k)。transposeX1为true时x1的shape：(batch, k, m)。其中batch代表前0~4维，0维表示batch不存在。
  - transposeX2为false时x2的shape：(batch, n1, k1, k0, n0)。transposeX2为true时x2的shape：(batch, k1, n1, n0, k0)。其中batch代表前0~4维，0维表示batch不存在。k与x1的shape中的k一致。
  - x1支持最后两根轴转置情况下的[非连续的Tensor](../../../docs/zh/context/非连续的Tensor.md)，其他场景的[非连续的Tensor](../../../docs/zh/context/非连续的Tensor.md)不支持。
  - x2支持最后两根轴转置情况下的[非连续的Tensor](../../../docs/zh/context/非连续的Tensor.md)，其他场景的[非连续的Tensor](../../../docs/zh/context/非连续的Tensor.md)不支持。
  - 当x1数据类型为FLOAT8_E5M2时，x2数据类型必须为FLOAT8_E4M3FN。
  - bias相关约束：
    - 可选参数，支持传入nullptr。
    - 当y的shape为2维时，bias的shape支持1维(n,)或2维(1, n)。
    - 当y的shape为4、5、6维时，bias的shape支持1维(n,)。
    - 当y的shape为3维时，bias的shape支持1维(n,)或3维(batch, 1, n)。
  - groupSize相关约束：
    - 仅在MX[量化模式](../../../docs/zh/context/量化介绍.md)中生效。
    - 传入的groupSize内部会按如下公式分解得到groupSizeM、groupSizeN、groupSizeK，当其中有1个或多个为0，会根据x1/x2/x1Scale/x2Scale输入shape重新设置groupSizeM、groupSizeN、groupSizeK用于计算。

    $$
    groupSize = groupSizeK | groupSizeN << 16 | groupSizeM << 32
    $$

  - y的shape支持2~6维，(batch, m, n)，batch可不存在，m与x1的m一致，n与x2的n一致。

  <details>

  <summary><strong>MX量化场景约束：</strong></summary>
  <a id="MX量化"></a>

  - 输入和输出支持以下数据类型组合：
  <a id="输入和输出支持以下数据类型组合MX"></a>

      | x1            | x2            | x1Scale     | x2Scale     | bias         | y                         | yScale      |
      |---------------|---------------|-------------|-------------|--------------|---------------------------|-------------|
      | FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT8_E8M0 | nullptr/FLOAT32 | FLOAT8_E4M3FN/FLOAT8_E5M2 | FLOAT8_E8M0 |
      | FLOAT8_E5M2   | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT8_E8M0 | nullptr/FLOAT32 | FLOAT8_E4M3FN/FLOAT8_E5M2 | FLOAT8_E8M0 |

  - x1数据类型、x2数据类型、x1、x2、x1Scale、x2Scale和groupSize的取值关系：

      |量化类型|x1数据类型|x2数据类型|x1 shape|x2 shape|x1Scale shape|x2Scale shape|bias shape|yScale shape|[gsM, gsN, gsK]|groupSize|
      |-------|--------|--------|--------|--------|-------------|-------------|------------|---------------------------------------|--|--|
      |MX量化|FLOAT8_E4M3FN|FLOAT8_E4M3FN|<li>非转置：(batch, m, k)</li>|<li>非转置：(batch, k, n)</li><li>转置：(batch, n, k)</li>|<li>非转置：(m, ceil(k / 64), 2)</li>|<li>非转置：(ceil(k / 64), n, 2)</li><li>转置：(n, ceil(k / 64), 2)</li>|(n,)或(batch, 1, n)|null|[1, 1, 32]|4295032864|
      |MX量化|FLOAT8_E5M2|FLOAT8_E4M3FN|<li>非转置：(batch, m, k)</li>|<li>非转置：(batch, k, n)</li><li>转置：(batch, n, k)</li>|<li>非转置：(m, ceil(k / 64), 2)</li>|<li>非转置：(ceil(k / 64), n, 2)</li><li>转置：(n, ceil(k / 64), 2)</li>|(n,)或(batch, 1, n)|null|[1, 1, 32]|4295032864|

  - 注：上表中gsM、gsK和gsN分别表示groupSizeM、groupSizeK和groupSizeN。gsM、gsK和gsN为0的维度会自动推导，上表中是不用自动推导的情况。
  - MX量化场景下，x1和x1Scale的转置属性需要保持一致，x2和x2Scale的转置属性需要保持一致（当shape轴里有1，并且非动态图NZ场景，x和scale的转置属性可以不一致）。
  - x1Scale为FLOAT8_E8M0时，shape为3维，最后一维必须为2。

  </details>

</details>

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。

- <term>Ascend 950PR/Ascend 950DT</term>、<term>Ascend 350</term>：
x1为FLOAT8_E4M3FN，x2为FLOAT8_E4M3FN（NZ格式），x1Scale为FLOAT8_E8M0，x2Scale为FLOAT8_E8M0，激活为gelu_tanh，scaleAlg为0（OCP）。

  ```cpp
  #include <iostream>
  #include <memory>
  #include <vector>

  #include "acl/acl.h"
  #include "aclnnop/aclnn_quant_matmul_activation_quant.h"

  #define CHECK_RET(cond, return_expr) \
      do {                             \
          if (!(cond)) {               \
              return_expr;             \
          }                            \
      } while (0)

  #define CHECK_FREE_RET(cond, return_expr) \
      do {                                  \
          if (!(cond)) {                    \
              Finalize(deviceId, stream);   \
              return_expr;                  \
          }                                 \
      } while (0)

  #define LOG_PRINT(message, ...)         \
      do {                                \
          printf(message, ##__VA_ARGS__); \
      } while (0)

  int64_t GetShapeSize(const std::vector<int64_t>& shape)
  {
      int64_t shapeSize = 1;
      for (auto i : shape) {
          shapeSize *= i;
      }
      return shapeSize;
  }

  int Init(int32_t deviceId, aclrtStream* stream)
  {
      // 固定写法，资源初始化
      auto ret = aclInit(nullptr);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
      ret = aclrtSetDevice(deviceId);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
      ret = aclrtCreateStream(stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
      return 0;
  }

  template <typename T>
  int CreateAclTensor(
      const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
      aclTensor** tensor)
  {
      auto size = GetShapeSize(shape) * sizeof(T);
      // 调用aclrtMalloc申请device侧内存
      auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
      // 调用aclrtMemcpy将Host侧数据拷贝到device侧内存中
      ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
      // 调用aclCreateTensor接口创建aclTensor
      *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, nullptr, 0, aclFormat::ACL_FORMAT_ND,
                                shape.data(), shape.size(), reinterpret_cast<int64_t*>(*deviceAddr));
      return 0;
  }

  int main()
  {
      // 1. （固定写法）device/stream初始化
      int32_t deviceId = 0;
      aclrtStream stream;
      auto ret = Init(deviceId, &stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

      // 2. 构造输入与输出，需根据API自定义逻辑
      int64_t m = 128;
      int64_t k = 512;
      int64_t n = 1024;
      int64_t blockSize = 32;
      int64_t splitSize = 64;

      // 创建x1 tensor: FLOAT8_E4M3FN, shape=(m, k), ND格式
      std::vector<int8_t> x1HostData(m * k, 1);
      void* x1DeviceAddr = nullptr;
      aclTensor* x1 = nullptr;
      CreateAclTensor(x1HostData, {m, k}, &x1DeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &x1);

      // 创建x2 tensor: FLOAT8_E4M3FN, NZ格式，需提前调用aclnnTransMatmulWeight将ND格式转换为NZ格式
      // 此处假设x2已经为NZ格式
      int64_t k0 = 32;
      int64_t n0 = 16;
      int64_t k1 = (k + k0 - 1) / k0;
      int64_t n1 = (n + n0 - 1) / n0;
      std::vector<int8_t> x2HostData(k1 * n1 * n0 * k0, 1);
      void* x2DeviceAddr = nullptr;
      aclTensor* x2 = nullptr;
      CreateAclTensor(x2HostData, {k1, n1, n0, k0}, &x2DeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &x2);
      x2->SetStorageFormat(aclFormat::ACL_FORMAT_FRACTAL_NZ);

      // 创建x1Scale tensor: FLOAT8_E8M0, shape=(m, ceil(k / 64), 2)
      std::vector<int8_t> x1ScaleHostData(m * ((k + splitSize - 1) / splitSize) * 2, 0);
      void* x1ScaleDeviceAddr = nullptr;
      aclTensor* x1Scale = nullptr;
      CreateAclTensor(x1ScaleHostData, {m, (k + splitSize - 1) / splitSize, 2}, &x1ScaleDeviceAddr,
                      aclDataType::ACL_FLOAT8_E8M0, &x1Scale);

      // 创建x2Scale tensor: FLOAT8_E8M0, shape=(n, ceil(k / 64), 2)
      std::vector<int8_t> x2ScaleHostData(n * ((k + splitSize - 1) / splitSize) * 2, 0);
      void* x2ScaleDeviceAddr = nullptr;
      aclTensor* x2Scale = nullptr;
      CreateAclTensor(x2ScaleHostData, {n, (k + splitSize - 1) / splitSize, 2}, &x2ScaleDeviceAddr,
                      aclDataType::ACL_FLOAT8_E8M0, &x2Scale);

      // bias: nullptr（不使用bias）
      aclTensor* bias = nullptr;

      // 创建输出y tensor: FLOAT8_E4M3FN, shape=(m, n)
      std::vector<int8_t> yHostData(m * n, 0);
      void* yDeviceAddr = nullptr;
      aclTensor* y = nullptr;
      CreateAclTensor(yHostData, {m, n}, &yDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &y);

      // 创建输出yScale tensor: FLOAT8_E8M0
      std::vector<int8_t> yScaleHostData(m * ((n + blockSize - 1) / blockSize), 0);
      void* yScaleDeviceAddr = nullptr;
      aclTensor* yScale = nullptr;
      CreateAclTensor(yScaleHostData, {m, (n + blockSize - 1) / blockSize}, &yScaleDeviceAddr,
                      aclDataType::ACL_FLOAT8_E8M0, &yScale);

      // 3. 调用CANN算子库API
      bool transposeX1 = false;
      bool transposeX2 = true;
      int64_t groupSize = 4295032864; // [1, 1, 32]
      const char* activationType = "gelu_tanh";
      int64_t yDtype = 292; // FLOAT8_E4M3FN
      const char* quantMode = "mx";
      const char* roundMode = "rint";
      int64_t scaleAlg = 0; // 场景1
      double dstTypeMax = 0.0;

      uint64_t workspaceSize = 0;
      aclOpExecutor* executor = nullptr;

      // 调用aclnnQuantMatmulActivationQuantWeightNz第一段接口
      ret = aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize(
          x1, x2, x1Scale, x2Scale, bias, y, yScale,
          transposeX1, transposeX2, groupSize, activationType, yDtype,
          quantMode, roundMode, scaleAlg, dstTypeMax,
          &workspaceSize, &executor);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

      // 根据第一段接口计算出的workspaceSize申请device侧内存
      void* workspaceAddr = nullptr;
      if (workspaceSize > 0) {
          ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
          CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
      }

      // 调用aclnnQuantMatmulActivationQuantWeightNz第二段接口
      ret = aclnnQuantMatmulActivationQuantWeightNz(workspaceAddr, workspaceSize, executor, stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantMatmulActivationQuantWeightNz failed. ERROR: %d\n", ret); return ret);

      // 4. （固定写法）同步等待任务计算结束
      ret = aclrtSynchronizeStream(stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

      // 5. 释放资源
      if (workspaceAddr != nullptr) {
          aclrtFree(workspaceAddr);
      }
      aclrtDestroyStream(stream);
      aclFinalize();

      return 0;
  }
  ```
