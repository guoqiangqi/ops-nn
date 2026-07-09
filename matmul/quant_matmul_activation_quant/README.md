# aclnnQuantMatmulActivationQuantWeightNz

## 产品支持情况

| 产品                                                         |  是否支持 |
| :----------------------------------------------------------- |:-------:|
| <term>Ascend 950PR/Ascend 950DT</term>                       |    ✓    |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>       |    ×    |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>       |    ×    |
| <term>Atlas 200I/500 A2 推理产品</term>                       |    ×    |
| <term>Atlas 推理系列产品</term>                               |    ×    |
| <term>Atlas 训练系列产品</term>                               |    ×    |

## 功能说明

- 接口功能：融合量化的矩阵乘、激活以及量化，当前支持激活仅只是relu、mx [量化模式](../../../docs/zh/context/量化介绍.md)。

- 计算公式：
    <details>
    <summary><term>Ascend 950PR/Ascend 950DT</term></summary>
 
    - QuantMatmul mx量化模式：

        $$
        out[m,n] = \sum_{j=0}^{kLoops-1} ((\sum_{k=0}^{gsK-1} (x1Slice * x2Slice))* (x1Scale[m/gsM, j] * x2Scale[j, n/gsN]))+bias[n]
        $$
        
        其中，gsM，gsN和gsK分别代表groupSizeM，groupSizeN和groupSizeK；x1Slice代表x1第m行长度为groupSizeK的向量，x2Slice代表x2第n列长度为groupSizeK的向量；K轴均从j*groupSizeK起始切片，j的取值范围为[0, kLoops)，kLoops = ceil(K / groupSizeK)，K为K轴长度，支持最后的切片长度不足groupSizeK。

    - Gelu计算公式：

      $$
      out=GELU(self)=self × Φ(self)=0.5 * self * (1 + tanh( \sqrt{2 / \pi} * (self + 0.044715 * self^{3})))
      $$

    - Quant计算公式：
      - 场景1，当scaleAlg为0时：
        - 将输入x在axis维度上按k = blocksize个数分组，一组k个数  $\{\{V_i\}_{i=1}^{k}\}$ 动态量化为 $\{mxscale1, \{P_i\}_{i=1}^{k}\}$, k = blocksize

        $$
        shared\_exp = floor(log_2(max_i(|V_i|))) - emax \\
        mxscale = 2^{shared\_exp}\\
        P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space blocksize\\
        $$

        - ​量化后的 $P_{i}$ 按对应的 $V_{i}$ 的位置组成输出yOut，mxscale按对应的axis维度上的分组组成输出mxscaleOut。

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
        - 将FP32映射到目标数据类型FP8可表示的范围内，其中$Amax(DType)$是目标精度能表示的最大值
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

### 函数原型

```cpp
aclnnStatus QuantMatmulActivationQuantWeightNzGetWorkspaceSize(
    const aclTensor *x1,
    const aclTensor *x2,
    const aclTensor *x1ScaleOptional,
    const aclTensor *x2Scale,
    const aclTensor *biasOptional,
    bool             transposeX1,
    bool             transposeX2,
    int64_t          groupSize
    char            *activationType,
    char            *quantMode,
    char            *roundMode,
    int64_t          scaleAlg,
    double           dstTypeMax,
    const aclTensor *yOut,
    const aclTensor *yScaleOut,
    uint64_t        *workspaceSize,
    aclOpExecutor   **executor);

aclnnStatus QuantMatmulActivationQuantWeightNz(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream);
```
## aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize

- **参数说明：**
  <table style="table-layout: fixed; width: 1552px"><colgroup>
  <col style="width: 198px">
  <col style="width: 121px">
  <col style="width: 220px">
  <col style="width: 450px">
  <col style="width: 165px">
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
        <td>x1(aclTensor*)</td>
        <td>输入</td>
        <td>公式中的输入x1。</td>
        <td>
          <ul>
              <li>支持最后两根轴转置情况下的非连续tensor，其他场景的<a href="../../../docs/zh/context/非连续的Tensor.md"> 非连续的Tensor</a>不支持。</li>
              <li>在transposeX1为false情况下各个维度表示：(batch, m, k)，batch可不存在。</li>
              <li>在transposeX1为true情况下各个维度表示：(batch, k, m)，batch可不存在。</li>
          </ul>
        </td>
        <td>FLOAT8_E4M3FN、FLOAT8_E5M2</td>
        <td>ND</td>
        <td>2-6</td>
        <td>✓</td>
    </tr>
    <tr>
        <td>x2(aclTensor*)</td>
        <td>输入</td>
        <td>公式中的输入x2。</td>
        <td>
          <ul>
              <li>在transposeX2为true情况下各个维度表示：(batch, k1, n1, n0, k0)，batch可不存在，k0 = 32， n0 = 16。</li>
              <li>在transposeX2为false情况下各个维度表示：(batch, n1, k1, k0, n0)，batch可不存在，k0 = 16， n0 = 32。</li>
              <li>x1 shape中的k和x2 shape中的k1需要满足ceil(k / k0) = k1，<br>x2 shape中的n1与out的n需要满足ceil(n / n0) = n1。</li>
          </ul>
        </td>
        <td>FLOAT8_E4M3FN、FLOAT8_E5M2</td>
        <td>NZ</td>
        <td>4-8</td>
        <td>✓</td>
    </tr>
    <tr>
        <td>x1Scale(aclTensor*)</td>
        <td>可选输入</td>
        <td>可选的量化参数，公式中的输入x1Scale。</td>
        <td>
          <ul>     
              <li>x1Scale是FLOAT8_E8M0时，x1Scale为3维，各个维度表示：transposeX1为false时为(m, ceil(k / 64), 2)，transposeX1为true时为(ceil(k / 64), m, 2)。</li>
          </ul>
        </td>
        <td>FLOAT8_E8M0</td>
        <td>ND</td>
        <td>1、3</td>
        <td>-</td>
    </tr>
    <tr>
        <td>x2Scale(aclTensor*)</td>
        <td>输入</td>
        <td>表示量化参数，公式中的输入x2Scale。</td>
        <td>
          <ul>     
              <li>x2Scale是FLOAT8_E8M0时，x2Scale为3维，各个维度表示：transposeX2为false时为(ceil(k / 64), n, 2)，transposeX2为true时为(n, ceil(k / 64), 2)。</li>
              <li>x2Scale是其他 dtype 时，shape是1维(t, )，t = 1或n，其中n与x2的n一致。</li>
              <li>当x1、x2的数据类型为HIFLOAT8且x2为NZ格式时，x2Scale仅支持UINT64、INT64。</li>
              <li>当原始输入类型不满足<a href="#约束说明">约束说明</a>中组合时，需提前调用TransQuantParamV2算子的aclnn接口来将scale转成INT64、UINT64数据类型。</li>
          </ul>
        </td>
        <td>FLOAT8_E8M0</td>
        <td>ND</td>
        <td>1、3</td>
        <td>-</td>
    </tr>
    <tr>
        <td>biasoOptional(aclTensor*)</td>
        <td>输入</td>
        <td>可选参数，公式中的输入bias。</td>
        <td>
          <ul>
              <li>shape支持1维(n, )或3维(batch, 1, n)，n与x2的n一致。</li>
              <li>当out的shape为2、4、5、6维时，bias的shape只支持1维(n, )。</li>
          </ul>
        </td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>1、3</td>
        <td>-</td>
    </tr>
    <tr>
        <td>transposeX1(bool)</td>
        <td>输入</td>
        <td>表示x1的输入shape是否包含transpose。</td>
        <td>-</td>
        <td>BOOL</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>transposeX2(bool)</td>
        <td>输入</td>
        <td>表示x2的输入shape是否包含transpose。</td>
        <td>-</td>
        <td>BOOL</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>groupSize(int64_t)</td>
        <td>输入</td>
        <td>用于输入m、n、k方向上的量化分组大小。</td>
        <td>
            由3个方向的groupSizeM，groupSizeN，groupSizeK三个值拼接组成，每个值占16位，共占用int64_t类型groupSize的低48位（高16位的数值无效），计算公式见表格下方公式一。不支持groupSize的场景，传入0。
        </td>
        <td>INT64</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>activationType(char*)</td>
        <td>输入</td>
        <td>激活的类型。</td>
        <td>
            支持{"gelu_tranh", "gelu_erf"}
        </td>
        <td>INT64</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>quantMode(char*)</td>
        <td>输入</td>
        <td>量化的模式。</td>
        <td>
            支持{"mx"}
        </td>
        <td>INT64</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>roundMode(char*)</td>
        <td>输入</td>
        <td>表示数据转换的模式，对应公式中的round_mode。</td>
        <td><ul><li>当dstType为40/41时，支持{"rint", "floor", "round"}。</li><li>当dstType为36/35时，仅支持{"rint"}。</li><li>传入空指针时，采用"rint"模式。</li></ul></td>
        <td>STRING</td>
        <td>ND</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>scaleAlg(int64_t)</td>
        <td>输入</td>
        <td>表示mxscaleOut的计算方法，对应公式中的scaleAlg。</td>
        <td><ul><li>支持取值0、1和2，取值为0代表场景1，为1代表场景2，为2代表场景3。</li><li>当dstType为FLOAT4_E1M2时仅支持取值为0；当dstType为FLOAT4_E2M1时仅支持取值为0和2；当dstType为FLOAT8时仅支持取值为0和1。</li></ul></td>
        <td>INT64</td>
        <td>ND</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>dstTypeMax(double)</td>
        <td>输入</td>
        <td>表示maxType的取值，对应公式中的Amax(DType)。</td>
        <td><ul><li>支持取值0.0和6.0-12.0，取值为0.0代表Amax(DType)为量化结果数据类型的最大值；取值为6.0-12.0代表Amax(DType)为传入值。仅支持在FP4E2M1和blocksize取32时设置该值</li></ul></td>
        <td>DOUBLE</td>
        <td>ND</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>yOut(aclTensor*)</td>
        <td>输出</td>
        <td>表示输入x量化后的对应结果，对应公式中的Pi和di。</td>
        <td><ul><li>shape和输入x一致。</li></ul></td>
        <td>FLOAT8_E4M3FN、FLOAT8_E5M2</td>
        <td>ND</td>
        <td>1-7</td>
        <td>√</td>
      </tr>
      <tr>
        <td>yScaleOut(aclTensor*)</td>
        <td>输出</td>
        <td>表示每个分组对应的量化尺度，对应公式中的mxscale和Sb。</td>
        <td><ul><li>shape在axis轴上为x对应轴的值除以blocksize向上取整，并对其进行偶数pad，pad填充值为0。</li><li>当axis为非尾轴时，mxscaleOut输出需要对每两行数据进行交织处理。</li></ul></td>
        <td>FLOAT8_E8M0</td>
        <td>ND</td>
        <td>1-8</td>
        <td>√</td>
      </tr>
      <tr>
        <td>workspaceSize(uint64_t)</td>
        <td>输出</td>
        <td>返回需要在Device侧申请的workspace大小。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>executor(aclOpExecutor*)</td>
        <td>输出</td>
        <td>返回op执行器，包含了算子计算流程。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
    </tbody></table>

  - 公式一：

    $$
    groupSize = groupSizeK | groupSizeN << 16 | groupSizeM << 32
    $$

    <details>
    <summary><term>Ascend 950PR/Ascend 950DT</term></summary>
    - x2支持最后两根轴转置情况下的[非连续的Tensor](../../../docs/zh/context/非连续的Tensor.md)，其他场景的[非连续的Tensor](../../../docs/zh/context/非连续的Tensor.md)不支持。
    - 支持groupSize传非0。
    </details>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

    第一段接口完成入参校验，出现以下场景时报错：

    <table style="table-layout: fixed; width: 1149px"><colgroup>
    <col style="width: 291px">
    <col style="width: 135px">
    <col style="width: 723px">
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
      <td>传入的x1、x2、x2Scale或out是空指针。</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>x1、x2、bias、x1Scale、x2Scale、x2Offset或out的数据类型和数据格式不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>x1、x2、bias、x1Scale、x2Scale、x2Offset或out的shape不满足校验条件。</td>
    </tr>
    <tr>
      <td>x1、x2、bias、x1Scale、x2Scale、x2Offset或out是空tensor。</td>
    </tr>
    <tr>
        <td>输入的yScale、x1Offset和yOffset不是nullptr并且不是空tensor。</td>
    </tr>
    <tr>
        <td>传入的groupSize不满足校验条件。</td>
    </tr>
    </tbody>
    </table>

## aclnnQuantMatmulActivationQuantWeightNz

- **参数说明：**

    <table style="table-layout: fixed; width: 1151px"><colgroup>
    <col style="width: 184px">
    <col style="width: 134px">
    <col style="width: 833px">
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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnQuantMatmulWeightNzGetWorkspaceSize获取。</td>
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

- 确定性说明：
  - aclnnQuantMatmulWeightNz默认确定性实现。


<details>
<summary><term>Ascend 950PR/Ascend 950DT</term></summary>

  - 支持调用本接口前，通过[aclnnTransMatmulWeight](https://gitcode.com/cann/ops-math/blob/master/conversion/trans_data/docs/aclnnTransMatmulWeight.md)或[aclnnNpuFormatCast](https://gitcode.com/cann/ops-math/blob/master/conversion/npu_format_cast/docs/aclnnNpuFormatCast.md)对format为ND的x2处理得到NZ格式，在使用时必须使用0来填充以防引入脏数据。

- **mx量化场景约束：**
  <a id="mx量化"></a>
    - 输入和输出支持以下数据类型组合：
  <a id="输入和输出支持以下数据类型组合mx"></a>

      | x1            | x2            | x1Scale     | x2Scale     | x2Offset | yScale | bias         | out                         |
      |---------------| ------------- | ----------- | ----------- | -------- | ------ | -------------| --------------------------- |
      | FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT8_E8M0 | null     | null   | null/FLOAT32 | FLOAT16/BFLOAT16/FLOAT32    |
      | FLOAT4_E2M1 | FLOAT4_E2M1 | FLOAT8_E8M0 | FLOAT8_E8M0 | null     | null   | null/FLOAT32 | FLOAT16/BFLOAT16/FLOAT32    |
                               
    - x1数据类型、x2数据类型、x1、x2、x1Scale、x2Scale和groupSize的取值关系：

      |量化类型|x1数据类型|x2数据类型|x1 shape|x2 shape|x1Scale shape|x2Scale shape|bias shape|yScale shape|[groupSizeM, groupSizeN, groupSizeK]|groupSize|
      |-------|--------|--------|--------|--------|-------------|-------------|------------|---------------------------------------|--|--|
      |mx 全量化|FLOAT8_E4M3FN|FLOAT8_E4M3FN|<li>非转置：(batch, m, k)</li>|<li>非转置：(batch, k, n)</li><li>转置：(batch, n, k)</li>|<li>非转置：(m, ceil(k / 64), 2)</li>|<li>非转置：(ceil(k / 64), n, 2)</li><li>转置：(n, ceil(k / 64), 2)</li>|(n,)或(batch, 1, n)|null|[1, 1, 32]|4295032864|
      |mx 全量化|FLOAT4_E2M1|FLOAT4_E2M1|<li>非转置：(batch, m, k)</li>|<li>非转置：(batch, k, n)</li><li>转置：(batch, n, k)</li>|<li>非转置：(m, ceil(k / 64), 2)</li>|<li>非转置：(ceil(k / 64), n, 2)</li><li>转置：(n, ceil(k / 64), 2)</li>|(n,)或(batch, 1, n)|null|[1, 1, 32]|4295032864|

    - mx全量化场景下，当x1与x2数据类型为FLOAT8_E4M3FN/FLOAT4_E2M1时，x1和x1Scale的转置属性需要保持一致，x2和x2Scale的转置属性需要保持一致。
    - mx全量化场景下，当x1与x2数据类型为FLOAT4_E2M1时，需满足以下条件：
      - x1和x2的内轴必须为偶数，且k必须大于2。
      - transposeX1必须为false。
      - 当transposeX2为false时，n必须大于2。
      - 当transposeX2为true时，n必须大于1。
</details>  

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。

```cpp
// 创建输入tensor
aclTensor* x1 = CreateAclTensor({128, 512}, ACL_FLOAT8_E4M3FN);
aclTensor* x2 = CreateAclTensor({512, 1024}, ACL_FLOAT8_E4M3FN);
aclTensor* x1_scale = CreateAclTensor({128, 16}, ACL_FLOAT8_E8M0);  // K/32
aclTensor* x2_scale = CreateAclTensor({16, 1024}, ACL_FLOAT8_E8M0); // K/32

// 创建输出tensor
aclTensor* y = CreateAclTensor({128, 1024}, ACL_FLOAT8_E4M3FN);
aclTensor* y_scale = CreateAclTensor({128, 32}, ACL_FLOAT8_E8M0);   // N/32

// 设置属性
bool transposeX1 = false;
bool transposeX2 = true;
char activationType[] = "gelu_tanh";
int64_t axis = -1;
char roundMode[] = "rint";
int64_t scaleAlg = 0;  // OCP
double dstTypeMax = 6.0;

// 获取workspace大小
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnStatus status = QuantMatmulActivationQuantGetWorkspaceSize(
    x1, x2, x1_scale, x2_scale, nullptr,
    transposeX1, transposeX2, activationType,
    axis, roundMode, scaleAlg, dstTypeMax,
    y, y_scale, &workspaceSize, &executor);

// 分配workspace
void* workspace = nullptr;
aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_ONLY);

// 执行算子
aclrtStream stream;
aclrtCreateStream(&stream);
QuantMatmulActivationQuant(workspace, workspaceSize, executor, stream);
aclrtSynchronizeStream(stream);

// 清理资源
aclrtFree(workspace);
aclrtDestroyStream(stream);
```