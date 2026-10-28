# aclnnQuantMatmulActivationQuantWeightNz

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：融合量化的矩阵乘、激活以及动态量化计算。当前支持激活为GELU（tanh/erf）、SwiGLU及SiLU，量化模式为MX [量化模式](../../../docs/zh/context/quant_mode_introduction.md)。最小支持输入维度为2维，最大支持输入维度为6维。相似接口有aclnnMm（仅支持2维Tensor作为输入的矩阵乘）和aclnnBatchMatMul（仅支持三维的矩阵乘，其中第一维是Batch维度），本接口在其他接口的基础上融合了激活及动态MX量化，提高硬件计算效率。

激活类型、FP8/FP4、ND/WeightNZ及转置组合的支持范围见[激活能力对照表](../README.md#激活能力对照表)，本接口对应其中的WeightNZ行。

- 计算公式：

  <!-- npu="950" id7 -->
  - <term>Ascend 950PR&950DT系列产品</term>：

    支持MX[量化模式](../../../docs/zh/context/quant_mode_introduction.md)，不同量化模式对应的输入输出数据类型组合参见[约束说明](#约束说明)。

    <details>

    <summary><strong>QuantMatmul MX量化模式</strong></summary>

      $$
      matmulOut[m,n] = \sum_{j=0}^{kLoops-1} x1Scale[m,j]\,x2Scale[j,n]\!\sum_{k=j\cdot gsK}^{\min((j+1)\cdot gsK,K)-1} x1[m,k]x2[k,n]+bias[n]
      $$

      其中，gsM、gsN、gsK分别为groupSizeM、groupSizeN、groupSizeK，当前取值为[1,1,32]；kLoops=ceil(K/gsK)。公式省略batch下标，x1、x2表示按转置状态解释后的矩阵，每32个K轴元素对应一个scale，相邻两个scale合并存储在末维2中。矩阵乘及bias相加得到FP32结果；bias未传入时取0，三维bias按对应batch取值。

    </details>

    <details>

    <summary><strong>激活计算公式</strong></summary>

      - GELU（tanh，高性能近似）：

        $$
        activationOut=0.5 * matmulOut * (1 + tanh( \sqrt{2 / \pi} * (matmulOut + 0.044715 * matmulOut^{3})))
        $$

      - GELU（erf）：

        $$
        activationOut=GELU(matmulOut)=0.5 * matmulOut * (1 + erf(matmulOut / \sqrt{2}))
        $$

      - SwiGLU：原始N必须为正数且是64的倍数，先在完整FP32矩阵乘结果上加bias，再沿尾轴按`matmulOut=[gate | linear]`等分：

        $$
        activationOut=SiLU(gate) * linear
        $$

        激活结果以RNE舍入为BF16后执行MX量化。

      - SiLU：逐元素计算`SiLU(matmulOut)`（`SiLU(x) = x * sigmoid(x)`），结果以RNE舍入为BF16后执行MX量化，输出保留原始N列。

    </details>

    <details>

    <summary><strong>动态量化计算公式</strong></summary>

      所有激活结果均先按就近取偶数（RNE）舍入为BF16，再沿尾轴按32个元素分组；最后一组不足32个元素时补0参与计算。对一组$V_i$，令$a=\max_i|V_i|$。下列公式用于$a>0$且有限的情况，零值和特殊值处理见本节末尾。

      $$
      V_i=\operatorname{BF16}_{RNE}(activationOut_i),\qquad
      p=\lfloor\log_2 a\rfloor
      $$

      - 场景1，当`scaleAlg=0`时，使用OCP共享指数算法：

        $$
        shared\_exp=\max(-127,p-emax),\qquad mxscale=2^{shared\_exp}
        $$

        emax为目标数据类型最大有限值的无偏指数：

        | DataType | emax |
        | :---: | :---: |
        | FLOAT4_E2M1 | 2 |
        | FLOAT8_E4M3FN | 8 |
        | FLOAT8_E5M2 | 15 |

      - 场景2，当`scaleAlg=1`时，仅支持FP8，使用BLAS缩放算法：
        - 以目标类型最大有限值$F_{max}$计算块缩放因子。FLOAT8_E4M3FN的$F_{max}=448$，FLOAT8_E5M2的$F_{max}=57344$。

          $$
          S_{fp32}=\operatorname{FP32}\left(a\cdot\operatorname{FP32}(1/F_{max})\right)
          $$

        - 将缩放因子的指数向上取整，得到E8M0可表示的scale：

          $$
          shared\_exp=\max(-127,\lceil\log_2 S_{fp32}\rceil),\qquad
          mxscale=2^{shared\_exp}
          $$

      - 场景3，当`scaleAlg=2`时，仅支持FLOAT4_E2M1。令$d$为`dstTypeMax`的FP32值，传入0时取$d=6$：
        - 当$d=6$或$d=7$时（包括`dstTypeMax=0`），按严格大于阈值的条件决定指数是否加1；等于阈值时不进位：

          $$
          shared\_exp=\max\left(-127,
          \begin{cases}
          p-1, & a>d\cdot 2^{p-2}\\
          p-2, & a\le d\cdot 2^{p-2}
          \end{cases}\right),\qquad mxscale=2^{shared\_exp}
          $$

        - 当$d$为[6,12]内的其他值时，按指定的$d$计算块缩放因子，再将指数向上取整：

          $$
          S_{fp32}=\operatorname{FP32}\left(a\cdot\operatorname{FP32}(1/d)\right),\qquad
          shared\_exp=\max(-127,\lceil\log_2 S_{fp32}\rceil),\qquad
          mxscale=2^{shared\_exp}
          $$

      上述场景均使用同组的mxscale量化各元素。FP8在FP32中归一化；FP4在归一化后还需按RNE舍入为BF16，再按`roundMode`转换：

      $$
      U_i=\begin{cases}
      \operatorname{FP32}(V_i/mxscale), & \text{FP8}\\
      \operatorname{BF16}_{RNE}(V_i/mxscale), & \text{FP4}
      \end{cases},\qquad
      P_i=\operatorname{Cast}_{D,\,\mathrm{roundMode}}(U_i)
      $$

      $D$为输出数据类型。$P_i$按原位置写入`yOut`；第j组的mxscale写入`yScaleOut[...,m,j//2,j%2]`，无需调用者再做交织处理。

      - scale使用E8M0编码，有限值$2^e$的字节编码为$e+127$；编码0表示$2^{-127}$，不是数值0。
      - 全零组的量化结果为0，scale写入编码0；为凑齐scale末维2而补出的槽位也写入编码0。
      - $S_{fp32}=0$时，共享指数取-127。OCP及场景3中$d\in\{6,7\}$的路径在scale编码为0时，将该组量化结果置0。
      - 含NaN或Inf的组，scale写入编码255（NaN）。

    </details>

    FP8输出的`scaleAlg=0`使用OCP共享指数算法，与[DynamicMxQuant](../../../quant/dynamic_mx_quant/docs/aclnnDynamicMxQuant.md)、[SwigluMxQuant](../../../quant/swiglu_mx_quant/docs/aclnnSwigluMxQuant.md)的OCP语义一致，不会根据目标FP8最大有限值额外上调scale；归一化结果位于FP8表示边界外时，输出由底层FP8类型转换语义决定。`scaleAlg=1`使用BLAS算法，按目标FP8最大有限值计算scale并将E8M0指数向上取整，可降低边界值量化溢出的风险。输入可能触及FP8表示边界且业务要求有限输出时，建议使用`scaleAlg=1`。

  <!-- end id7 -->

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnQuantMatmulActivationQuantWeightNz"接口执行计算。

```cpp
aclnnStatus aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize(
  const aclTensor *x1,
  const aclTensor *x2,
  const aclTensor *x1ScaleOptional,
  const aclTensor *x2Scale,
  const aclTensor *biasOptional,
  bool             transposeX1,
  bool             transposeX2,
  int64_t          groupSize,
  char            *activationType,
  char            *quantMode,
  char            *roundMode,
  int64_t          scaleAlg,
  double           dstTypeMax,
  aclTensor       *yOut,
  aclTensor       *yScaleOut,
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

- **参数说明**

  所有Tensor的数据均位于Device侧。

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
            <li>支持<a href="../../../docs/zh/context/non_contiguous_tensor.md">非连续的Tensor</a>，接口会进行连续化处理。</li>
            <li>transposeX1为false情况下x1各个维度表示：（batch, m, k），batch可不存在。</li>
            <li>transposeX1为true情况下x1各个维度表示：（batch, k, m），batch可不存在。</li>
            <li>当x1、x2、y的数据类型均为FLOAT4_E2M1时（MXFP4场景），x1不支持转置，即transposeX1不能为true。</li>
            <li>activationType为"swiglu"或"silu"时，x1不支持转置；FP8的"gelu_tanh"和"gelu_erf"支持x1转置。限制按转置视图处理后的状态判断。</li>
          </ul>
        </td>
        <td>FLOAT8_E4M3FN、FLOAT8_E5M2、FLOAT4_E2M1</td>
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
            <li>逻辑shape为2-6维，NZ存储shape为4-8维，两者须分别设置。</li>
            <li>transposeX2为false时逻辑shape为(batch, k, n)，为true时为(batch, n, k)，batch可不存在。</li>
            <li>NZ存储shape、数据补齐及stride要求见约束说明。</li>
            <li>可使用aclnnCalculateMatmulWeightSizeV2接口以及aclnnTransMatmulWeight接口完成输入Format从ND到NZ格式的转换。</li>
          </ul>
        </td>
        <td>FLOAT8_E4M3FN、FLOAT4_E2M1</td>
        <td>FRACTAL_NZ</td>
        <td>逻辑2-6；存储4-8</td>
        <td>✓</td>
      </tr>
      <tr>
        <td>x1ScaleOptional</td>
        <td>输入</td>
        <td>公式中的输入x1Scale。</td>
        <td>
          <ul>
            <li>当前MX模式必须传入，不支持nullptr或空Tensor。</li>
            <li>shape为(batch_x1, m, ceil(k / 64), 2)；transposeX1为true时为(batch_x1, ceil(k / 64), m, 2)。batch_x1须与x1的batch维逐维一致，可不存在。</li>
          </ul>
        </td>
        <td>FLOAT8_E8M0</td>
        <td>ND</td>
        <td>3-7</td>
        <td>✓</td>
      </tr>
      <tr>
        <td>x2Scale</td>
        <td>输入</td>
        <td>表示量化参数，公式中的输入x2Scale。</td>
        <td>
          <ul>
            <li>必须传入，不支持nullptr或空Tensor。</li>
            <li>shape为(batch_x2, ceil(k / 64), n, 2)；transposeX2为true时为(batch_x2, n, ceil(k / 64), 2)。batch_x2须与x2的batch维逐维一致，可不存在。</li>
          </ul>
        </td>
        <td>FLOAT8_E8M0</td>
        <td>ND</td>
        <td>3-7</td>
        <td>✓</td>
      </tr>
      <tr>
        <td>biasOptional</td>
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
        <td>输入</td>
        <td>用于输入m、n、k方向上的量化分组大小。</td>
        <td>仅支持0或4295032864，均表示[groupSizeM, groupSizeN, groupSizeK]=[1,1,32]。非零值的编码见公式一，高16位必须为0。</td>
        <td>INT64</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>activationType</td>
        <td>输入</td>
        <td>激活的类型。</td>
        <td>非空字符串，支持{"gelu_tanh", "gelu_erf", "swiglu", "silu"}。</td>
        <td>STRING</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>quantMode</td>
        <td>输入</td>
        <td>量化的模式。</td>
        <td>非空字符串，支持{"mx"}。</td>
        <td>STRING</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>roundMode</td>
        <td>输入</td>
        <td>表示数据转换的舍入模式，对应公式中的roundMode。</td>
        <td>
          <ul>
            <li>必须为非空字符串。</li>
            <li>当yOut的数据类型为FLOAT4_E2M1时，支持{"rint", "floor", "round"}。</li>
            <li>当yOut的数据类型为FLOAT8_E4M3FN/FLOAT8_E5M2时，仅支持{"rint"}。</li>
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
        <td>表示yScaleOut的计算方法，对应公式中的scaleAlg。</td>
        <td>
          <ul>
            <li>支持取值0、1、2，取值为0代表场景1，为1代表场景2，为2代表场景3。</li>
            <li>当yOut的数据类型为FLOAT4_E2M1时仅支持取值为0和2。</li>
            <li>当yOut的数据类型为FLOAT8_E4M3FN/FLOAT8_E5M2时支持取值为0和1。</li>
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
        <td>场景3中用于计算scale的目标范围上限，对应公式中的d。</td>
        <td>
          <ul>
            <li>当scaleAlg为0或1时，dstTypeMax必须为0.0。</li>
            <li>当scaleAlg为2时，dstTypeMax支持取值0.0和6.0-12.0。取值为0.0等价于6.0；取值为[6.0,12.0]内的有限值时使用指定值。</li>
          </ul>
        </td>
        <td>DOUBLE</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
            <tr>
        <td>yOut</td>
        <td>输出</td>
        <td>公式中的输出y，动态量化后的矩阵乘及激活计算结果。</td>
        <td>
          <ul>
            <li>不支持空Tensor。</li>
            <li>GELU和SiLU场景shape和矩阵乘计算结果一致，为(batch, m, n)；SwiGLU场景为(batch, m, n/2)。batch可不存在。</li>
          </ul>
        </td>
        <td>FLOAT8_E4M3FN、FLOAT8_E5M2、FLOAT4_E2M1</td>
        <td>ND</td>
        <td>2-6</td>
        <td>✓</td>
      </tr>
      <tr>
        <td>yScaleOut</td>
        <td>输出</td>
        <td>动态量化后每个分组对应的量化尺度。</td>
        <td>
          <ul>
            <li>不支持空Tensor。</li>
            <li>每32个输出元素对应一个scale；scale个数补齐为偶数，补出的槽位写入E8M0编码0（表示2的-127次幂）。</li>
            <li>第j个scale存储于yScaleOut[..., m, j/2, j%2]，其中j/2为整数除法，无需调用者再做交织处理。</li>
            <li>GELU和SiLU场景shape为(batch, m, ceil(n/64), 2)；SwiGLU场景shape为(batch, m, ceil((n/2)/64), 2)。batch可不存在。</li>
          </ul>
        </td>
        <td>FLOAT8_E8M0</td>
        <td>ND</td>
        <td>3-7</td>
        <td>✓</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>输出</td>
        <td>返回需要在Device侧申请的workspace大小。</td>
        <td>不可为nullptr。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td style="white-space: nowrap">executor</td>
        <td>输出</td>
        <td>返回op执行器，包含了算子计算流程。</td>
        <td>不可为nullptr。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
  </tbody></table>

  - 注：当前MX模式的x1ScaleOptional和x2Scale必须提供；仅biasOptional允许为空指针。

  - 公式一：<a name='f1'></a>

    $$
    groupSize = groupSizeK\;|\;(groupSizeN\ll16)\;|\;(groupSizeM\ll32)
    $$

    - x2支持最后两根轴转置情况下的[非连续的Tensor](../../../docs/zh/context/non_contiguous_tensor.md)，其他场景的[非连续的Tensor](../../../docs/zh/context/non_contiguous_tensor.md)不支持。
    - groupSize仅支持0或4295032864。

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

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
        <td>传入的x1、x2、x1ScaleOptional、x2Scale、yOut、yScaleOut、workspaceSize或executor是空指针。</td>
      </tr>
      <tr>
        <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
        <td rowspan="4">161002</td>
        <td>x1、x2、biasOptional、x1ScaleOptional、x2Scale、yOut或yScaleOut的数据类型和数据格式不在支持的范围之内。</td>
      </tr>
      <tr>
        <td>x1、x2、biasOptional、x1ScaleOptional、x2Scale、yOut或yScaleOut的shape不满足校验条件。</td>
      </tr>
      <tr>
        <td>x1、x2、biasOptional、x1ScaleOptional、x2Scale、yOut或yScaleOut是空tensor。</td>
      </tr>
      <tr>
        <td>activationType、quantMode、roundMode为空，或属性取值及组合不满足约束。</td>
      </tr>
    </tbody></table>

## aclnnQuantMatmulActivationQuantWeightNz

- **参数说明**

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

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性计算：
  - aclnnQuantMatmulActivationQuantWeightNz默认确定性实现。

- **公共约束：**
  <a id="公共约束"></a>

  - 不支持空Tensor。所有维度必须为已知正整数；x1、x2的每个逻辑维度及广播后的batch维乘积不超过$2^{32}-1$，激活前输出元素数不超过$2^{63}-1$。
  - x1、x2的batch维右对齐广播；输入scale的batch维必须与对应矩阵逐维一致，不能单独广播。下文batch_max表示广播后的batch维。
  - x1仅支持ND格式，x2仅支持NZ格式。
  - 当k或n为1时，无法使用weightNz特性，本接口不支持此种场景。
  - 支持调用本接口前，通过[aclnnTransMatmulWeight](https://gitcode.com/cann/ops-math/blob/master/conversion/trans_data/docs/aclnnTransMatmulWeight.md)或[aclnnNpuFormatCast](https://gitcode.com/cann/ops-math/blob/master/conversion/npu_format_cast/docs/aclnnNpuFormatCast.md)对format为ND的x2处理得到NZ格式，在使用时必须使用0来填充以防引入脏数据。
  - transposeX1为false时x1的shape：(batch, m, k)。transposeX1为true时x1的shape：(batch, k, m)。其中batch代表前0~4维，0维表示batch不存在。
  - transposeX2为false时x2的逻辑shape为(batch, k, n)，NZ存储shape为(batch, ceil(n/C0), ceil(k/16), 16, C0)；为true时逻辑shape为(batch, n, k)，存储shape为(batch, ceil(k/C0), ceil(n/16), 16, C0)。FLOAT8_E4M3FN的C0=32，FLOAT4_E2M1的C0=64，均以逻辑元素计数。batch表示前0~4维，须与存储shape的batch维逐维一致。
  - NZ存储shape须逐维匹配上述布局，补齐区域填0。FP8的存储字节数为存储shape各维乘积；FP4为该乘积除以2。
  - 对逻辑尾轴[R,C]，x2的矩阵stride仅支持[C,1]或转置视图的[1,R]；batch stride须与NZ存储布局一致。
  - FP8 GELU支持x1转置；FP4 GELU、SwiGLU和SiLU不支持x1转置。
  - 上述shape按连续布局描述。x1、x2也支持最后两轴的转置视图：接口根据shape和stride恢复连续视图，并翻转对应的transposeX1/transposeX2；转置限制按处理后的状态判断。仅当最后两维均为1时，不根据stride翻转标记。
  - x1ScaleOptional、x2Scale的布局必须分别与x1、x2一致；scale转置视图交换倒数第3、倒数第2轴，末维2保持不变。
  - x1支持[非连续的Tensor](../../../docs/zh/context/non_contiguous_tensor.md)，接口会进行连续化处理。
  - x2支持最后两根轴转置情况下的[非连续的Tensor](../../../docs/zh/context/non_contiguous_tensor.md)，其他场景的[非连续的Tensor](../../../docs/zh/context/non_contiguous_tensor.md)不支持。
  - 当x1数据类型为FLOAT8_E5M2时，x2数据类型必须为FLOAT8_E4M3FN。
  - bias相关约束：
    - 可选参数，支持传入nullptr；传入时不支持空Tensor。
    - 数据类型必须为FLOAT32。
    - shape支持1维(n,)；仅在输出为三维时支持(batch, 1, n)，batch必须等于广播后的batch大小，n与x2的n一致。
    - 当y的shape为2、4、5、6维时，bias的shape只支持1维(n,)。
  - groupSize相关约束：
    - 仅在MX[量化模式](../../../docs/zh/context/quant_mode_introduction.md)中生效。
    - groupSize为0或4295032864时，均使用[1,1,32]分组。非零值按下式编码，高16位必须为0，各分组值以int64_t参与移位。

    $$
    groupSize = groupSizeK\;|\;(groupSizeN\ll16)\;|\;(groupSizeM\ll32)
    $$

  - y的shape支持2~6维。GELU和SiLU场景为(batch, m, n)，SwiGLU场景为(batch, m, n/2)；batch可不存在，m与x1的m一致，原始n与x2的n一致。

  <details>
    <summary><strong>MX量化场景约束：</strong></summary>
    <a id="MX量化"></a>

    - 输入和输出支持以下数据类型组合：
    <a id="输入和输出支持以下数据类型组合MX"></a>

        | x1            | x2            | x1Scale     | x2Scale     | bias         | y                         | yScale      |
        |---------------|---------------|-------------|-------------|--------------|---------------------------|-------------|
        | FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT8_E4M3FN             | FLOAT8_E8M0 |
        | FLOAT8_E5M2   | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT8_E5M2               | FLOAT8_E8M0 |
        | FLOAT4_E2M1   | FLOAT4_E2M1   | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT4_E2M1               | FLOAT8_E8M0 |

    - GELU、SwiGLU和SiLU场景的y数据类型都必须与x1一致；SwiGLU和SiLU仅支持上述FP8组合，不支持MXFP4。

    - x1数据类型、x2数据类型、x1、x2、x1Scale、x2Scale和groupSize的取值关系。为统一表示输出宽度，令h=n（GELU和SiLU）或h=n/2（SwiGLU）：

        |量化类型|x1数据类型|x2数据类型|x1 shape|x2 shape|x1Scale shape|x2Scale shape|bias shape|yScale shape|[gsM, gsN, gsK]|groupSize|
        |-------|--------|--------|--------|--------|-------------|-------------|------------|---------------------------------------|--|--|
        |MX全量化|FLOAT8_E4M3FN|FLOAT8_E4M3FN|<li>非转置：(batch_x1, m, k)</li><li>转置：(batch_x1, k, m)</li>|<li>非转置：(batch_x2, k, n)</li><li>转置：(batch_x2, n, k)</li>|<li>非转置：(batch_x1, m, ceil(k / 64), 2)</li><li>转置：(batch_x1, ceil(k / 64), m, 2)</li>|<li>非转置：(batch_x2, ceil(k / 64), n, 2)</li><li>转置：(batch_x2, n, ceil(k / 64), 2)</li>|(n,)或(batch_max, 1, n)|(batch_max, m, ceil(h / 64), 2)|[1, 1, 32]|0或4295032864|
        |MX全量化|FLOAT8_E5M2|FLOAT8_E4M3FN|<li>非转置：(batch_x1, m, k)</li><li>转置：(batch_x1, k, m)</li>|<li>非转置：(batch_x2, k, n)</li><li>转置：(batch_x2, n, k)</li>|<li>非转置：(batch_x1, m, ceil(k / 64), 2)</li><li>转置：(batch_x1, ceil(k / 64), m, 2)</li>|<li>非转置：(batch_x2, ceil(k / 64), n, 2)</li><li>转置：(batch_x2, n, ceil(k / 64), 2)</li>|(n,)或(batch_max, 1, n)|(batch_max, m, ceil(h / 64), 2)|[1, 1, 32]|0或4295032864|
        |MX全量化|FLOAT4_E2M1|FLOAT4_E2M1|<li>非转置：(batch_x1, m, k)</li>|<li>非转置：(batch_x2, k, n)</li><li>转置：(batch_x2, n, k)</li>|<li>非转置：(batch_x1, m, ceil(k / 64), 2)</li>|<li>非转置：(batch_x2, ceil(k / 64), n, 2)</li><li>转置：(batch_x2, n, ceil(k / 64), 2)</li>|(n,)或(batch_max, 1, n)|(batch_max, m, ceil(h / 64), 2)|[1, 1, 32]|0或4295032864|

    - 注：上表使用逻辑shape，gsM、gsK和gsN分别表示groupSizeM、groupSizeK和groupSizeN。三维bias仅在输出为三维时支持。FP8的x1转置仅适用于GELU，SwiGLU和SiLU不支持。
    - MX量化场景下，x1和x1Scale的转置属性需要保持一致，x2和x2Scale的转置属性需要保持一致。
    - SwiGLU和SiLU场景约束：
      - 仅支持MXFP8，x1和y支持FLOAT8_E4M3FN/FLOAT8_E5M2，WeightNZ x2仅支持FLOAT8_E4M3FN。
      - x1不支持转置，即transposeX1必须为false；x2支持转置和不转置。
      - SwiGLU的原始N必须为正数且是64的倍数；bias按原始N传入，y的N维度为原始N/2。
      - SiLU的原始N须大于1，无额外对齐要求；bias按原始N传入，y保留完整N列，不做N/2 split。
      - scaleAlg仅支持取值0和1，roundMode仅支持{"rint"}。
    - MXFP4场景约束（x1、x2、y数据类型均为FLOAT4_E2M1）：
      - 仅支持GELU，x1不支持转置；K、N均须为偶数。
      - scaleAlg仅支持取值0和2。
      - 当scaleAlg为2时，dstTypeMax支持取值0.0和6.0-12.0。
      - roundMode支持{"rint", "floor", "round"}。
      - x1和x2的内轴必须为偶数，且k必须大于2。
      - y的N维度必须为偶数。
  </details>

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

x1为FLOAT8_E4M3FN，x2为FLOAT8_E4M3FN（NZ格式），x1Scale为FLOAT8_E8M0，x2Scale为FLOAT8_E8M0，激活为GELU（tanh），scaleAlg为0（场景1）。

  ```cpp
  #include <cstdint>
  #include <cstdio>
  #include <iostream>
  #include <memory>
  #include <cmath>
  #include <vector>
  #include "acl/acl.h"
  #include "aclnnop/aclnn_quant_matmul_activation_quant_weight_nz.h"
  #include "aclnnop/aclnn_trans_matmul_weight.h"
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
  int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                      aclDataType dataType, aclTensor** tensor)
  {
      auto size = GetShapeSize(shape) * sizeof(T);
      // 调用aclrtMalloc申请device侧内存
      auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
      // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
      ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
      // 计算连续tensor的strides
      std::vector<int64_t> strides(shape.size(), 1);
      for (int64_t i = shape.size() - 2; i >= 0; i--) {
          strides[i] = shape[i + 1] * strides[i + 1];
      }
      // 调用aclCreateTensor接口创建aclTensor
      *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                                shape.data(), shape.size(), *deviceAddr);
      CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return -1);
      return 0;
  }
  void Finalize(int32_t deviceId, aclrtStream stream)
  {
      aclrtDestroyStream(stream);
      aclrtResetDevice(deviceId);
      aclFinalize();
  }

  template <typename T>
  int CreateAclTensorX2(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                        aclDataType dataType, aclTensor** tensor)
  {
      auto size = static_cast<uint64_t>(GetShapeSize(shape));

      const aclIntArray* mat2Size = aclCreateIntArray(shape.data(), shape.size());
      std::unique_ptr<const aclIntArray, aclnnStatus (*)(const aclIntArray*)> mat2SizePtr(mat2Size, aclDestroyIntArray);
      auto ret = aclnnCalculateMatmulWeightSizeV2(mat2Size, dataType, &size);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnCalculateMatmulWeightSizeV2 failed. ERROR: %d\n", ret); return ret);
      size *= sizeof(T);

      // 调用aclrtMalloc申请device侧内存（对齐后的大小）
      ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
      // 只复制原始ND数据
      auto originalSize = static_cast<size_t>(GetShapeSize(shape) * sizeof(T));
      ret = aclrtMemcpy(*deviceAddr, originalSize, hostData.data(), originalSize, ACL_MEMCPY_HOST_TO_DEVICE);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
      // 清零剩余区域，防止脏数据
      if (size > originalSize) {
          ret = aclrtMemset(static_cast<uint8_t*>(*deviceAddr) + originalSize, size - originalSize, 0, size - originalSize);
          CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemset failed. ERROR: %d\n", ret); return ret);
      }

      // 计算连续tensor的strides
      std::vector<int64_t> strides(shape.size(), 1);
      for (int64_t i = shape.size() - 2; i >= 0; i--) {
          strides[i] = shape[i + 1] * strides[i + 1];
      }

      std::vector<int64_t> storageShape;
      storageShape.push_back(GetShapeSize(shape));

      // 调用aclCreateTensor接口创建aclTensor
      *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                                storageShape.data(), storageShape.size(), *deviceAddr);
      CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return -1);
      return 0;
  }

  int AclnnQuantMatmulWeightNzActivationQuantTest(int32_t deviceId, aclrtStream& stream)
  {
      auto ret = Init(deviceId, &stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
      // 2. 构造输入与输出，需要根据API的接口自定义构造
      int64_t m = 5;
      int64_t k = 64;
      int64_t n = 128;
      bool transposeX1 = false;
      bool transposeX2 = true;
      constexpr int64_t MX_SCALE_BLOCK_SIZE = 64; // scale块对齐大小，用于计算scale shape
      std::vector<int64_t> x1Shape = {m, k};
      std::vector<int64_t> x2Shape = {n, k};
      std::vector<int64_t> x1ScaleShape = {m, (k + MX_SCALE_BLOCK_SIZE - 1) / MX_SCALE_BLOCK_SIZE, 2};
      std::vector<int64_t> x2ScaleShape = {n, (k + MX_SCALE_BLOCK_SIZE - 1) / MX_SCALE_BLOCK_SIZE, 2};
      std::vector<int64_t> outShape = {m, n};
      std::vector<int64_t> outScaleShape = {m, (n + MX_SCALE_BLOCK_SIZE - 1) / MX_SCALE_BLOCK_SIZE, 2};
      void* x1DeviceAddr = nullptr;
      void* x2DeviceAddr = nullptr;
      void* x1ScaleDeviceAddr = nullptr;
      void* x2ScaleDeviceAddr = nullptr;
      void* outDeviceAddr = nullptr;
      void* outScaleDeviceAddr = nullptr;
      aclTensor* x1 = nullptr;
      aclTensor* x2 = nullptr;
      aclTensor* x1Scale = nullptr;
      aclTensor* x2Scale = nullptr;
      aclTensor* bias = nullptr;
      aclTensor* out = nullptr;
      aclTensor* outScale = nullptr;
      std::vector<uint8_t> x1HostData(m * k, 0b00111000);                  // float8_e4m3的1.0
      std::vector<uint8_t> x2HostData(n * k, 0b00111000);                  // float8_e4m3的1.0
      std::vector<uint8_t> x1ScaleHostData(GetShapeSize(x1ScaleShape), 0b01111111); // float8_e8m0的1.0
      std::vector<uint8_t> x2ScaleHostData(GetShapeSize(x2ScaleShape), 0b01111111); // float8_e8m0的1.0
      std::vector<uint8_t> outHostData(m * n, 0);
      std::vector<uint8_t> outScaleHostData(GetShapeSize(outScaleShape), 0);
      // 创建x1 aclTensor
      ret = CreateAclTensor(x1HostData, x1Shape, &x1DeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &x1);
      std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x1TensorPtr(x1, aclDestroyTensor);
      std::unique_ptr<void, aclError (*)(void*)> x1DeviceAddrPtr(x1DeviceAddr, aclrtFree);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      // 创建AI处理器亲和数据排布格式的x2 aclTensor
      ret = CreateAclTensorX2(x2HostData, x2Shape, &x2DeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &x2);
      std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x2TensorPtr(x2, aclDestroyTensor);
      std::unique_ptr<void, aclError (*)(void*)> x2DeviceAddrPtr(x2DeviceAddr, aclrtFree);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      // 创建x1Scale aclTensor
      ret = CreateAclTensor(x1ScaleHostData, x1ScaleShape, &x1ScaleDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &x1Scale);
      std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x1ScaleTensorPtr(x1Scale, aclDestroyTensor);
      std::unique_ptr<void, aclError (*)(void*)> x1ScaleDeviceAddrPtr(x1ScaleDeviceAddr, aclrtFree);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      // 创建x2Scale aclTensor
      ret = CreateAclTensor(x2ScaleHostData, x2ScaleShape, &x2ScaleDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &x2Scale);
      std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x2ScaleTensorPtr(x2Scale, aclDestroyTensor);
      std::unique_ptr<void, aclError (*)(void*)> x2ScaleDeviceAddrPtr(x2ScaleDeviceAddr, aclrtFree);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      // 创建out aclTensor
      ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &out);
      std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> outTensorPtr(out, aclDestroyTensor);
      std::unique_ptr<void, aclError (*)(void*)> outDeviceAddrPtr(outDeviceAddr, aclrtFree);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      // 创建mxscale aclTensor
      ret = CreateAclTensor(outScaleHostData, outScaleShape, &outScaleDeviceAddr, aclDataType::ACL_FLOAT8_E8M0,
                            &outScale);
      std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> outScaleTensorPtr(outScale, aclDestroyTensor);
      std::unique_ptr<void, aclError (*)(void*)> outScaleDeviceAddrPtr(outScaleDeviceAddr, aclrtFree);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      // 3. 调用CANN算子库API，需要修改为具体的Api名称
      uint64_t workspaceSize = 0;
      aclOpExecutor* executor = nullptr;
      // 调用aclnnTransMatmulWeight第一段接口
      ret = aclnnTransMatmulWeightGetWorkspaceSize(x2, &workspaceSize, &executor);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTransMatmulWeightGetWorkspaceSize failed. ERROR: %d\n", ret);
                return ret);
      // 根据第一段接口计算出的workspaceSize申请device内存
      void* workspaceTransAddr = nullptr;
      std::unique_ptr<void, aclError (*)(void*)> workspaceTransAddrPtr(nullptr, aclrtFree);
      if (workspaceSize > 0) {
          ret = aclrtMalloc(&workspaceTransAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
          CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
          workspaceTransAddrPtr.reset(workspaceTransAddr);
      }
      // 调用aclnnTransMatmulWeight第二段接口
      ret = aclnnTransMatmulWeight(workspaceTransAddr, workspaceSize, executor, stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTransMatmulWeight failed. ERROR: %d\n", ret); return ret);

      workspaceSize = 0;
      executor = nullptr;
      int64_t groupSizeValue = 4295032864;
      char activationType[] = "gelu_tanh";
      char quantMode[] = "mx";
      char roundMode[] = "rint";
      ret = aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize(
          x1, x2, x1Scale, x2Scale, bias, transposeX1, transposeX2, groupSizeValue, activationType, quantMode, roundMode,
          0, 0.0, out, outScale, &workspaceSize, &executor);
      CHECK_RET(ret == ACL_SUCCESS,
                LOG_PRINT("aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize failed. ERROR: %d\n", ret);
                return ret);
      // 根据第一段接口计算出的workspaceSize申请device内存
      void* workspaceAddr = nullptr;
      std::unique_ptr<void, aclError (*)(void*)> workspaceAddrPtr(nullptr, aclrtFree);
      if (workspaceSize > 0) {
          ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
          CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
          workspaceAddrPtr.reset(workspaceAddr);
      }
      // 调用aclnnQuantMatmulActivationQuantWeightNz第二段接口
      ret = aclnnQuantMatmulActivationQuantWeightNz(workspaceAddr, workspaceSize, executor, stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantMatmulActivationQuantWeightNz failed. ERROR: %d\n", ret);
                return ret);
      // 4. （固定写法）同步等待任务执行结束
      ret = aclrtSynchronizeStream(stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
      // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
      auto size = GetShapeSize(outShape);
      std::vector<uint8_t> resultData(size, 0);
      ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                        size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
      for (int64_t i = 0; i < size; i++) {
          LOG_PRINT("result[%ld] is: %d\n", i, resultData[i]);
      }
      size = GetShapeSize(outScaleShape);
      std::vector<uint8_t> scaleData(size, 0);
      ret = aclrtMemcpy(scaleData.data(), scaleData.size() * sizeof(scaleData[0]), outScaleDeviceAddr,
                        size * sizeof(scaleData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy scale result from device to host failed. ERROR: %d\n", ret);
                return ret);
      for (int64_t i = 0; i < size; i++) {
          LOG_PRINT("scale[%ld] is: %d\n", i, scaleData[i]);
      }
      return ACL_SUCCESS;
  }

  int main()
  {
      // 1. （固定写法）device/stream初始化，参考acl API手册
      // 根据自己的实际device填写deviceId
      int32_t deviceId = 0;
      aclrtStream stream;
      auto ret = AclnnQuantMatmulWeightNzActivationQuantTest(deviceId, stream);
      CHECK_FREE_RET(ret == ACL_SUCCESS,
                    LOG_PRINT("AclnnQuantMatmulWeightNzActivationQuantTest failed. ERROR: %d\n", ret);
                    return ret);
      Finalize(deviceId, stream);
      return 0;
  }
  ```
