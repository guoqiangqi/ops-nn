# cann_ops_nn.quant_matmul_activation_quant

## 产品支持情况

- <term>Ascend 950PR/Ascend 950DT</term>：支持
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：不支持
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：不支持
- <term>Atlas 200I/500 A2 推理产品</term>：不支持
- <term>Atlas 推理系列产品</term>：不支持
- <term>Atlas 训练系列产品</term>：不支持

## 功能说明

- 接口功能：

    融合量化的矩阵乘、激活以及动态量化，封装 aclnnQuantMatmulActivationQuantWeightNz。当前支持激活为 gelu、MX 量化模式。输入 x1、x2 为 FP8 量化矩阵，可选输入 x1_scale、x2_scale 为 MX 量化缩放因子，bias 为偏置项；矩阵乘结果经激活函数后做动态量化，输出量化结果 y 和量化尺度 y_scale。

- 计算公式：

  - QuantMatmul MX量化模式：

    $$
    matmulOut[m,n] = \sum_{j=0}^{kLoops-1} ((\sum_{k=0}^{gsK-1} (x1Slice * x2Slice))* (x1Scale[m/gsM, j] * x2Scale[j, n/gsN]))+bias[n]
    $$

    其中，gsM，gsN和gsK分别代表groupSizeM，groupSizeN和groupSizeK；x1Slice代表x1第m行长度为groupSizeK的向量，x2Slice代表x2第n列长度为groupSizeK的向量；K轴均从j*groupSizeK起始切片，j的取值范围为[0, kLoops)，kLoops = ceil(K / groupSizeK)，K为K轴长度，支持最后的切片长度不足groupSizeK。

  - 激活计算公式：

    - gelu_tanh(高性能近似)：
    $$
    activationOut=GELU(matmulOut)=matmulOut × Φ(matmulOut)=0.5 * matmulOut * (1 + tanh( \sqrt{2 / \pi} * (matmulOut + 0.044715 * matmulOut^{3})))
    $$

    - gelu_erf：
    $$
    activationOut=GELU(matmulOut)=0.5 * matmulOut * (1 + erf(matmulOut / \sqrt{2}))
    $$

  - 动态量化计算公式：

    - 场景1，当scaleAlg为0时：
      - 将输入activationOut在尾轴上按$k=32$个数分组，一组k个数 $\{\{V_i\}_{i=1}^{k}\}$ 动态量化为 $\{mxscale1, \{P_i\}_{i=1}^{k}\},\space k = 32$

      $$
      shared\_exp = floor(log_2(max_i(|V_i|))) - emax \\
      mxscale = 2^{shared\_exp}\\
      P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space k\\
      $$

      - 量化后的 $P_{i}$ 按对应的 $V_{i}$ 的位置组成输出yOut，mxscale按尾轴上的分组输出yScaleOut。

      - emax: 对应数据类型的最大正则数的指数位。

          |   DataType    | emax |
          | :-----------: | :--: |
          |  FLOAT4_E2M1  |  2   |
          |  FLOAT4_E1M2  |  0   |
          | FLOAT8_E4M3FN |  8   |
          |  FLOAT8_E5M2  |  15  |

    - 场景2，当scaleAlg为1时，只涉及FP8类型：
      - 将输入activationOut在尾轴上按$k = 32$个数分块，对每块单独计算一个块缩放因子$S_{fp32}^b$，再把块内所有元素用同一个$S_{fp32}^b$映射到目标低精度类型FP8。如果最后一块不足$k = 32$个元素，把缺失值视为0，按照完整块处理。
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

## 函数原型

```
torch.ops.cann_ops_nn.quant_matmul_activation_quant(x1, x2, *, x1_scale=None, x2_scale=None, bias=None,
    x1_dtype=None, x2_dtype=None, x1scale_dtype=None, x2scale_dtype=None,
    transpose_x1=None, transpose_x2=None, group_sizes=None, activation_type="gelu_tanh",
    y_dtype=None, quant_mode="mx", round_mode="rint", scale_alg=0, dst_type_max=0.0)
    -> (Tensor y, Tensor y_scale)
```

## 参数说明

<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 147px">
<col style="width: 132px">
<col style="width: 132px">
<col style="width: 480px">
<col style="width: 330px">
<col style="width: 280px">
</colgroup>
<thead>
<tr>
    <th>参数名</th>
    <th>参数类型</th>
    <th>可选/必选</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>维度(shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>x1</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>矩阵乘运算中的左矩阵。数据格式为 ND。</td>
        <td>torch.float8_e4m3fn、torch.float8_e5m2</td>
        <td>(..., M, K)</td>
    </tr>
    <tr>
        <td>x2</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>矩阵乘运算中的右矩阵。数据格式为 FRACTAL_NZ。</td>
        <td>torch.float8_e4m3fn</td>
        <td>(..., K, N)</td>
    </tr>
    <tr>
        <td>x1_scale</td>
        <td>Tensor</td>
        <td>可选</td>
        <td>矩阵乘计算时，量化参数的缩放因子，对应公式的 x1Scale。数据格式为 ND。</td>
        <td>torch.float8_e8m0fnu</td>
        <td>(..., M/gsM, K/gsK)</td>
    </tr>
    <tr>
        <td>x2_scale</td>
        <td>Tensor</td>
        <td>可选</td>
        <td>矩阵乘计算时，量化参数的缩放因子，对应公式的 x2Scale。数据格式为 ND。</td>
        <td>torch.float8_e8m0fnu</td>
        <td>(..., K/gsK, N/gsN)</td>
    </tr>
    <tr>
        <td>bias</td>
        <td>Tensor</td>
        <td>可选</td>
        <td>矩阵乘运算后累加的偏置，对应公式中的 bias。数据格式为 ND。</td>
        <td>torch.float32</td>
        <td>(N,)</td>
    </tr>
    <tr>
        <td>x1_dtype</td>
        <td>int</td>
        <td>可选</td>
        <td>x1 的数据类型枚举值。不传入时根据 x1 的 scalar_type 自动推导。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>x2_dtype</td>
        <td>int</td>
        <td>可选</td>
        <td>x2 的数据类型枚举值。不传入时根据 x2 的 scalar_type 自动推导。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>x1scale_dtype</td>
        <td>int</td>
        <td>可选</td>
        <td>x1_scale 的数据类型枚举值。不传入时根据 x1_scale 的 scalar_type 自动推导。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>x2scale_dtype</td>
        <td>int</td>
        <td>可选</td>
        <td>x2_scale 的数据类型枚举值。不传入时根据 x2_scale 的 scalar_type 自动推导。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>transpose_x1</td>
        <td>bool</td>
        <td>可选</td>
        <td>是否转置 x1，默认值 None（等价于 False）。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>transpose_x2</td>
        <td>bool</td>
        <td>可选</td>
        <td>是否转置 x2，默认值 None（等价于 False）。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>group_sizes</td>
        <td>List[int]</td>
        <td>可选</td>
        <td>分组量化大小 [groupSizeM, groupSizeN, groupSizeK]，每个元素取值范围为 [0, 65535]。不传入或为空时表示不使用分组量化。</td>
        <td>-</td>
        <td>(3,)</td>
    </tr>
    <tr>
        <td>activation_type</td>
        <td>str</td>
        <td>可选</td>
        <td>激活函数类型，支持 "gelu_tanh"、"gelu_erf"，默认值 "gelu_tanh"。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>y_dtype</td>
        <td>int</td>
        <td>可选</td>
        <td>输出 y 的数据类型枚举值。支持 torch.float8_e4m3fn、torch.float8_e5m2、torch.float4_e2m1fn_x2、torch.float4_e1m2_x2 等。默认值 None（等价于 0）。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>quant_mode</td>
        <td>str</td>
        <td>可选</td>
        <td>量化模式，当前支持 "mx"，默认值 "mx"。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>round_mode</td>
        <td>str</td>
        <td>可选</td>
        <td>舍入模式，默认值 "rint"。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>scale_alg</td>
        <td>int</td>
        <td>可选</td>
        <td>缩放算法。0 表示 MX 动态量化（场景1），1 表示 FP8 块缩放量化（场景2），默认值 0。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>dst_type_max</td>
        <td>float</td>
        <td>可选</td>
        <td>目标数据类型最大值，用于量化范围控制，默认值 0.0。</td>
        <td>-</td>
        <td>-</td>
    </tr>
</tbody>
</table>

## 返回值说明

<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 147px">
<col style="width: 132px">
<col style="width: 132px">
<col style="width: 480px">
<col style="width: 330px">
<col style="width: 280px">
</colgroup>
<thead>
<tr>
    <th>输出名</th>
    <th>输出类型</th>
    <th>可选/必选</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>维度(shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>y</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>动态量化后的矩阵乘及激活计算结果。当输出为 FLOAT4 类型时，PyTorch 物理维度最后一维为 N/2，dtype 为 UINT8。</td>
        <td>torch.float8_e4m3fn、torch.float8_e5m2、torch.uint8（逻辑类型为torch.float4_e2m1fn_x2/torch.float4_e1m2_x2 ）</td>
        <td>(..., M, N) 或 (..., M, N/2)（FLOAT4 场景）</td>
    </tr>
    <tr>
        <td>y_scale</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>动态量化后每个分组对应的量化尺度，最后一维固定为 2（ALIGN_NUM）。</td>
        <td>torch.uint8（逻辑类型为 torch.float8_e8m0fnu）</td>
        <td>(..., CeilDiv(N, 32) 向上对齐到 2, 2)</td>
    </tr>
</tbody>
</table>

## 约束说明

- 不支持空 tensor。
- 支持连续 tensor，非连续 tensor 仅支持最后两根轴转置场景。
- 输入和输出支持以下数据类型组合：

  - <term>Ascend 950PR/Ascend 950DT</term>：

    | x1            | x2            | x1_scale    | x2_scale    | bias             | y                         | y_scale      |
    |---------------|---------------|-------------|-------------|------------------|---------------------------|-------------|
    | torch.float8_e4m3fn | torch.float8_e4m3fn | torch.float8_e8m0fnu | torch.float8_e8m0fnu | nullptr/torch.float32  | torch.float8_e4m3fn/torch.float8_e5m2 | torch.float8_e8m0fnu |
    | torch.float8_e5m2   | torch.float8_e4m3fn | torch.float8_e8m0fnu | torch.float8_e8m0fnu | nullptr/torch.float32  | torch.float8_e4m3fn/torch.float8_e5m2 | torch.float8_e8m0fnu |

- 当 y_dtype 为 torch.float4_e2m1fn_x2 或 torch.float4_e1m2_x2 时，输出最后一维 N 必须为偶数。
- group_sizes 若传入，必须包含三个元素 [groupSizeM, groupSizeN, groupSizeK]，每个元素取值范围为 [0, 65535]。

## 确定性计算

默认支持确定性计算。

## 调用说明

- 单算子模式调用（eager）

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    m, k, n = 16, 64, 32
    x1 = torch.randn(m, k, dtype=torch.float32).npu().to(torch.float8_e4m3fn)
    x2 = torch.randn(k, n, dtype=torch.float32).npu().to(torch.float8_e4m3fn)

    y, y_scale = torch.ops.cann_ops_nn.quant_matmul_activation_quant(x1, x2)
    print("y: ", y)
    print("y_scale: ", y_scale)
    ```

    带可选输入与属性：

    ```python
    x1_scale = torch.ones(m, k // 32, dtype=torch.uint8).npu()
    x2_scale = torch.ones(k // 32, n, dtype=torch.uint8).npu()
    bias = torch.zeros(n, dtype=torch.float32).npu()

    y, y_scale = torch.ops.cann_ops_nn.quant_matmul_activation_quant(
        x1, x2, x1_scale=x1_scale, x2_scale=x2_scale, bias=bias,
        activation_type="gelu_tanh", quant_mode="mx", round_mode="rint",
        scale_alg=0, dst_type_max=0.0)
    ```

- 图模式（torchair）调用

    ```python
    import torch, torch_npu, cann_ops_nn

    @torch.compile(backend="npu")
    def func(x1, x2):
        return torch.ops.cann_ops_nn.quant_matmul_activation_quant(x1, x2)

    m, k, n = 16, 64, 32
    x1 = torch.randn(m, k, dtype=torch.float32).npu().to(torch.float8_e4m3fn)
    x2 = torch.randn(k, n, dtype=torch.float32).npu().to(torch.float8_e4m3fn)
    y, y_scale = func(x1, x2)
    print("y: ", y)
    print("y_scale: ", y_scale)
    ```
