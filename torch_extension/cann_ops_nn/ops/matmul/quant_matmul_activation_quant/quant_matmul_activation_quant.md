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

  融合量化的矩阵乘、激活以及动态量化，封装 `aclnnQuantMatmulActivationQuantWeightNz`。当前支持激活为 gelu、MX 量化模式。输入 `x1`、`x2` 为 FP8 量化矩阵，可选输入 `x1_scale`、`x2_scale` 为 MX 量化缩放因子，`bias` 为偏置项；矩阵乘结果经激活函数后做动态量化，输出量化结果 `y` 和量化尺度 `y_scale`。

- 计算公式：

  - QuantMatmul MX 量化模式：

    $$
    matmulOut[m,n] = \sum_{j=0}^{kLoops-1} ((\sum_{k=0}^{gsK-1} (x1Slice * x2Slice))* (x1Scale[m/gsM, j] * x2Scale[j, n/gsN]))+bias[n]
    $$

    其中，gsM、gsN 和 gsK 分别代表 groupSizeM、groupSizeN 和 groupSizeK；x1Slice 代表 x1 第 m 行长度为 groupSizeK 的向量，x2Slice 代表 x2 第 n 列长度为 groupSizeK 的向量；K 轴均从 j*groupSizeK 起始切片，j 的取值范围为 [0, kLoops)，kLoops = ceil(K / groupSizeK)，K 为 K 轴长度，支持最后的切片长度不足 groupSizeK。

  - 激活计算公式：

    - gelu_tanh（高性能近似）：
    $$
    activationOut=GELU(matmulOut)=matmulOut × Φ(matmulOut)=0.5 * matmulOut * (1 + tanh( \sqrt{2 / \pi} * (matmulOut + 0.044715 * matmulOut^{3})))
    $$

    - gelu_erf：
    $$
    activationOut=GELU(matmulOut)=0.5 * matmulOut * (1 + erf(matmulOut / \sqrt{2}))
    $$

  - 动态量化计算公式：

    - 场景 1，当 scale_alg 为 0 时：
      - 将输入 activationOut 在尾轴上按 $k = 32$ 个数分组，一组 k 个数 $\{\{V_i\}_{i=1}^{k}\}$ 动态量化为 $\{mxscale1, \{P_i\}_{i=1}^{k}\}， k = 32$

      $$
      shared\_exp = floor(log_2(max_i(|V_i|))) - emax \\
      mxscale = 2^{shared\_exp}\\
      P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space k\\
      $$

      - 量化后的 $P_{i}$ 按对应的 $V_{i}$ 的位置组成输出yOut，mxscale按尾轴上的分组输出yScaleOut。

      - emax：对应数据类型的最大正则数的指数位。

          |   DataType    | emax |
          | :-----------: | :--: |
          |  FLOAT4_E2M1  |  2   |
          |  FLOAT4_E1M2  |  0   |
          | FLOAT8_E4M3FN |  8   |
          |  FLOAT8_E5M2  |  15  |

    - 场景 2，当 scale_alg 为 1 时，只涉及 FP8 类型：
      - 将输入activationOut在尾轴上按$k = 32$个数分块，对每块单独计算一个块缩放因子$S_{fp32}^b$，再把块内所有元素用同一个$S_{fp32}^b$映射到目标低精度类型FP8。如果最后一块不足$k = 32$个元素，把缺失值视为0，按照完整块处理。
      - 找到该块中数值的最大绝对值：

        $$
        Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
        $$

      - 将 FP32 映射到目标数据类型 FP8 可表示的范围内，其中 $Amax(DType)$ 是目标精度能表示的最大值：

        $$
        S_{fp32}^b = \frac{Amax(D_{fp32}^b)}{Amax(DType)}
        $$

      - 将块缩放因子 $S_{fp32}^b$ 转换为 FP8 格式下可表示的缩放值 $S_{ue8m0}^b$
      - 从块的浮点缩放因子 $S_{fp32}^b$ 中提取无偏指数 $E_{int}^b$ 和尾数 $M_{fixp}^b$
      - 为保证量化时不溢出，对指数进行向上取整，且在 FP8 可表示的范围内：

        $$
        E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{如果} S_{fp32}^b \text{为正规数，且} E_{int}^b < 254 \text{且} M_{fixp}^b > 0 \\ E_{int}^b + 1, & \text{如果} S_{fp32}^b \text{为非正规数，且} M_{fixp}^b > 0.5 \\ E_{int}^b, & \text{否则} \end{cases}
        $$

      - 计算块缩放因子：$S_{ue8m0}^b=2^{E_{int}^b}$
      - 计算块转换因子：$R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$
      - 应用到量化的最终步骤，对于每个块内元素，$d^i = DType(d_{fp32}^i \cdot R_{fp32}^n)$，最终输出的量化结果是 $\left(S^b, [d^i]_{i=1}^k\right)$，其中 $S^b$ 代表块的缩放因子，这里指 $S_{ue8m0}^b$，$[d^i]_{i=1}^k$ 代表块内量化后的数据。

## 函数原型

```python
torch.ops.cann_ops_nn.quant_matmul_activation_quant(
    x1, x2, *,
    x1_scale=None, x2_scale=None, bias=None,
    x1_dtype=None, x2_dtype=None, x1scale_dtype=None, x2scale_dtype=None,
    transpose_x1=None, transpose_x2=None, group_sizes=None,
    activation_type="gelu_tanh", y_dtype=None,
    quant_mode="mx", round_mode="rint", scale_alg=0, dst_type_max=0.0
) -> (Tensor y, Tensor y_scale)
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `x1` | Tensor | 必选 | 矩阵乘运算中的左矩阵。数据格式为 ND。 | FLOAT8_E4M3FN、FLOAT8_E5M2 | 2-6 维，`(..., M, K)` |
| `x2` | Tensor | 必选 | 矩阵乘运算中的右矩阵。数据格式为 FRACTAL_NZ。 | FLOAT8_E4M3FN | 4-8 维，`(..., K, N)` |
| `x1_scale` | Tensor | 可选 | 矩阵乘计算时 x1 的 MX 量化缩放因子。数据格式为 ND。batch 维须与 `x1` 一致。 | FLOAT8_E8M0 | `(..., M, K//64, 2)`；`transpose_x1=True` 时为 `(..., K//64, M, 2)` |
| `x2_scale` | Tensor | 可选 | 矩阵乘计算时 x2 的 MX 量化缩放因子。数据格式为 ND。batch 维须与 `x1` 一致。 | FLOAT8_E8M0 | `(..., K//64, N, 2)`；`transpose_x2=True` 时为 `(..., N, K//64, 2)` |
| `bias` | Tensor | 可选 | 矩阵乘运算后累加的偏置。数据格式为 ND。 | FLOAT32 | `(N,)` |
| `x1_dtype` | int | 可选 | `x1` 的数据类型枚举值。不传入时根据 `x1` 的 scalar_type 自动推导。 | INT | - |
| `x2_dtype` | int | 可选 | `x2` 的数据类型枚举值。不传入时根据 `x2` 的 scalar_type 自动推导。 | INT | - |
| `x1scale_dtype` | int | 可选 | `x1_scale` 的数据类型枚举值。不传入时根据 `x1_scale` 的 scalar_type 自动推导。 | INT | - |
| `x2scale_dtype` | int | 可选 | `x2_scale` 的数据类型枚举值。不传入时根据 `x2_scale` 的 scalar_type 自动推导。 | INT | - |
| `transpose_x1` | bool | 可选 | 是否转置 `x1`，默认值 None（等价于 False）。 | BOOL | - |
| `transpose_x2` | bool | 可选 | 是否转置 `x2`，默认值 None（等价于 False）。 | BOOL | - |
| `group_sizes` | List[int] | 可选 | 分组量化大小 `[groupSizeM, groupSizeN, groupSizeK]`，每个元素取值范围为 [0, 65535]。不传入或为空时表示不使用分组量化。 | LIST_INT | `(3,)` |
| `activation_type` | str | 可选 | 激活函数类型，支持 `"gelu_tanh"`、`"gelu_erf"`，默认值 `"gelu_tanh"`。 | STRING | - |
| `y_dtype` | int | 可选 | 输出 `y` 的数据类型枚举值。支持 FLOAT8_E4M3FN、FLOAT8_E5M2 等。默认值 None（等价于 0）。 | INT | - |
| `quant_mode` | str | 可选 | 量化模式，当前支持 `"mx"`，默认值 `"mx"`。 | STRING | - |
| `round_mode` | str | 可选 | 舍入模式，支持 `"rint"`、`"floor"`、`"round"`，当前仅支持 `"rint"`。 | STRING | - |
| `scale_alg` | int | 可选 | 缩放算法。0 表示 MX 动态量化（场景 1），1 表示 FP8 块缩放量化（场景 2），默认值 0。 | INT | - |
| `dst_type_max` | float | 可选 | 目标数据类型最大值，用于量化范围控制，默认值 0.0（表示使用目标类型的默认最大值）。 | FLOAT32 | - |

## 返回值说明

| 输出名 | 输出类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `y` | Tensor | 必选 | 动态量化后的矩阵乘及激活计算结果。 | FLOAT8_E4M3FN、FLOAT8_E5M2 | `(..., M, N)`； |
| `y_scale` | Tensor | 必选 | 动态量化后每个分组对应的量化尺度，最后一维固定为 2。 | UINT8（物理存储），逻辑类型为 FLOAT8_E8M0 | `(..., M, CeilDiv(CeilDiv(N, 32), 2), 2)` |

## 约束说明

- 该接口支持训练、推理场景下使用。
- 该接口目前仅持单算子模式调用。
- 不支持空 Tensor。
- 支持连续 Tensor，非连续 Tensor 仅支持最后两根轴转置场景。
- `x1` 支持 2-6 维，`x2`仅支持NZ 4-8 维。
- `x1_scale`、`x2_scale` 若传入，其 batch 维度（除最后三维外的维度）的数量和每一维的值必须与 `x1` 完全一致；若 `x1` 无 batch 维度（2D），则 `x1_scale`、`x2_scale` 须为 3D。
- `x1_scale`、`x2_scale` 最后一维必须为 2。
- `group_sizes` 若传入，必须包含三个元素 `[groupSizeM, groupSizeN, groupSizeK]`，每个元素取值范围为 [0, 65535]，目前mx场景仅支持[1, 1, 32]。
- 输入和输出支持以下数据类型组合：

  - <term>Ascend 950PR/Ascend 950DT</term>：
    | x1            | x2            | x1_scale    | x2_scale    | bias             | y                         | y_scale      |
    |---------------|---------------|-------------|-------------|------------------|---------------------------|-------------|
    | torch.float8_e4m3fn | torch.float8_e4m3fn | torch.float8_e8m0fnu | torch.float8_e8m0fnu | nullptr/torch.float32  | torch.float8_e4m3fn | torch.float8_e8m0fnu |
    | torch.float8_e5m2   | torch.float8_e4m3fn | torch.float8_e8m0fnu | torch.float8_e8m0fnu | nullptr/torch.float32  | torch.torch.float8_e5m2 | torch.float8_e8m0fnu |

## 确定性计算

默认支持确定性计算。

## 调用说明

- 单算子模式调用

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    m, k, n = 16, 64, 64
    x1 = torch.randn(m, k, dtype=torch.float32).npu().to(torch.float8_e4m3fn)
    x2 = torch.randn(k, n, dtype=torch.float32).npu().to(torch.float8_e4m3fn)
    x1_scale = torch.ones(m, k // 64, 2, dtype=torch.float8_e8m0fnu).npu()
    x2_scale = torch.ones(k // 64, n, 2, dtype=torch.float8_e8m0fnu).npu()
    bias = torch.zeros(n, dtype=torch.float32).npu()
    y, y_scale = torch.ops.cann_ops_nn.quant_matmul_activation_quant(
        x1, x2, x1_scale=x1_scale, x2_scale=x2_scale, bias=bias,
        activation_type="gelu_tanh", quant_mode="mx", round_mode="rint",
        scale_alg=0, dst_type_max=0.0)
    print("y: ", y)
    print("y_scale: ", y_scale)
    ```

    带 batch 维度：

    ```python
    batch, m, k, n = 2, 16, 64, 64
    x1 = torch.randn(batch, m, k, dtype=torch.float32).npu().to(torch.float8_e4m3fn)
    x2 = torch.randn(batch, k, n, dtype=torch.float32).npu().to(torch.float8_e4m3fn)
    # scale 的 batch 维须与 x1 一致
    x1_scale = torch.ones(batch, m, k // 64, 2, dtype=torch.float8_e8m0fnu).npu()
    x2_scale = torch.ones(batch, k // 64, n, 2, dtype=torch.float8_e8m0fnu).npu()

    y, y_scale = torch.ops.cann_ops_nn.quant_matmul_activation_quant(
        x1, x2, x1_scale=x1_scale, x2_scale=x2_scale, bias=None,
        activation_type="gelu_tanh", quant_mode="mx", round_mode="rint",
        scale_alg=0, dst_type_max=0.0)
    print("y: ", y)
    print("y_scale: ", y_scale)
    ```

