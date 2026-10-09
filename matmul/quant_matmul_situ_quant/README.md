# QuantMatmulSituQuant

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|<term>Ascend 950PR/Ascend 950DT</term>|√|
|<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>|×|
|<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>|×|
|<term>Atlas 200I/500 A2 推理产品</term>|×|
|<term>Atlas 推理系列产品</term>|×|
|<term>Atlas 训练系列产品</term>|×|

## 功能说明

- 算子功能：融合量化的矩阵乘、Situ 激活以及 MX [量化模式](../../docs/zh/context/quant_mode_introduction.md)。x2 为融合权重 `[k, 2n]`（左半 gate / 右半 up），输出为单支路 `[m, n]`。支持 FP8 与 FP4 数据类型：x1 支持 FLOAT8_E4M3FN/FLOAT8_E5M2/FLOAT4_E2M1，x2 权重侧支持 FLOAT8_E4M3FN/FLOAT8_E5M2/FLOAT4_E2M1，y 支持 FLOAT8_E4M3FN/FLOAT8_E5M2/FLOAT4_E2M1，两个 scale 均为 FLOAT8_E8M0。x2 支持 ND 和 NZ 两种数据格式，当 x2 为 NZ 格式时通过 `aclnnQuantMatmulSituQuantWeightNz` 接口调用，当 x2 为 ND 格式时通过 `aclnnQuantMatmulSituQuant` 接口调用。

- 设计方案：见 [quant_matmul_situ_quant_design.md](../../../../mydoc/kernel/quant_matmul_situ_quant_design.md)。

- 计算公式：

  - <term>Ascend 950PR/Ascend 950DT</term>：

    - QuantMatmul MX量化模式：

      $$
      matmulOut[m,n] = \sum_{j=0}^{kLoops-1} ((\sum_{k=0}^{gsK-1} (x1Slice * x2Slice))* (x1Scale[m/gsM, j] * x2Scale[j, n/gsN]))+bias[n]
      $$

      其中，gsM，gsN和gsK分别代表groupSizeM，groupSizeN和groupSizeK；x1Slice代表x1第m行长度为groupSizeK的向量，x2Slice代表x2第n列长度为groupSizeK的向量；K轴均从j*groupSizeK起始切片，j的取值范围为[0, kLoops)，kLoops = ceil(K / groupSizeK)，K为K轴长度，支持最后的切片长度不足groupSizeK。

    - 激活计算公式（SiTU，与 `activation/situ_glu` 一致）：

      将 x2 的融合权重 `[k, 2n]` 左右两半分别视为 `gate` 与 `up`（由 `activate_left` 决定哪一半在前），对 MMAD 累加结果按元素施加：

      $$
      situ\_a = \beta \cdot \tanh\left(\frac{gate}{\beta}\right) \cdot \text{sigmoid}(gate)
      $$

      当 `linear_beta > 0` 时，up 支路再过一次线性 tanh：

      $$
      up' = linear\_beta \cdot \tanh\left(\frac{up}{linear\_beta}\right)
      $$

      当 `linear_beta <= 0` 时 up 保持恒等（`up' = up`）。最终输出：

      $$
      y = situ\_a \cdot up'
      $$

      注：up 支路是否为编译态开关由 epilogue 的模板参数 `HasLinearBeta_` 决定，kernel 入口按 `linear_beta > 0` 运行时二选一实例化（`linear_beta <= 0` 时裁掉该分支，省寄存器与指令）。

    - 动态量化计算公式：

      - 场景1，当scaleAlg为0时：
        - 将输入activationOut在尾轴上按$k = 32$个数分组，一组k个数 $\{\{V_i\}_{i=1}^{k}\}$ 动态量化为 $\{mxscale1, \{P_i\}_{i=1}^{k}\},\space k = 32$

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

      - 场景3，当scaleAlg为2时，只涉及FP4_E2M1类型：
        - 当dstTypeMax = 0.0/6.0/7.0时：
          - 将输入activationOut在尾轴上按$k = blocksize$个数分组，一组k个数 $\{\{V_i\}_{i=1}^{k}\}$ 动态量化为 $\{mxscale1, \{P_i\}_{i=1}^{k}\}$, k = blocksize：

          $$
          shared\_exp = \begin{cases} ceil(log_2(max_i(|V_i|))) - emax, & \text{如果尾数位的高比特前一/两位为1，且尾数不全为0} \\ floor(log_2(max_i(|V_i|))) - emax, & \text{其它} \end{cases}
          $$

          $$
          P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space blocksize
          $$

          - 量化后的$P_{i}$按对应的$V_{i}$的位置组成输出yOut，mxscale按尾轴上的分组输出yScaleOut。

        - 当dstTypeMax != 0.0/6.0/7.0时：
          - 将输入activationOut在尾轴上按$k = blocksize$个数分块，对每块单独计算一个块缩放因子$S_{fp32}^b$，再把块内所有元素用同一个$S_{fp32}^b$映射到目标低精度类型。如果最后一块不足$k$个元素，把缺失值视为0，按照完整块处理。
          - 找到该块中数值的最大绝对值:

            $$
            Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
            $$

          - 将FP32映射到目标数据类型可表示的范围内，其中当dstTypeMax=0时，$Amax(DType)$是目标精度能表示的最大值；当dstTypeMax!=0时，$Amax(DType)$是dstTypeMax传入值。

            $$
            S_{fp32}^b = \frac{Amax(D_{fp32}^b)}{Amax(DType)}
            $$

          - 将块缩放因子$S_{fp32}^b$转换为FP8格式下可表示的缩放值$S_{ue8m0}^b$。
          - 从块的浮点缩放因子$S_{fp32}^b$中提取无偏指数$E_{int}^b$和尾数$M_{fixp}^b$。
          - 为保证量化时不溢出，对指数进行向上取整，且在FP8可表示的范围内：

            $$
            E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{如果} S_{fp32}^b \text{为正规数，且} E_{int}^b < 254 \text{且} M_{fixp}^b > 0 \\ E_{int}^b, & \text{否则} \end{cases}
            $$

          - 计算块缩放因子：$S_{ue8m0}^b=2^{E_{int}^b}$
          - 计算块转换因子：$R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$
          - 应用到量化的最终步骤，对于每个块内元素，$d^i = DType(d_{fp32}^i \cdot R_{fp32}^n)$，最终输出的量化结果是$\left(S^b, [d^i]_{i=1}^k\right)$，其中$S^b$代表块的缩放因子，这里指$S_{ue8m0}^b$，$[d^i]_{i=1}^k$代表块内量化后的数据。
          - 量化后的$P_{i}$按对应的$V_{i}$的位置组成输出yOut，mxscale按尾轴上的分组输出yScaleOut。

## 参数说明

<table class="tg" style="undefined;table-layout: fixed; width: 1166px"><colgroup>
<col style="width: 81px">
<col style="width: 121px">
<col style="width: 430px">
<col style="width: 390px">
<col style="width: 144px">
</colgroup>
<thead>
  <tr>
    <th class="tg-xbcz"><span style="font-weight:700;color:var(--theme-text);background-color:var(--theme-table-header-bg)">参数名</span></th>
    <th class="tg-xbcz"><span style="font-weight:700;color:var(--theme-text);background-color:var(--theme-table-header-bg)">输入/输出/属性</span></th>
    <th class="tg-xbcz"><span style="font-weight:700;color:var(--theme-text);background-color:var(--theme-table-header-bg)">描述</span></th>
    <th class="tg-xbcz"><span style="font-weight:700;color:var(--theme-text);background-color:var(--theme-table-header-bg)">数据类型</span></th>
    <th class="tg-xbcz"><span style="font-weight:700;color:var(--theme-text);background-color:var(--theme-table-header-bg)">数据格式</span></th>
  </tr></thead>
<tbody>
  <tr>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">x1</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">输入</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">矩阵乘运算中的左矩阵。</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">FLOAT8_E4M3FN, FLOAT8_E5M2</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">ND</span></td>
  </tr>
  <tr>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">x2</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">输入</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">矩阵乘运算中的右矩阵。</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">FLOAT8_E4M3FN</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">FRACTAL_NZ, ND</span></td>
  <tr>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">x1_scale_optional</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">可选输入</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">矩阵乘计算时，量化参数的缩放因子，对应公式的x1Scale。</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">FLOAT8_E8M0</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">ND</span></td>
  </tr>
  <tr>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">x2_scale</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">输入</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">矩阵乘计算时，量化参数的缩放因子，对应公式的x2Scale。</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">FLOAT8_E8M0</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">ND</span></td>
  </tr>
  <tr>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">bias_optional</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">可选输入</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">矩阵乘运算后累加的偏置，对应公式中的bias。</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">FLOAT32</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">ND</span></td>
  </tr>
  <tr>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">y</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">输出</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">动态量化后的矩阵乘及激活计算结果。</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">FLOAT8_E4M3FN, FLOAT8_E5M2</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">ND</span></td>
  </tr>
  <tr>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">y_scale</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">输出</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">动态量化后每个分组对应的量化尺度。</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">FLOAT8_E8M0</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">ND</span></td>
  </tr>
</tbody></table>

### 属性说明

| 属性名 | 描述 | 默认值 |
| --- | --- | --- |
| transpose_x1 | 表示x1的输入shape是否转置。 | false |
| transpose_x2 | 表示x2的输入shape是否转置。 | false |
| group_size | 用于输入m、n、k方向上的量化分组大小，由groupSizeM、groupSizeN、groupSizeK三个值拼接组成。当前MX场景仅支持[1, 1, 32]。 | 0 |
| situ_type | Situ 激活类型，当前仅支持 "situ"（SiTU），传入其他值 tiling 直接失败。 | "situ" |
| activate_left | 是否前一半为激活支路。true 表示 x2 的前一半（`[0, n)`）为 gate，后一半为 up；false 表示反之。 | true |
| beta | Situ 门控支路比例系数，`situ_a = beta * tanh(gate/beta) * sigmoid(gate)`，epilogue 使用 `beta` 与 `1/beta`。建议为非零值。 | 1.0 |
| linear_beta | Situ up 支路线性 tanh 比例系数。`> 0` 时 `up = linear_beta * tanh(up/linear_beta)`；`<= 0` 时 up 保持恒等。 | 0.0 |
| y_dtype | 输出y的数据类型。 | DT_FLOAT8_E4M3FN |
| quant_mode | 量化模式，当前支持"mx"。 | "mx" |
| round_mode | 舍入模式。开发态算子不校验取值，未知值按"rint"处理。 | "rint" |
| scale_alg | 缩放算法。开发态算子不校验取值，缺省按 0（OCP Microscaling）处理。 | 0 |
| dst_type_max | 目标数据类型最大值，用于量化范围控制。 | 0.0 |

## 约束说明

- 不支持空tensor。
- 支持连续tensor，[非连续tensor](../../docs/zh/context/non_contiguous_tensor.md)仅支持最后两根轴转置场景。
- 输入和输出支持以下数据类型组合:
    | x1            | x2            | x1_scale    | x2_scale    | bias         | y                         | y_scale      |
    |---------------|---------------|-------------|-------------|--------------|---------------------------|-------------|
    | FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT8_E4M3FN             | FLOAT8_E8M0 |
    | FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT8_E5M2               | FLOAT8_E8M0 |
    | FLOAT8_E5M2   | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT8_E4M3FN             | FLOAT8_E8M0 |
    | FLOAT8_E5M2   | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT8_E5M2               | FLOAT8_E8M0 |
    | FLOAT4_E2M1   | FLOAT4_E2M1   | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT4_E2M1               | FLOAT8_E8M0 |

  - x2（权重）支持FLOAT8_E4M3FN/FLOAT8_E5M2/FLOAT4_E2M1；x2 支持 ND 与 FRACTAL_NZ 两种格式。
  - y的数据类型由x1的数据类型决定，两者必须保持一致。
  - 支持FP4（FLOAT4_E2M1）场景：x1/x2/y 均为 FLOAT4_E2M1，两个 scale 均为 FLOAT8_E8M0；需满足 K>2、x1/x2 内轴为偶数、y 的 N 为偶数；scaleAlg 仅支持 0/2，roundMode 支持 rint/floor/round；当 x2 为 NZ 格式时 x1 不支持转置。由于 x2 为融合权重 [k, 2n]、输出逻辑 N = x2 内维/2，fp4 场景要求 x2 内维为 4 的倍数。
  - 开发态算子：aclnn 接口已校验必填输入（空指针、dtype、shape、format）；tiling 对 baseN/尾块对齐仅告警；round_mode/scale_alg 等运行语义参数仍不校验（与上文约束说明一致），上述部分约束由调用方保证。

## 调用说明

  | 调用方式   | 样例代码           | 说明                                         |
  | ---------------- | --------------------------- | --------------------------------------------------- |
  | aclnn接口（x2为NZ格式） | [test_aclnn_quant_matmul_situ_quant](examples/arch35/test_aclnn_quant_matmul_situ_quant.cpp) | 通过<br>[aclnnQuantMatmulSituQuant](docs/aclnnQuantMatmulSituQuant.md)<br>调用QuantMatmulSituQuant算子。 |
  | aclnn接口（x2为ND格式） | [test_aclnn_quant_matmul_situ_quant_nd](examples/arch35/test_aclnn_quant_matmul_situ_quant_nd.cpp) | 通过<br>[aclnnQuantMatmulSituQuant](docs/aclnnQuantMatmulSituQuant.md)<br>调用QuantMatmulSituQuant算子。 |
  | PyTorch API | - | 通过<br>[quant_matmul_situ_quant](docs/torchapi_quant_matmul_situ_quant.md)<br>调用QuantMatmulSituQuant算子。 |
