# QuantMatmulActivationQuant

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|<term>Ascend 950PR&950DT系列产品</term>|√|
|<term>Atlas A3系列产品</term>|×|
|<term>Atlas A2系列产品</term>|×|
|<term>Atlas 200I/500 A2推理产品</term>|×|
|<term>Atlas推理系列产品</term>|×|
|<term>Atlas训练系列产品</term>|×|

## 功能说明

- 算子功能：融合量化的矩阵乘、激活以及动态量化，当前支持激活为GELU、SwiGLU和SiLU、MX [量化模式](../../docs/zh/context/quant_mode_introduction.md)。支持FP8（FLOAT8_E4M3FN/FLOAT8_E5M2）和FP4（FLOAT4_E2M1）数据类型输入输出。x2支持ND和NZ两种数据格式，当x2为NZ格式时通过[aclnnQuantMatmulActivationQuantWeightNz](docs/aclnnQuantMatmulActivationQuantWeightNz.md)接口调用，当x2为ND格式时通过[aclnnQuantMatmulActivationQuant](docs/aclnnQuantMatmulActivationQuant.md)接口调用。

各激活的数据类型、ND/WeightNZ格式、转置及输出形状限制见[激活能力对照表](#激活能力对照表)。

- 计算公式：

  - <term>Ascend 950PR&950DT系列产品</term>：

    - QuantMatmul MX量化模式：

      $$
      matmulOut[m,n] = \sum_{j=0}^{kLoops-1} x1Scale[m,j]\,x2Scale[j,n]\!\sum_{k=j\cdot gsK}^{\min((j+1)\cdot gsK,K)-1} x1[m,k]x2[k,n]+bias[n]
      $$

      其中，gsM、gsN、gsK分别为groupSizeM、groupSizeN、groupSizeK，当前取值为[1,1,32]；kLoops=ceil(K/gsK)。公式省略batch下标，x1、x2表示按转置状态解释后的矩阵，每32个K轴元素对应一个scale，相邻两个scale合并存储在末维2中。矩阵乘及bias相加得到FP32结果；bias未传入时取0，三维bias按对应batch取值。

    - 激活计算公式：

      - GELU（tanh，高性能近似）：

        $$
        activationOut=0.5 * matmulOut * (1 + tanh( \sqrt{2 / \pi} * (matmulOut + 0.044715 * matmulOut^{3})))
        $$

      - GELU（erf）：

        $$
        activationOut=GELU(matmulOut)=0.5 * matmulOut * (1 + erf(matmulOut / \sqrt{2}))
        $$

      - SwiGLU：原始N必须为正数且是64的倍数。先在完整FP32矩阵乘结果上加bias，再沿尾轴按`matmulOut=[gate | linear]`连续等分：

        $$
        activationOut=SiLU(gate) * linear
        $$

        SwiGLU结果以RNE舍入为BF16后执行MX量化，输出宽度为原始N的二分之一。

      - SiLU：在完整FP32矩阵乘结果上加bias，逐元素计算
        `SiLU(matmulOut)`（`SiLU(x) = x * sigmoid(x)`），再以RNE舍入为BF16后执行MX量化。输出保留原始N列。

    - 动态量化计算公式：

      所有激活结果均先按就近取偶数（RNE）舍入为BF16，再沿尾轴按32个元素分组；最后一组不足32个元素时补0参与计算。对一组$V_i$，令$a=\max_i|V_i|$。下列公式用于$a>0$且有限的情况，零值和特殊值处理见本节末尾。

      $$
      V_i=\operatorname{BF16}_{RNE}(activationOut_i),\qquad
      p=\lfloor\log_2 a\rfloor
      $$

      - 场景1，当`scale_alg=0`时，使用OCP共享指数算法：

        $$
        shared\_exp=\max(-127,p-emax),\qquad mxscale=2^{shared\_exp}
        $$

        emax为目标数据类型最大有限值的无偏指数：

        | DataType | emax |
        | :---: | :---: |
        | FLOAT4_E2M1 | 2 |
        | FLOAT8_E4M3FN | 8 |
        | FLOAT8_E5M2 | 15 |

      - 场景2，当`scale_alg=1`时，仅支持FP8，使用BLAS缩放算法：
        - 以目标类型最大有限值$F_{max}$计算块缩放因子。FLOAT8_E4M3FN的$F_{max}=448$，FLOAT8_E5M2的$F_{max}=57344$。

          $$
          S_{fp32}=\operatorname{FP32}\left(a\cdot\operatorname{FP32}(1/F_{max})\right)
          $$

        - 将缩放因子的指数向上取整，得到E8M0可表示的scale：

          $$
          shared\_exp=\max(-127,\lceil\log_2 S_{fp32}\rceil),\qquad
          mxscale=2^{shared\_exp}
          $$

      - 场景3，当`scale_alg=2`时，仅支持FLOAT4_E2M1。令$d$为`dst_type_max`的FP32值，传入0时取$d=6$：
        - 当$d=6$或$d=7$时（包括`dst_type_max=0`），按严格大于阈值的条件决定指数是否加1；等于阈值时不进位：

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

      上述场景均使用同组的mxscale量化各元素。FP8在FP32中归一化；FP4在归一化后还需按RNE舍入为BF16，再按`round_mode`转换：

      $$
      U_i=\begin{cases}
      \operatorname{FP32}(V_i/mxscale), & \text{FP8}\\
      \operatorname{BF16}_{RNE}(V_i/mxscale), & \text{FP4}
      \end{cases},\qquad
      P_i=\operatorname{Cast}_{D,\,\mathrm{round\_mode}}(U_i)
      $$

      $D$为输出数据类型。$P_i$按原位置写入`y`；第j组的mxscale写入`y_scale[...,m,j//2,j%2]`，无需调用者再做交织处理。

      - scale使用E8M0编码，有限值$2^e$的字节编码为$e+127$；编码0表示$2^{-127}$，不是数值0。
      - 全零组的量化结果为0，scale写入编码0；为凑齐scale末维2而补出的槽位也写入编码0。
      - $S_{fp32}=0$时，共享指数取-127。OCP及场景3中$d\in\{6,7\}$的路径在scale编码为0时，将该组量化结果置0。
      - 含NaN或Inf的组，scale写入编码255（NaN）。

### FP8缩放算法选择

- `scale_alg=0`使用OCP共享指数算法，与[DynamicMxQuant](../../quant/dynamic_mx_quant/README.md)、[SwigluMxQuant](../../quant/swiglu_mx_quant/README.md)的OCP语义一致。该算法按最大指数直接生成2的整数次幂scale，不会根据目标FP8最大有限值额外上调scale；归一化结果位于FP8表示边界外时，输出由底层FP8类型转换语义决定。
- `scale_alg=1`使用BLAS算法，按目标FP8最大有限值计算scale并将E8M0指数向上取整，可降低边界值量化溢出的风险。输入可能触及FP8表示边界且业务要求有限输出时，建议使用该算法。
- 在相同输出dtype、32元素分组和`scale_alg`下，融合算子只是在量化前增加矩阵乘和激活，scale生成方式以及FP8转换规则与拆分调用小算子保持一致。

## 激活能力对照表

以下均为MX量化模式，`N`表示矩阵乘的原始输出宽度，`H`表示激活后的输出宽度。GELU包含`gelu_tanh`和`gelu_erf`，SwiGLU、SiLU分别对应`swiglu`、`silu`。

| 激活 | 输入/输出类型 | x2格式 | transposeX1 | transposeX2 | 原始N约束 | 输出宽度H | scaleAlg | roundMode |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GELU | FP8 | ND | false/true | false/true | N > 0，无额外对齐要求 | N | 0/1 | rint |
| GELU | FP8 | WeightNZ | false/true | false/true | N > 1，无额外对齐要求 | N | 0/1 | rint |
| GELU | FP4 | ND | false/true | false/true | 正偶数 | N | 0/2 | rint/floor/round |
| GELU | FP4 | WeightNZ | false | false/true | 正偶数 | N | 0/2 | rint/floor/round |
| SwiGLU | FP8 | ND | false/true | false/true | 正数且为64的倍数 | N/2 | 0/1 | rint |
| SwiGLU | FP8 | WeightNZ | false | false/true | 正数且为64的倍数 | N/2 | 0/1 | rint |
| SiLU | FP8 | ND | false/true | false/true | N > 0，无额外对齐要求，可为65 | N | 0/1 | rint |
| SiLU | FP8 | WeightNZ | false | false/true | N > 1，无额外对齐要求，可为65 | N | 0/1 | rint |

- **SiLU逐元素计算，不做N/2 split，输出保留完整N列；SwiGLU的N为64倍数限制不适用于SiLU。SwiGLU和SiLU均不支持FP4。**
- FP8场景中，`x1`和`y`同为FLOAT8_E4M3FN或同为FLOAT8_E5M2；ND的`x2`可为这两种类型，WeightNZ的`x2`仅支持FLOAT8_E4M3FN。FP4场景中，`x1`、`x2`、`y`均为FLOAT4_E2M1。所有场景的输入和输出scale均为E8M0。
- 输出逻辑shape统一为`y=[..., M, H]`、`y_scale=[..., M, ceil(H/64), 2]`。因此SiLU的`y_scale=[..., M, ceil(N/64), 2]`，N=65时为`[..., M, 2, 2]`；FP4在PyTorch侧的`y`按uint8双元素打包，物理尾轴为H/2。
- 表中的`transposeX1/X2`为ACLNN参数，对应算子属性`transpose_x1/x2`；PyTorch API通过Tensor及对应scale的转置视图表达。WeightNZ还要求K > 1；FP4还要求K > 2且x1、x2的内轴为偶数。

ND和WeightNZ分别通过[aclnnQuantMatmulActivationQuant](docs/aclnnQuantMatmulActivationQuant.md)和[aclnnQuantMatmulActivationQuantWeightNz](docs/aclnnQuantMatmulActivationQuantWeightNz.md)调用；[PyTorch API](docs/torchapi_quant_matmul_activation_quant.md)按x2格式选择接口。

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
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">FLOAT8_E4M3FN, FLOAT8_E5M2, FLOAT4_E2M1</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">ND</span></td>
  </tr>
  <tr>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">x2</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">输入</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">矩阵乘运算中的右矩阵。</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">FLOAT8_E4M3FN, FLOAT8_E5M2, FLOAT4_E2M1</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">FRACTAL_NZ, ND</span></td>
  </tr>
  <tr>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">bias</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">可选输入</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">矩阵乘运算后累加的偏置，对应公式中的bias。</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">FLOAT32</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">ND</span></td>
  </tr>
  <tr>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">x1_scale</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">可选输入</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">矩阵乘计算时，量化参数的缩放因子，当前MX模式必须提供，对应公式的x1Scale。</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">FLOAT8_E8M0</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">ND</span></td>
  </tr>
  <tr>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">x2_scale</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">可选输入</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">矩阵乘计算时，量化参数的缩放因子，当前MX模式必须提供，对应公式的x2Scale。</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">FLOAT8_E8M0</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">ND</span></td>
  </tr>
  <tr>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">y</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">输出</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">动态量化后的矩阵乘及激活计算结果。</span></td>
    <td class="tg-zgfj"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">FLOAT8_E4M3FN, FLOAT8_E5M2, FLOAT4_E2M1</span></td>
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
| group_size | m、n、k方向的量化分组大小。仅支持0或4295032864，均表示[1,1,32]；非零值按`(groupSizeM << 32) \| (groupSizeN << 16) \| groupSizeK`编码，高16位须为0。 | 0 |
| activation_type | 激活函数类型，支持"gelu_tanh"、"gelu_erf"、"swiglu"和"silu"。 | "gelu_tanh" |
| y_dtype | 输出y的数据类型，必须与x1一致。 | DT_FLOAT8_E4M3FN |
| quant_mode | 量化模式，当前支持"mx"。 | "mx" |
| round_mode | 舍入模式。当y为FLOAT4_E2M1时支持"rint"、"floor"、"round"；当y为FLOAT8时仅支持"rint"。 | "rint" |
| scale_alg | 缩放算法。当y为FLOAT4_E2M1时支持0和2；当y为FLOAT8时支持0和1。 | 0 |
| dst_type_max | 目标数据类型最大值，用于量化范围控制。当scale_alg为0或1时必须为0.0；当scale_alg为2时支持0.0或[6.0,12.0]内的有限值，0.0等价于6.0。 | 0.0 |

## 约束说明

- 不支持空tensor。
- x1、x2逻辑shape支持2～6维，batch维右对齐广播；输入scale为3～7维，batch维须与对应矩阵逐维一致。
- x1_scale、x2_scale在算子注册中为可选输入，但当前MX模式必须提供。
- ND输入支持[非连续Tensor](../../docs/zh/context/non_contiguous_tensor.md)的连续化处理；NZ权重仅支持连续矩阵或最后两轴转置视图。转置时对应scale交换倒数第3、倒数第2轴，末维2不变。
- 各逻辑维度和广播后的batch维乘积不超过$2^{32}-1$，激活前输出元素数不超过$2^{63}-1$。
- 输入和输出支持以下数据类型组合:

    | x1            | x2            | x1_scale    | x2_scale    | bias         | y                         | y_scale      |
    |---------------|---------------|-------------|-------------|--------------|---------------------------|-------------|
    | FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT8_E4M3FN             | FLOAT8_E8M0 |
    | FLOAT8_E5M2   | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT8_E5M2               | FLOAT8_E8M0 |
    | FLOAT8_E5M2   | FLOAT8_E5M2   | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT8_E5M2               | FLOAT8_E8M0 |
    | FLOAT8_E4M3FN | FLOAT8_E5M2   | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT8_E4M3FN             | FLOAT8_E8M0 |
    | FLOAT4_E2M1   | FLOAT4_E2M1   | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT4_E2M1               | FLOAT8_E8M0 |

  - x2为FLOAT8_E5M2时仅支持ND格式，不支持NZ格式。
  - GELU、SwiGLU和SiLU场景y的数据类型都由x1的数据类型决定，必须保持一致；SwiGLU和SiLU仅支持MXFP8，不支持MXFP4。
  - MXFP4场景约束（x1、x2、y数据类型均为FLOAT4_E2M1）：
    - scale_alg仅支持取值0和2。
    - 当scale_alg为2时，dst_type_max支持取值0.0和6.0-12.0。
    - round_mode支持"rint"、"floor"、"round"。
    - x1和x2的内轴必须为偶数，且k必须大于2。
    - y的N维度必须为偶数。
    - 当x2为NZ格式时，x1不支持转置。

## 调用说明

  | 调用方式   | 样例代码           | 说明                                         |
  | ---------------- | --------------------------- | --------------------------------------------------- |
  | ACLNN：GELU + MXQuant，ND权重 | [test_aclnn_quant_matmul_gelu_mx_quant](examples/arch35/test_aclnn_quant_matmul_gelu_mx_quant.cpp) | 使用[aclnnQuantMatmulActivationQuant](docs/aclnnQuantMatmulActivationQuant.md)，激活为`gelu_tanh`，输出宽度为N。 |
  | ACLNN：GELU + MXQuant，WeightNZ权重 | [test_aclnn_quant_matmul_gelu_mx_quant_weight_nz](examples/arch35/test_aclnn_quant_matmul_gelu_mx_quant_weight_nz.cpp) | 先转换权重，再调用[aclnnQuantMatmulActivationQuantWeightNz](docs/aclnnQuantMatmulActivationQuantWeightNz.md)，激活为`gelu_tanh`。 |
  | ACLNN：SwiGLU + MXQuant，ND权重 | [test_aclnn_quant_matmul_swiglu_mx_quant](examples/arch35/test_aclnn_quant_matmul_swiglu_mx_quant.cpp) | 使用[aclnnQuantMatmulActivationQuant](docs/aclnnQuantMatmulActivationQuant.md)，激活为`swiglu`，包含`[N]` FP32 bias，输出宽度为N/2。 |
  | PyTorch API | - | 通过<br>[quant_matmul_activation_quant](docs/torchapi_quant_matmul_activation_quant.md)<br>调用QuantMatmulActivationQuant算子。 |

## SwiGLU支持范围

`activation_type="swiglu"`在完整FP32矩阵乘结果加bias后，沿最后一维按`C=[gate | linear]`连续等分，计算`SiLU(gate) * linear`，将SwiGLU结果以RNE舍入为BF16后执行MX量化。

- 原始`N`必须为正数且是64的倍数；输出宽度`N/2`可有32列尾块。
- `x1`、`x2`为E4M3FN或E5M2，`y`的数据类型必须与`x1`一致；输入和输出scale为E8M0。
- `x2`支持ND或WeightNZ，具体数据类型和转置组合见[激活能力对照表](#激活能力对照表)。
- `bias`可为空；非空时为FP32`[N]`，三维输出场景还支持`[B,1,N]`。bias在split之前作用于完整原始N宽度，不接受`[N/2]`。
- 输入rank为2～6，batch轴右对齐广播；scale的batch维必须与对应输入一致。
- `quant_mode="mx"`、`round_mode="rint"`、`scale_alg=0/1`；group size为默认值或`[1,1,32]`。

SwiGLU输出形状为`y=[...,M,N/2]`、`y_scale=[...,M,ceil((N/2)/64),2]`。GELU和SiLU输出宽度仍为N。两个32元素量化组构成一个64元素scale存储组，末尾不足的元素不写入y。

ND与WeightNZ接口约束分别见[aclnnQuantMatmulActivationQuant](docs/aclnnQuantMatmulActivationQuant.md)和[aclnnQuantMatmulActivationQuantWeightNz](docs/aclnnQuantMatmulActivationQuantWeightNz.md)。
