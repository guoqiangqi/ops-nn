# quant_matmul_activation_quant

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

- 接口功能：

  融合量化的矩阵乘、激活以及动态量化，按x2格式封装ND或WeightNZ接口。当前支持激活为GELU、SwiGLU和SiLU、MX量化模式。输入`x1`、`x2`为FP8或FP4量化矩阵，必选输入`x2_scale`、`x1_scale`为MX量化缩放因子，`bias`为偏置项；矩阵乘结果经激活函数后做动态量化，输出量化结果`y`和量化尺度`y_scale`。Torch的逻辑视图固定按`(..., M, K)`和`(..., K, N)`传入；FP4在PyTorch侧以uint8双元素打包，连续非转置布局的被打包轴物理长度减半，转置布局则由stride决定被打包轴，由C++桥接层恢复逻辑维度。M/N/K不通过相等维度猜测转置，ACLNN根据最后两维stride处理转置视图。

各激活的FP8/FP4、ND/WeightNZ、转置及输出宽度限制见[激活能力对照表](../README.md#激活能力对照表)。表中的`transposeX1/X2`在本接口中通过Tensor及对应scale的转置视图表达。

- 计算公式：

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

    - SiLU：逐元素计算`SiLU(matmulOut)`（`SiLU(x) = x * sigmoid(x)`），结果以RNE舍入为BF16后执行MX量化，输出保留原始N列。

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

  - FP8缩放算法选择：
    - `scale_alg=0`使用OCP共享指数算法，与[DynamicMxQuant](../../../quant/dynamic_mx_quant/README.md)、[SwigluMxQuant](../../../quant/swiglu_mx_quant/README.md)的OCP语义一致，不会根据目标FP8最大有限值额外上调scale；归一化结果位于FP8表示边界外时，输出由底层FP8类型转换语义决定。
    - `scale_alg=1`使用BLAS算法，按目标FP8最大有限值计算scale并将E8M0指数向上取整，可降低边界值量化溢出的风险。输入可能触及FP8表示边界且业务要求有限输出时，建议使用该算法。
    - 在相同输出dtype、32元素分组和`scale_alg`下，融合算子只是在量化前增加矩阵乘和激活，scale生成方式以及FP8转换规则与拆分调用小算子保持一致。

## 函数原型

通过`cann_ops_nn.quant_matmul_activation_quant`调用，返回`(y, y_scale)`。

```python
def quant_matmul_activation_quant(x1, x2, x2_scale, *, x1_scale=None, bias=None,
    output_dtype=None, x1_dtype=None, x2_dtype=None, x1scale_dtype=None, x2scale_dtype=None,
    group_sizes=None, activation_type="gelu_tanh", quant_mode="mx", round_mode="rint",
    scale_alg=0, dst_type_max=0.0):
    ...
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `x1` | Tensor | 必选 | 矩阵乘运算中的左矩阵。数据格式为ND。逻辑形状为`(..., M, K)`；FP4以uint8双元素打包，非转置连续布局通常为末轴`K/2`，转置布局的打包轴由stride决定，显式dtype=296时恢复逻辑维度。可传入最后两轴转置后的Tensor视图。 | torch.float8_e4m3fn、torch.float8_e5m2、torch.uint8（FP4双元素打包，显式dtype=296） | 2-6维，逻辑形状`(..., M, K)` |
| `x2` | Tensor | 必选 | 矩阵乘运算中的右矩阵。数据格式为ND或FRACTAL_NZ。逻辑形状为`(..., K, N)`；ND FP4以uint8双元素打包，非转置连续布局通常为末轴`N/2`，转置布局的打包轴由stride决定，显式dtype=296时恢复逻辑维度。WeightNZ的物理存储形状由torch_npu管理。可传入最后两轴转置后的Tensor视图。 | torch.float8_e4m3fn、torch.float8_e5m2、torch.uint8（FP4双元素打包，显式dtype=296） | 2-6维，逻辑形状`(..., K, N)` |
| `x2_scale` | Tensor | 必选 | 矩阵乘计算时x2的MX量化缩放因子。数据格式为ND。batch维须与`x2`一致。 | torch.float8_e8m0fnu | `(..., ceil(K/64), N, 2)` |
| `x1_scale` | Tensor | 必选 | 矩阵乘计算时x1的MX量化缩放因子。数据格式为ND。batch维须与`x1`一致。 | torch.float8_e8m0fnu | `(..., M, ceil(K/64), 2)` |
| `bias` | Tensor | 可选 | 矩阵乘运算后累加的偏置。数据格式为ND。 | float32 | `(N,)`，三维输出时也支持`(B,1,N)` |
| `output_dtype` | int | 可选 | 输出`y`的数据类型枚举值，必须与`x1`的逻辑数据类型一致。支持292（E4M3FN）、291（E5M2）、296（E2M1）。默认值None，使用`x1`的逻辑类型；FP4须显式指定296，输出按uint8打包。 | int | - |
| `x1_dtype` | int | 可选 | `x1`的数据类型枚举值。不传入时根据`x1`的scalar_type自动推导。 | int | - |
| `x2_dtype` | int | 可选 | `x2`的数据类型枚举值。不传入时根据`x2`的scalar_type自动推导。 | int | - |
| `x1scale_dtype` | int | 可选 | `x1_scale`的数据类型枚举值。不传入时根据`x1_scale`的scalar_type自动推导。 | int | - |
| `x2scale_dtype` | int | 可选 | `x2_scale`的数据类型枚举值。不传入时根据`x2_scale`的scalar_type自动推导。 | int | - |
| `group_sizes` | List[int] | 可选 | 分组量化大小`[groupSizeM, groupSizeN, groupSizeK]`，仅支持None、[0,0,0]或[1,1,32]，均使用[1,1,32]分组。 | list | `(3,)` |
| `activation_type` | str | 可选 | 激活函数类型，支持`"gelu_tanh"`、`"gelu_erf"`、`"swiglu"`、`"silu"`，默认值`"gelu_tanh"`。 | string | - |
| `quant_mode` | str | 可选 | 量化模式，当前支持`"mx"`，默认值`"mx"`。 | string | - |
| `round_mode` | str | 可选 | 舍入模式。当`output_dtype`为FLOAT4_E2M1时，支持`"rint"`、`"floor"`、`"round"`；当`output_dtype`为FLOAT8_E4M3FN/FLOAT8_E5M2时，仅支持`"rint"`。默认值`"rint"`。 | string | - |
| `scale_alg` | int | 可选 | 缩放算法。当`output_dtype`为FLOAT4_E2M1时，支持取值0和2，0表示场景1，2表示场景3（开启`dst_type_max`）；当`output_dtype`为FLOAT8_E4M3FN/FLOAT8_E5M2时，支持取值0和1，0表示场景1，1表示场景2。默认值0。 | int | - |
| `dst_type_max` | float | 可选 | 目标数据类型最大值，用于量化范围控制。当`scale_alg`为0或1时必须为0.0；当`scale_alg`为2时，支持0.0或[6.0,12.0]内的有限值，0.0等价于6.0。默认值0.0。 | float32 | - |

`x1_scale`虽在函数签名中默认为None，当前MX模式仍必须传入。dtype参数使用整数编码：291为E5M2，292为E4M3FN，293为E8M0，296为E2M1。FP8/E8M0使用原生dtype时可省略对应参数；显式dtype仅重新解释已有数据，不执行数值转换。

## 返回值说明

| 输出名 | 输出类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `y` | Tensor | 必选 | 动态量化后的矩阵乘及激活计算结果。 | torch.float8_e4m3fn、torch.float8_e5m2、torch.uint8（FP4双元素打包，显式dtype=296） | FP8 GELU/SiLU：`(..., M, N)`；FP8 SwiGLU：`(..., M, N/2)`；FP4 GELU打包后为`(..., M, N/2)` |
| `y_scale` | Tensor | 必选 | 动态量化后每个分组对应的量化尺度，最后一维固定为2。 | torch.float8_e8m0fnu | `(..., M, CeilDiv(H, 64), 2)`，GELU和SiLU时H=N，SwiGLU时H=N/2 |

## 约束说明

- 该接口支持单算子模式调用。
- 不支持空Tensor。各逻辑维度及广播后的batch维乘积不超过$2^{32}-1$，激活前输出元素数不超过$2^{63}-1$。
- ND输入支持非连续Tensor的连续化处理；NZ权重仅支持连续矩阵或最后两轴的转置视图。
- 本接口不暴露转置参数，内部调用aclnn时transposeX1、transposeX2固定为false，转置只能通过Tensor的stride表达：
  - `x1`的逻辑shape始终为`(..., M, K)`，`x2`的逻辑shape始终为`(..., K, N)`。
  - 以下stride以FP8为例，FP4打包轴的步长须按uint8存储计算。需要转置时，以最后两维的转置视图传入：`x1`的stride为`(..., 1, M)`，`x2`的stride为`(..., 1, K)`；不转置时stride为正常的连续步长，`x1`为`(..., K, 1)`，`x2`为`(..., N, 1)`。
  - 接口依据最后两维的shape和stride识别转置；仅当这两维均为1时，不根据stride翻转转置状态。
- 令`B = CeilDiv(K, 64)`。`x1_scale`的输入view shape始终为`(..., M, B, 2)`，`x2_scale`始终为`(..., B, N, 2)`；最后一维的2个scale值不参与转置。转置时view shape不变，`x1_scale`尾三维stride为`(2, 2M, 1)`，`x2_scale`为`(2, 2B, 1)`；非转置时分别为`(2B, 2, 1)`和`(2N, 2, 1)`。`x1`与`x1_scale`、`x2`与`x2_scale`的转置布局必须分别一致。
- `x1`、`x2`的逻辑Tensor均支持2-6维；NZ的内部存储形状由torch_npu管理。
- `x2`为NZ时支持E4M3FN或显式声明为E2M1的FP4打包数据；不支持E5M2。
- WeightNZ路径要求`K`、`N`大于1；FP8 GELU支持x1转置，FP4 GELU、SwiGLU和SiLU要求x1不转置。ND路径的转置组合见激活能力对照表。
- `x1`、`x2`的batch维度（除最后两维外的维度）支持广播（右对齐），如`x1=(1,M,K)`、`x2=(8,K,N)`输出`(8,M,N)`。
- `x1_scale`、`x2_scale`必须传入，其batch维度（除最后三维外的维度）的数量和每一维的值必须与对应的`x1`、`x2`完全一致；对应输入为2D时，该输入的scale须为3D。
- `x1_scale`、`x2_scale`最后一维必须为2。
- `group_sizes`若传入，必须包含三个元素`[groupSizeM, groupSizeN, groupSizeK]`，每个元素取值范围为[0, 65535]，当前MX场景仅支持[0, 0, 0]、[1, 1, 32]。
- GELU、SwiGLU和SiLU的输出类型都必须与`x1_dtype`或`x1`的逻辑数据类型一致。
- 下表列出支持的数据类型组合；SwiGLU和SiLU仅支持其中的FP8组合：

  | x1            | x2            | x1_scale   |  x2_scale    | bias             | y                         | y_scale      |
  |---------------|---------------|-------------|-------------|------------------|---------------------------|-------------|
  | torch.float8_e4m3fn | torch.float8_e4m3fn | torch.float8_e8m0fnu | torch.float8_e8m0fnu | None/torch.float32  | torch.float8_e4m3fn | torch.float8_e8m0fnu |
  | torch.float8_e5m2   | torch.float8_e4m3fn | torch.float8_e8m0fnu | torch.float8_e8m0fnu | None/torch.float32  | torch.float8_e5m2 | torch.float8_e8m0fnu |
  | torch.float8_e5m2   | torch.float8_e5m2 | torch.float8_e8m0fnu | torch.float8_e8m0fnu | None/torch.float32  | torch.float8_e5m2 | torch.float8_e8m0fnu |
  | torch.float8_e4m3fn | torch.float8_e5m2 | torch.float8_e8m0fnu | torch.float8_e8m0fnu | None/torch.float32  | torch.float8_e4m3fn | torch.float8_e8m0fnu |
  | torch.uint8（FP4双元素打包，显式dtype=296） | torch.uint8（FP4双元素打包，显式dtype=296） | torch.float8_e8m0fnu | torch.float8_e8m0fnu | None/torch.float32  | torch.uint8（FP4双元素打包，显式dtype=296） | torch.float8_e8m0fnu |

- MXFP4场景约束（`x1`、`x2`、`y`实际数据类型均为`torch.uint8`，逻辑类型由dtype参数296指定）：
  - 仅支持GELU，要求K>2、N为偶数。x1、x2的存储内轴在打包前须为偶数，每个uint8存储两个FP4元素；转置视图的打包轴由stride确定。
  - 当`x2`为NZ格式时，`x1`不支持转置。
  - `scale_alg`仅支持取值0和2。
  - 当`scale_alg`为2时，`dst_type_max`支持取值0.0和6.0-12.0。
  - `round_mode`支持`"rint"`、`"floor"`、`"round"`。

## 确定性计算

默认支持确定性计算。

## 调用示例

- 单算子模式调用

  - GELU FP8场景示例：

    ```python
    import math
    import torch
    import torch_npu
    import cann_ops_nn

    m, k, n = 5, 64, 128
    group_size = 32
    # x1 物理形状 (M, K)；x2 物理形状 (K, N)
    x1 = torch.randn(m, k, dtype=torch.float32).to(torch.float8_e4m3fn).npu()
    x2 = torch.randn(k, n, dtype=torch.float32).to(torch.float8_e4m3fn).npu()
    x2_nz = torch_npu.npu_format_cast(x2, 29) # 29为NZ格式
    # E8M0的字节编码127表示1.0。
    x1_scale = torch.full((m, math.ceil(k / group_size / 2), 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
    x2_scale = torch.full((math.ceil(k / group_size / 2), n, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()

    y, y_scale = torch.ops.cann_ops_nn.quant_matmul_activation_quant(
        x1, x2_nz, x2_scale, x1_scale=x1_scale, bias=None,
        activation_type="gelu_tanh", quant_mode="mx", round_mode="rint",
        scale_alg=0, dst_type_max=0.0)
    print("y: ", y.cpu())
    print("y_scale: ", y_scale.cpu())
    ```

  - SwiGLU FP8场景示例：

    ```python
    import math
    import torch
    import torch_npu
    import cann_ops_nn

    m, k, n = 5, 64, 128  # SwiGLU中的n是矩阵乘原始输出宽度，必须是64的倍数
    group_size = 32
    x1 = torch.randn(m, k, dtype=torch.float32).to(torch.float8_e4m3fn).npu()
    x2 = torch.randn(k, n, dtype=torch.float32).to(torch.float8_e4m3fn).npu()
    x2_nz = torch_npu.npu_format_cast(x2, 29)  # 29为NZ格式
    # E8M0的字节编码127表示1.0。
    x1_scale = torch.full((m, math.ceil(k / group_size / 2), 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
    x2_scale = torch.full((math.ceil(k / group_size / 2), n, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
    bias = torch.zeros(n, dtype=torch.float32).npu()  # bias按原始n传入，在SwiGLU split前相加

    y, y_scale = torch.ops.cann_ops_nn.quant_matmul_activation_quant(
        x1, x2_nz, x2_scale, x1_scale=x1_scale, bias=bias,
        activation_type="swiglu", quant_mode="mx", round_mode="rint",
        scale_alg=1, dst_type_max=0.0)
    # y shape: (M, N/2)；y_scale shape: (M, CeilDiv(N/2, 64), 2)
    print("y: ", y.cpu())
    print("y_scale: ", y_scale.cpu())
    ```

  - SiLU FP8场景示例（ND，N=65）：

    SiLU输出为`y=[..., M, N]`、`y_scale=[..., M, ceil(N/64), 2]`。本例取N=65，展示输出保留全部65列，无需满足SwiGLU的64倍数限制。

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    m, k, n = 5, 64, 65
    x1 = torch.randn(m, k, dtype=torch.float32).to(torch.float8_e4m3fn).npu()
    x2 = torch.randn(k, n, dtype=torch.float32).to(torch.float8_e4m3fn).npu()  # 保持ND格式

    scale_k = (k + 63) // 64
    # E8M0的字节编码127表示1.0；分别构造x1、x2的单位scale。
    x1_scale = torch.full((m, scale_k, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
    x2_scale = torch.full((scale_k, n, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()

    y, y_scale = torch.ops.cann_ops_nn.quant_matmul_activation_quant(
        x1, x2, x2_scale, x1_scale=x1_scale, bias=None,
        activation_type="silu", quant_mode="mx", round_mode="rint",
        scale_alg=1, dst_type_max=0.0)

    # SiLU不做N/2 split：y为(5, 65)，y_scale为(5, 2, 2)。
    assert tuple(y.shape) == (m, n)
    assert tuple(y_scale.shape) == (m, (n + 63) // 64, 2)
    print("y shape:", tuple(y.shape))
    print("y_scale shape:", tuple(y_scale.shape))
    ```

  - FP4场景示例：

    ```python
    import math
    import torch
    import torch_npu
    import cann_ops_nn

    m, k, n = 5, 64, 128
    group_size = 32
    # x1 物理形状 (M, K//2)；x2 物理形状 (K, N//2)，FP4双nibble打包为uint8末维减半
    x1 = torch.randint(0, 256, (m, k // 2), dtype=torch.uint8).npu()
    x2 = torch.randint(0, 256, (k, n // 2), dtype=torch.uint8).npu()
    x2_nz = torch_npu.npu_format_cast(x2, 29) # 29为NZ格式
    # E8M0的字节编码127表示1.0。
    x1_scale = torch.full((m, math.ceil(k / group_size / 2), 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
    x2_scale = torch.full((math.ceil(k / group_size / 2), n, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()

    y, y_scale = torch.ops.cann_ops_nn.quant_matmul_activation_quant(
        x1, x2_nz, x2_scale, x1_scale=x1_scale, bias=None,
        output_dtype=296,
        x1_dtype=296,
        x2_dtype=296,
        activation_type="gelu_tanh", quant_mode="mx", round_mode="rint",
        scale_alg=0, dst_type_max=0.0)
    # y 物理形状 (M, N//2)，FP4双nibble打包为uint8末维减半，y_scale 物理形状(M, CeilDiv(N, 64), 2)
    print("y: ", y.cpu())
    print("y_scale: ", y_scale.cpu())
    ```

## SwiGLU支持范围

`activation_type="swiglu"`在完整FP32矩阵乘结果加bias后，沿最后一维按`C=[gate | linear]`连续等分，计算`SiLU(gate) * linear`，将SwiGLU结果以RNE舍入为BF16后执行MX量化。

- 原始`N`必须为正数且是64的倍数；输出宽度`N/2`可有32列尾块。
- `x1`、`x2`为E4M3FN或E5M2，`y`的数据类型必须与`x1`一致；输入和输出scale为E8M0。
- `x2`支持ND或WeightNZ，具体数据类型和转置组合见[激活能力对照表](../README.md#激活能力对照表)。
- `bias`可为空；非空时为FP32`[N]`，三维输出场景还支持`[B,1,N]`。bias在split之前作用于完整原始N宽度，不接受`[N/2]`。
- 输入rank为2～6，batch轴右对齐广播；scale的batch维必须与对应输入一致。
- `quant_mode="mx"`、`round_mode="rint"`、`scale_alg=0/1`；group size为默认值或`[1,1,32]`。

SwiGLU输出形状为`y=[...,M,N/2]`、`y_scale=[...,M,ceil((N/2)/64),2]`。GELU和SiLU输出宽度仍为N。两个32元素量化组构成一个64元素scale存储组，末尾不足的元素不写入y。

ND与WeightNZ接口约束分别见[aclnnQuantMatmulActivationQuant](aclnnQuantMatmulActivationQuant.md)和[aclnnQuantMatmulActivationQuantWeightNz](aclnnQuantMatmulActivationQuantWeightNz.md)。

### PyTorch扩展约定

`x1_scale`在当前MX模式必须提供，不会自动使用单位scale。输出在x1所在NPU设备分配，所有输入、scale和bias须位于同一NPU设备。

`output_dtype=None`使用x1的逻辑数据类型（提供`x1_dtype`时使用该值）。FP4通过uint8打包数据调用时，须设置`x1_dtype=x2_dtype=output_dtype=296`；输出y的物理尾轴为逻辑尾轴的一半，y_scale保持E8M0布局。
