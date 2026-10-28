# quant_matmul_activation_quant

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

融合MX量化矩阵乘、偏置相加、激活和动态MX量化，返回量化结果及其scale。支持batch维广播；按x2的ND或FRACTAL_NZ格式，分别调用[ND接口](aclnnQuantMatmulActivationQuant.md)或[WeightNZ接口](aclnnQuantMatmulActivationQuantWeightNz.md)。

### 量化矩阵乘

令$A\in\mathbb{R}^{M\times K}$、$B\in\mathbb{R}^{K\times N}$分别为x1、x2按Tensor视图及FP4打包规则解释后的逻辑矩阵。省略batch下标，对每个广播后的batch分别计算：

$$
C_{m,n}=
\sum_{g=0}^{\lceil K/32\rceil-1}
S^A_{m,g}S^B_{g,n}
\sum_{k=32g}^{\min(32g+32,K)-1} A_{m,k}B_{k,n}
+b_{m,n}
$$

$S^A$、$S^B$分别是`x1_scale`、`x2_scale`按K轴每32个元素解释的scale；相邻两个scale合并存储在末维2中。$b$为`bias`广播后的偏置，未传入时为0。矩阵乘及偏置相加得到FP32结果$C$。

### 激活

| activation_type | 激活结果$Z$ | 输出宽度H |
| --- | --- | --- |
| `"gelu_tanh"` | $0.5C\left(1+\tanh\left(\sqrt{2/\pi}(C+0.044715C^3)\right)\right)$ | N |
| `"gelu_erf"` | $0.5C\left(1+\operatorname{erf}(C/\sqrt{2})\right)$ | N |
| `"silu"` | $C/(1+\exp(-C))$ | N |
| `"swiglu"` | $G/(1+\exp(-G))\odot L$，其中$G=C_{:,\ 0:N/2}$、$L=C_{:,\ N/2:N}$ | N/2 |

N为激活前矩阵乘结果的列数，$\odot$表示逐元素相乘。SwiGLU先对完整N列加偏置，再沿尾轴连续等分为G、L。所有激活均按就近取偶数（RNE）将结果舍入为BF16：

$$
V=\operatorname{BF16}_{RNE}(Z)
$$

### 动态MX量化

将V的每行沿尾轴按32个元素分组，最后一组不足32个元素时补0参与计算。对任一组，令$a=\max_i|V_i|$；当$a>0$且有限时，定义：

$$
p=\lfloor\log_2 a\rfloor,\qquad
r(t)=\operatorname{FP32}\!\left(a\cdot\operatorname{FP32}(1/t)\right)
$$

共享指数按`scale_alg`计算：

$$
E=
\begin{cases}
p-e_{\max}, & \mathrm{scale\_alg}=0\quad(\mathrm{OCP})\\
\lceil\log_2 r(F_{\max})\rceil, & \mathrm{scale\_alg}=1\quad(\mathrm{BLAS},\ \mathrm{FP8})\\
p-2+\mathbf{1}_{\,a>d\,2^{p-2}}, & \mathrm{scale\_alg}=2,\ d\in\{6,7\}\\
\lceil\log_2 r(d)\rceil, & \mathrm{scale\_alg}=2,\ d\notin\{6,7\}
\end{cases}
$$

其中，$d$仅用于FP4的`scale_alg=2`：`dst_type_max=0`时取6，否则取`dst_type_max`的FP32值（范围[6,12]）。$\mathbf{1}$为条件指示函数，条件成立取1，否则取0；等于阈值时不进位。

| 输出类型D | 最大有限值$F_{\max}$ | 最大无偏指数$e_{\max}$ |
| --- | --- | --- |
| FLOAT8_E4M3FN | 448 | 8 |
| FLOAT8_E5M2 | 57344 | 15 |
| FLOAT4_E2M1 | 6 | 2 |

得到共享scale及量化结果：

$$
e=\max(-127,E),\qquad s=2^e
$$

$$
U_i=
\begin{cases}
\operatorname{FP32}(V_i/s), & \mathrm{FP8}\\
\operatorname{BF16}_{RNE}(V_i/s), & \mathrm{FP4}
\end{cases},
\qquad P_i=\operatorname{Cast}_{D,\ \mathrm{round\_mode}}(U_i)
$$

OCP不会根据$F_{\max}$额外上调scale，超出目标类型范围的值按该类型的转换规则处理。

$P_i$按原位置写入`y`；第j组的$s_j$写入`y_scale[...,m,j//2,j%2]`。scale使用E8M0编码：有限值$s=2^e$的字节编码为$e+127$，**编码0表示$2^{-127}$，不是数值0**。边界处理如下：

- 全零组的量化结果为0，scale写入编码0；为凑齐scale末维2而补出的槽位也写入编码0。
- OCP及`scale_alg=2`且$d\in\{6,7\}$的路径中，有限组的scale编码为0时，该组量化结果置0。
- 含NaN或Inf的组，scale写入编码255（NaN）。

## 函数原型

导入`cann_ops_nn`后，通过`cann_ops_nn.quant_matmul_activation_quant`调用，也可使用`torch.ops.cann_ops_nn.quant_matmul_activation_quant`。前三个参数允许按位置传入，其余参数必须使用关键字：

```python
def quant_matmul_activation_quant(
    x1,
    x2,
    x2_scale,
    *,
    x1_scale=None,
    bias=None,
    output_dtype=None,
    x1_dtype=None,
    x2_dtype=None,
    x1scale_dtype=None,
    x2scale_dtype=None,
    group_sizes=None,
    activation_type="gelu_tanh",
    quant_mode="mx",
    round_mode="rint",
    scale_alg=0,
    dst_type_max=0.0,
):
    ...
```

## 参数说明

所有Tensor必须位于同一NPU设备。dtype覆盖参数描述已有数据的编码，**不会执行数据类型转换**；使用原生FP8和E8M0 Tensor时可省略这些参数。

| 参数 | Python类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| x1 | Tensor | 必选 | 左矩阵，ND格式；FP8使用原生dtype，FP4使用uint8打包。 |
| x2 | Tensor | 必选 | 右矩阵，支持ND或FRACTAL_NZ；类型组合见约束说明。 |
| x2_scale | Tensor | 必选 | x2沿K轴每32个元素的scale，E8M0、ND格式。 |
| x1_scale | Optional[Tensor] | None | x1的分组scale，E8M0、ND格式。当前MX模式必须提供，None不表示单位scale。 |
| bias | Optional[Tensor] | None | FP32、ND格式偏置；支持`[N]`，仅当输出为三维时还支持`[B,1,N]`。None表示不加偏置。 |
| output_dtype | Optional[int] | None | 输出类型编码，必须与x1的逻辑类型一致；默认取x1_dtype，未设置x1_dtype时取x1.dtype。 |
| x1_dtype | Optional[int] | None | x1的逻辑类型编码，默认取x1.dtype。FP4必须设为296。 |
| x2_dtype | Optional[int] | None | x2的逻辑类型编码，默认取x2.dtype。FP4必须设为296。 |
| x1scale_dtype | Optional[int] | None | x1_scale的逻辑类型编码，默认取其dtype；uint8承载E8M0编码时设为293。 |
| x2scale_dtype | Optional[int] | None | x2_scale的逻辑类型编码，默认取其dtype；uint8承载E8M0编码时设为293。 |
| group_sizes | Optional[List[int]] | None | 输入量化分组`[M方向,N方向,K方向]`，仅支持`[1,1,32]`。None、`[]`、`[0,0,0]`均使用该默认分组。 |
| activation_type | str | "gelu_tanh" | 支持"gelu_tanh"、"gelu_erf"、"swiglu"、"silu"。FP4仅支持前两种。 |
| quant_mode | str | "mx" | 仅支持"mx"。 |
| round_mode | str | "rint" | FP8仅支持"rint"；FP4支持"rint"、"floor"、"round"，分别表示就近取偶数、向负无穷、就近且中点远离零舍入。 |
| scale_alg | Optional[int] | 0 | FP8支持0、1；FP4支持0、2；None按0处理。公式见动态MX量化。 |
| dst_type_max | float | 0.0 | 仅在scale_alg=2时生效，支持0或[6,12]，0等价于6。 |

dtype覆盖参数使用整数编码，不能直接传入`torch.dtype`对象：

| 编码 | 逻辑类型 | PyTorch承载方式 |
| --- | --- | --- |
| 291 | FLOAT8_E5M2 | `torch.float8_e5m2` |
| 292 | FLOAT8_E4M3FN | `torch.float8_e4m3fn` |
| 293 | FLOAT8_E8M0 | `torch.float8_e8m0fnu`，或已编码的uint8配合scale dtype参数 |
| 296 | FLOAT4_E2M1 | `torch.uint8`，每字节打包两个FP4元素 |

## 返回值说明

返回`(y, y_scale)`，设备与x1一致。令`B`为输入batch维右对齐广播的结果；GELU、SiLU的`H=N`，SwiGLU的`H=N/2`。

| 返回值 | dtype | PyTorch Tensor shape |
| --- | --- | --- |
| y（FP8） | 与x1的逻辑FP8类型一致 | `[B...,M,H]` |
| y（FP4） | torch.uint8 | `[B...,M,H/2]`，逻辑shape为`[B...,M,H]` |
| y_scale | torch.float8_e8m0fnu | `[B...,M,ceil(H/64),2]` |

## 约束说明

### 类型与形状

- FP8输入允许x1、x2分别使用E4M3FN或E5M2；FRACTAL_NZ的x2仅支持E4M3FN。FP4要求x1、x2、y均为E2M1，仅支持GELU，不能与FP8混用。
- 不支持空Tensor。x1、x2为2～6维，scale为3～7维；scale的batch维必须与对应矩阵逐维一致。
- SwiGLU要求原始N为64的正整数倍；GELU、SiLU不要求N按64对齐。NZ权重要求K、N均大于1。
- 所有逻辑维度必须为已知正整数；单维、batch及总元素数上限与ACLNN接口一致。

FP8输入或FP4解包后的有效逻辑shape如下；`B1`、`B2`分别为x1、x2的batch维，`K64=ceil(K/64)`：

| 输入 | 有效逻辑shape |
| --- | --- |
| x1 | `[B1...,M,K]` |
| x2 | `[B2...,K,N]` |
| x1_scale | `[B1...,M,K64,2]` |
| x2_scale | `[B2...,K64,N,2]` |

### 转置视图

本接口没有transpose参数。矩阵转置通过最后两轴的转置视图表达，对应scale必须交换倒数第3、倒数第2轴。以FP8为例：

| 输入 | 连续底层Tensor shape | 传入的视图 |
| --- | --- | --- |
| x1 | `[B1...,K,M]` | `x1_base.transpose(-1,-2)`，shape为`[B1...,M,K]` |
| x1_scale | `[B1...,K64,M,2]` | `x1_scale_base.transpose(-3,-2)`，shape为`[B1...,M,K64,2]` |
| x2 | `[B2...,N,K]` | `x2_base.transpose(-1,-2)`，shape为`[B2...,K,N]` |
| x2_scale | `[B2...,N,K64,2]` | `x2_scale_base.transpose(-3,-2)`，shape为`[B2...,K64,N,2]` |

只支持连续布局及上述转置视图，bias须连续。ND权重支持全部激活的x1转置；NZ权重仅FP8 GELU支持x1转置，FP4 GELU、SwiGLU、SiLU不支持。所有支持场景均允许x2转置，完整组合见[激活能力对照表](../README.md#激活能力对照表)。

### FP4打包

FP4使用uint8承载，每字节打包两个E2M1元素，且必须同时指定`x1_dtype=296`和`x2_dtype=296`。普通uint8整数Tensor不会自动量化为FP4。

下表省略batch维，转置视图由连续底层Tensor的最后两轴交换得到：

| 输入 | 不转置的uint8 shape | 转置视图的构造 | 传入的uint8 shape |
| --- | --- | --- | --- |
| x1 | `[M,K/2]` | 从`[K,M/2]`执行`transpose(-1,-2)` | `[M/2,K]` |
| x2 | `[K,N/2]` | 从`[N,K/2]`执行`transpose(-1,-2)` | `[K/2,N]` |

scale仍按逻辑M、K、N确定shape，不随uint8打包缩小。要求K > 2、N为偶数；x1不转置时K为偶数，转置时M为偶数；x2转置时K为偶数。输出y的uint8尾轴为N/2。NZ存储布局由格式转换接口管理，具体要求见[WeightNZ接口](aclnnQuantMatmulActivationQuantWeightNz.md#x2的nz存储布局)。

## 确定性计算

<term>Ascend 950PR&950DT系列产品</term>采用确定性实现。

## 调用示例

先完成[PyTorch扩展安装](../../../torch_extension/README.md)，并使用支持本算子、FP8/E8M0类型及目标设备的PyTorch、torch_npu和CANN环境。

### FP8：ND权重

```python
import torch
import torch_npu
import cann_ops_nn

torch.npu.set_device(0)
m, k, n = 4, 64, 128

def unit_scale(shape):
    # E8M0编码127表示1.0；这里重解释字节编码，不进行数值转换。
    return torch.full(shape, 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()

x1 = torch.ones((m, k), dtype=torch.float32).to(torch.float8_e4m3fn).npu()
x2 = torch.ones((k, n), dtype=torch.float32).to(torch.float8_e4m3fn).npu()
x1_scale = unit_scale((m, (k + 63) // 64, 2))
x2_scale = unit_scale(((k + 63) // 64, n, 2))

y, y_scale = cann_ops_nn.quant_matmul_activation_quant(
    x1, x2, x2_scale,
    x1_scale=x1_scale,
    activation_type="swiglu",
    scale_alg=1,
)
assert y.shape == (m, n // 2)
assert y_scale.shape == (m, (n // 2 + 63) // 64, 2)
```

将`activation_type`改为`"gelu_tanh"`、`"gelu_erf"`或`"silu"`时，y的尾轴为N，y_scale的shape为`[M,ceil(N/64),2]`。

### FP8：NZ权重

沿用上例输入，将x2转换为FRACTAL_NZ，scale保持ND格式：

```python
x2_nz = torch_npu.npu_format_cast(x2, 29)
y, y_scale = cann_ops_nn.quant_matmul_activation_quant(
    x1, x2_nz, x2_scale,
    x1_scale=x1_scale,
    activation_type="swiglu",
    scale_alg=1,
)
assert y.shape == (m, n // 2)
```

### FP4：ND权重

```python
import torch
import torch_npu
import cann_ops_nn

torch.npu.set_device(0)
m, k, n = 4, 64, 128

def unit_scale(shape):
    return torch.full(shape, 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()

# E2M1编码0x2表示1.0，0x22在一个字节中打包两个1.0。
x1 = torch.full((m, k // 2), 0x22, dtype=torch.uint8).npu()
x2 = torch.full((k, n // 2), 0x22, dtype=torch.uint8).npu()
x1_scale = unit_scale((m, (k + 63) // 64, 2))
x2_scale = unit_scale(((k + 63) // 64, n, 2))

y, y_scale = cann_ops_nn.quant_matmul_activation_quant(
    x1, x2, x2_scale,
    x1_scale=x1_scale,
    x1_dtype=296,
    x2_dtype=296,
    output_dtype=296,
    activation_type="gelu_tanh",
    round_mode="rint",
    scale_alg=2,
    dst_type_max=6.0,
)
assert y.dtype == torch.uint8
assert y.shape == (m, n // 2)
assert y_scale.shape == (m, (n + 63) // 64, 2)
```
