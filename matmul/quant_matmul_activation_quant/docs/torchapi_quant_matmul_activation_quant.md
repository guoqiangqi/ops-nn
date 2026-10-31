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

- 接口功能：融合MX（Microscaling，微缩放）量化矩阵乘、激活和动态MX量化，返回量化结果`y`及分组scale `y_scale`。支持GELU（Gaussian Error Linear Unit，高斯误差线性单元）的tanh/erf形式、SiLU（Sigmoid Linear Unit，Sigmoid线性单元）及SwiGLU（Swish Gated Linear Unit，Swish门控线性单元），x2可使用ND或FRACTAL_NZ格式。

- 计算流程：先完成MX量化矩阵乘及偏置相加，再计算激活，最后执行动态MX量化。

以下公式省略batch下标，$X_1$、$X_2$表示按转置状态解释后的矩阵，形状分别为$(M,K)$、$(K,N)$。

### MX量化矩阵乘

沿K轴按`group_sizes`指定的大小分组，每组矩阵乘结果乘以对应的输入scale，再累加并加上bias，得到$C$：

$$
C_{m,n}=\sum_{j=0}^{L-1}\left[
\left(\sum_{t=0}^{g_j-1}X_{1,m,jg_K+t}\,X_{2,jg_K+t,n}\right)
S_{1,m,j}\,S_{2,j,n}\right]+b_n
$$

其中，$g_M$、$g_N$、$g_K$分别为M、N、K方向的分组大小，当前固定为$(1,1,32)$；$L=\lceil K/g_K\rceil$，$g_j=\min(g_K,K-jg_K)$。$S_1$、$S_2$分别表示`x1_scale`、`x2_scale`中第$j$组的scale，实际存储形状见参数和约束说明。矩阵乘采用FP32累加，bias在激活前相加；未传入bias时，$b_n=0$。

### 激活

对矩阵乘结果$C$应用指定的激活函数，得到$A$：

- `activation_type="gelu_tanh"`：GELU的tanh近似。

  $$
  A=\frac{C}{2}\left[1+\tanh\left(\sqrt{\frac{2}{\pi}}\left(C+0.044715C^3\right)\right)\right]
  $$

- `activation_type="gelu_erf"`：GELU的erf形式。

  $$
  A=\frac{C}{2}\left[1+\operatorname{erf}\left(\frac{C}{\sqrt{2}}\right)\right]
  $$

- `activation_type="silu"`：逐元素计算SiLU。

  $$
  A=\operatorname{SiLU}(C)=\frac{C}{1+e^{-C}}
  $$

- `activation_type="swiglu"`：将$C$沿最后一维等分为左半部分$G$和右半部分$U$，对$G$计算SiLU后与$U$逐元素相乘。

  $$
  C=[G\mid U],\qquad A=\operatorname{SiLU}(G)\odot U=\frac{G}{1+e^{-G}}\odot U
  $$

上述激活均在FP32中计算。记激活后的输出宽度为$H$：GELU和SiLU的$H=N$，SwiGLU的$H=N/2$。

### 动态MX量化

将激活结果按就近取偶数（RNE）舍入为BF16，再沿最后一维每32个元素划为一组。最后一组不足32个元素时补0参与scale计算，补齐元素不写入输出。

$$
V_i=\operatorname{BF16}_{RNE}(A_i),\qquad a=\max_i|V_i|,\qquad s=2^e
$$

每组共用一个scale $s$，按`round_mode`转换为输出数据类型$D$：

$$
Q_i=\begin{cases}
\operatorname{FP32}(V_i/s), & D\text{为FP8}\\
\operatorname{BF16}_{RNE}(V_i/s), & D\text{为FP4}
\end{cases},\qquad y_i=\operatorname{Cast}_{D,\,\mathrm{round\_mode}}(Q_i)
$$

`y_scale`使用FLOAT8_E8M0存储scale。第$j$组写入`y_scale[..., m, j // 2, j % 2]`，输出形状为`(..., M, ceil(H/64), 2)`。

各`scale_alg`的计算公式及特殊值处理见[动态MX量化](../README.md#动态mx量化)。

## 函数原型

通过`cann_ops_nn.quant_matmul_activation_quant`调用：

```python
cann_ops_nn.quant_matmul_activation_quant(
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
    dst_type_max=0.0
)
```

## 参数说明

所有Tensor须位于同一NPU设备，且不支持空Tensor。下表中的shape均为逻辑形状，FP4的打包形状见[布局与存储](#布局与存储)。`batch1`、`batch2`表示各输入前0～4个batch维，`batch`表示右对齐广播后的batch维；没有batch维时省略该部分。

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| x1 | Tensor | 必选 | 左矩阵，对应公式中的$X_1$，使用ND格式。 | torch.float8_e4m3fn、torch.float8_e5m2；FP4使用torch.uint8打包 | 2～6维，`(batch1,M,K)` |
| x2 | Tensor | 必选 | 右矩阵，对应公式中的$X_2$，使用ND或FRACTAL_NZ格式。NZ不支持torch.float8_e5m2。 | torch.float8_e4m3fn、torch.float8_e5m2；FP4使用torch.uint8打包 | 2～6维，`(batch2,K,N)` |
| x2_scale | Tensor | 必选 | x2的分组scale，对应公式中的$S_2$，使用ND格式。 | torch.float8_e8m0fnu | 3～7维，`(batch2,ceil(K/64),N,2)` |
| x1_scale | Tensor | 可选 | x1的分组scale，对应公式中的$S_1$，使用ND格式。默认None，但当前MX模式必须传入。 | torch.float8_e8m0fnu | 3～7维，`(batch1,M,ceil(K/64),2)` |
| bias | Tensor | 可选 | 激活前相加的偏置，对应公式中的$b$，使用ND格式。默认None，表示不加偏置；三维形式仅用于三维输出，B等于广播后的batch大小。 | torch.float32 | `(N,)`或`(B,1,N)` |
| output_dtype | int | 可选 | y的逻辑类型枚举，支持291、292、296，须与x1的逻辑类型一致。默认None，使用x1的逻辑类型。 | - | - |
| x1_dtype | int | 可选 | x1的逻辑类型枚举，支持291、292、296。默认None，由Tensor的dtype推导；FP4必须指定296。 | - | - |
| x2_dtype | int | 可选 | x2的逻辑类型枚举，ND支持291、292、296，NZ支持292、296。默认None，由Tensor的dtype推导；FP4必须指定296。 | - | - |
| x1scale_dtype | int | 可选 | x1_scale的逻辑类型枚举，仅支持293。默认None，由Tensor的dtype推导。 | - | - |
| x2scale_dtype | int | 可选 | x2_scale的逻辑类型枚举，仅支持293。默认None，由Tensor的dtype推导。 | - | - |
| group_sizes | List[int] | 可选 | 输入量化的分组大小。默认None；支持None、空列表、`[0,0,0]`或`[1,1,32]`，均使用`[1,1,32]`。 | - | - |
| activation_type | str | 可选 | 激活类型。支持"gelu_tanh"、"gelu_erf"、"silu"、"swiglu"，默认"gelu_tanh"。 | - | - |
| quant_mode | str | 可选 | 量化模式。仅支持"mx"，默认"mx"。 | - | - |
| round_mode | str | 可选 | 输出量化的舍入模式。默认"rint"，表示就近取偶数；FP4还支持"floor"（向负无穷取整）、"round"（就近取整，中间值远离0）。 | - | - |
| scale_alg | int | 可选 | 输出scale的计算方法：0为OCP共享指数算法，1按FP8最大有限值计算，2按dst_type_max指定的范围计算。FP8支持0、1，FP4支持0、2。默认0，None等价于0。 | - | - |
| dst_type_max | float | 可选 | 算法2使用的目标范围上限。默认0.0（等价于6.0），还支持[6.0,12.0]内的有限值；其他算法忽略该参数。 | - | - |

类型枚举对应关系如下。FP8、E8M0使用原生dtype时可省略对应的类型参数；显式指定输入类型只会重新解释已有数据，不执行数值转换。

| 逻辑数据类型 | 枚举值 | Tensor的存储类型 |
| --- | --- | --- |
| FLOAT8_E5M2 | 291 | torch.float8_e5m2 |
| FLOAT8_E4M3FN | 292 | torch.float8_e4m3fn |
| FLOAT8_E8M0 | 293 | torch.float8_e8m0fnu |
| FLOAT4_E2M1 | 296 | torch.uint8，每字节打包两个FP4元素 |

## 返回值说明

返回`(y, y_scale)`，两者均位于x1所在的NPU设备。H为激活后的逻辑输出宽度：GELU、SiLU取N，SwiGLU取N/2。

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| y | Tensor | 必选 | 动态量化结果，逻辑类型与x1一致。 | torch.float8_e4m3fn、torch.float8_e5m2；FP4使用torch.uint8打包 | FP8为`(batch,M,H)`；FP4为`(batch,M,H/2)` |
| y_scale | Tensor | 必选 | 每32个输出元素对应的scale，两个相邻scale存放在末维2中。 | torch.float8_e8m0fnu | `(batch,M,ceil(H/64),2)` |

## 约束说明

- 该接口用于量化前向计算，支持单算子模式调用；当前扩展未提供反向梯度接口或TorchAir图转换适配。

### 数据类型与形状

- x1、x2的逻辑维数为2～6，不支持空Tensor；K必须相等，batch维按右对齐方式广播。两个输入scale的batch维须分别与对应矩阵逐维一致。
- 各逻辑维度及广播后的batch维乘积不超过$2^{32}-1$，激活前输出元素数不超过$2^{63}-1$。
- 两个输入scale和输出scale均为FLOAT8_E8M0。矩阵及输出支持以下逻辑类型组合：

| x1 | x2 | y | x2格式 |
| --- | --- | --- | --- |
| FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT8_E4M3FN | ND、FRACTAL_NZ |
| FLOAT8_E5M2 | FLOAT8_E4M3FN | FLOAT8_E5M2 | ND、FRACTAL_NZ |
| FLOAT8_E4M3FN | FLOAT8_E5M2 | FLOAT8_E4M3FN | ND |
| FLOAT8_E5M2 | FLOAT8_E5M2 | FLOAT8_E5M2 | ND |
| FLOAT4_E2M1 | FLOAT4_E2M1 | FLOAT4_E2M1 | ND、FRACTAL_NZ |

| activation_type | 数据类型 | N的要求 | x2为ND时的x1布局 | x2为NZ时的x1布局 |
| --- | --- | --- | --- | --- |
| "gelu_tanh"、"gelu_erf" | FP8 | N > 0 | 支持转置视图 | 支持转置视图 |
| "gelu_tanh"、"gelu_erf" | FP4 | 正偶数 | 支持转置视图 | 不支持转置视图 |
| "silu" | FP8 | N > 0 | 支持转置视图 | 不支持转置视图 |
| "swiglu" | FP8 | 64的正整数倍 | 支持转置视图 | 不支持转置视图 |

x2均支持转置视图。x2为NZ时，K、N均须大于1。FP4仅支持GELU，K > 2，连续存储布局的最内轴必须为偶数；NZ场景还要求K、N均为偶数。

### 布局与存储

本接口通过Tensor视图表达转置。FP8输入的shape始终按`x1=(batch1,M,K)`、`x2=(batch2,K,N)`传入，scale的shape保持参数表所示的顺序。

例如，使用按`(K,M)`存储的x1和对应scale时，分别交换矩阵的最后两轴、scale的倒数第3和第2轴：

```python
# x1_base.shape=(K,M)，x1_scale_base.shape=(ceil(K/64),M,2)
x1 = x1_base.transpose(-1, -2)
x1_scale = x1_scale_base.transpose(-3, -2)
```

FP4使用`torch.uint8`存储，每字节的低4位对应前一个元素，高4位对应后一个元素。调用时设置`x1_dtype=x2_dtype=296`；`output_dtype`可省略或指定296。矩阵的Tensor形状如下，batch维省略：

| 输入 | 连续布局 | 转置视图 |
| --- | --- | --- |
| x1 | `(M,K/2)` | 由`(K,M/2)`转置得到`(M/2,K)` |
| x2 | `(K,N/2)` | 由`(N,K/2)`转置得到`(K/2,N)` |

scale按逻辑M、N、K构造，两个相邻的scale存放在末维2中；scale不按FP4方式打包。

ND输入支持非连续Tensor，但所有访问位置须处于底层存储范围内。NZ权重仅支持完整存储及其末两轴转置视图，`storage_offset()`须为0；物理NZ布局由`torch_npu`管理。

## 确定性/Batch一致性

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT系列产品</term>：
  - 确定性说明：默认支持确定性计算。
  - Batch一致性说明：默认支持[Batch一致性](../../../docs/zh/context/batch_consistency.md)，无需额外开启开关。在相同运行环境下，保持N、K、数据类型、布局及激活/量化属性不变，且同一Token的x1、x1_scale及其对应的x2、x2_scale、bias数据不变时，仅改变batch大小、M大小、Token的位置或组合，该Token对应的y和y_scale保持逐比特一致。
<!-- end id7 -->

## 调用示例

需安装配套的`torch`、`torch_npu`及本仓库的PyTorch扩展，安装方法见[PyTorch扩展说明](../../../torch_extension/README.md)。

### FP8

以下示例使用SwiGLU和NZ权重。将`activation_type`改为`"gelu_tanh"`、`"gelu_erf"`或`"silu"`可使用其他激活；使用ND权重时，省略`npu_format_cast`这一行。

```python
import torch
import torch_npu
import cann_ops_nn

m, k, n = 5, 64, 128
activation_type = "swiglu"
x1 = torch.randn(m, k).to(torch.float8_e4m3fn).npu()
x2 = torch.randn(k, n).to(torch.float8_e4m3fn).npu()
x2 = torch_npu.npu_format_cast(x2, 29)  # FRACTAL_NZ

scale_k = (k + 63) // 64
# E8M0的字节编码127表示scale=1。
x1_scale = torch.full((m, scale_k, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
x2_scale = torch.full((scale_k, n, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
bias = torch.zeros(n, dtype=torch.float32).npu()

y, y_scale = cann_ops_nn.quant_matmul_activation_quant(
    x1, x2, x2_scale, x1_scale=x1_scale, bias=bias,
    activation_type=activation_type, scale_alg=1,
)
h = n // 2 if activation_type == "swiglu" else n
assert tuple(y.shape) == (m, h)
assert tuple(y_scale.shape) == (m, (h + 63) // 64, 2)
print(y.cpu(), y_scale.cpu())
```

### FP4

以下示例使用ND权重和GELU。输出y以uint8打包，scale的shape按逻辑输出宽度N计算。

```python
import torch
import torch_npu
import cann_ops_nn

m, k, n = 5, 64, 128
# 0x22表示两个值为1的FLOAT4_E2M1元素。
x1 = torch.full((m, k // 2), 0x22, dtype=torch.uint8).npu()
x2 = torch.full((k, n // 2), 0x22, dtype=torch.uint8).npu()
scale_k = (k + 63) // 64
x1_scale = torch.full((m, scale_k, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
x2_scale = torch.full((scale_k, n, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()

y, y_scale = cann_ops_nn.quant_matmul_activation_quant(
    x1, x2, x2_scale, x1_scale=x1_scale,
    x1_dtype=296, x2_dtype=296, output_dtype=296,
    activation_type="gelu_tanh", scale_alg=2, dst_type_max=6.0,
)
assert tuple(y.shape) == (m, n // 2)
assert tuple(y_scale.shape) == (m, (n + 63) // 64, 2)
print(y.cpu(), y_scale.cpu())
```
