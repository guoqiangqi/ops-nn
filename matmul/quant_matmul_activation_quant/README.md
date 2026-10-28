# QuantMatmulActivationQuant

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

融合[MX量化](../../docs/zh/context/quant_mode_introduction.md)矩阵乘、偏置相加、激活和动态MX量化，支持批量矩阵乘及batch维广播。激活支持GELU、SwiGLU、SiLU；输入输出支持FP8，GELU还支持FP4。x1使用ND格式，x2支持ND和FRACTAL_NZ格式。

### 量化矩阵乘

令$A=\operatorname{op}(x1)\in\mathbb{R}^{M\times K}$、$B=\operatorname{op}(x2)\in\mathbb{R}^{K\times N}$，其中op按`transpose_x1`、`transpose_x2`解释输入矩阵。省略batch下标，对每个广播后的batch分别计算：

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

## 激活能力对照表

以下转置限制指实际参与计算的转置状态，适用于ACLNN参数`transposeX1`及算子属性`transpose_x1`。PyTorch通过矩阵和对应scale的转置视图表达；所有场景均支持x2转置。

| 激活 | 数据类型 | ND权重：x1转置 | NZ权重：x1转置 | 原始N约束 | 输出宽度H |
| --- | --- | --- | --- | --- | --- |
| GELU（tanh/erf） | FP8 | 支持 | 支持 | ND：N > 0；NZ：N > 1 | N |
| GELU（tanh/erf） | FP4 | 支持 | 不支持 | N为正偶数 | N |
| SwiGLU | FP8 | 支持 | 不支持 | N为64的正整数倍 | N/2 |
| SiLU | FP8 | 支持 | 不支持 | ND：N > 0；NZ：N > 1 | N |

- FP8为`FLOAT8_E4M3FN`或`FLOAT8_E5M2`，y与x1类型一致。ND权重允许x1、x2分别选择两种FP8类型；NZ权重的x2仅支持`FLOAT8_E4M3FN`。
- FP4场景中，x1、x2、y均为`FLOAT4_E2M1`，仅支持GELU。
- 所有输入和输出scale均为`FLOAT8_E8M0`。SiLU保留完整N列，不受SwiGLU的N为64倍数限制。

## 参数说明

以下使用算子注册名称；ACLNN和PyTorch的参数名、默认值以各自接口文档为准。shape示例按不转置的逻辑布局表示，`B1`、`B2`为输入batch维，`B`为两者右对齐广播后的batch维；`K64=ceil(K/64)`、`H64=ceil(H/64)`。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| x1 | 输入 | 左矩阵，shape为`[B1...,M,K]`。 | FLOAT8_E4M3FN、FLOAT8_E5M2、FLOAT4_E2M1 | ND |
| x2 | 输入 | 右矩阵，逻辑shape为`[B2...,K,N]`。类型组合见上表。 | FLOAT8_E4M3FN、FLOAT8_E5M2、FLOAT4_E2M1 | ND、FRACTAL_NZ |
| bias | 可选输入 | 加在激活前的FP32偏置，支持`[N]`；仅当输出为三维时还支持`[B,1,N]`。 | FLOAT32 | ND |
| x1_scale | 可选输入 | x1的分组scale，shape为`[B1...,M,K64,2]`；当前MX模式必须提供。 | FLOAT8_E8M0 | ND |
| x2_scale | 可选输入 | x2的分组scale，shape为`[B2...,K64,N,2]`；当前MX模式必须提供。 | FLOAT8_E8M0 | ND |
| y | 输出 | 量化结果，逻辑shape为`[B...,M,H]`，类型与x1一致。 | FLOAT8_E4M3FN、FLOAT8_E5M2、FLOAT4_E2M1 | ND |
| y_scale | 输出 | 输出分组scale，shape为`[B...,M,H64,2]`。 | FLOAT8_E8M0 | ND |
| transpose_x1 | 可选属性 | <ul><li>是否转置x1的最后两轴，支持范围见激活能力对照表。</li><li>默认值：false。</li></ul> | BOOL | - |
| transpose_x2 | 可选属性 | <ul><li>是否转置x2的最后两轴。</li><li>默认值：false。</li></ul> | BOOL | - |
| group_size | 可选属性 | <ul><li>输入量化的M、N、K分组大小，仅支持0或4295032864，均表示[1,1,32]。</li><li>默认值：0。</li></ul> | INT64 | - |
| activation_type | 可选属性 | <ul><li>支持"gelu_tanh"、"gelu_erf"、"swiglu"、"silu"。</li><li>默认值："gelu_tanh"。</li></ul> | STRING | - |
| y_dtype | 可选属性 | <ul><li>输出y的GE数据类型枚举值，必须与x1的数据类型一致。</li><li>默认值：DT_FLOAT8_E4M3FN。</li></ul> | INT64 | - |
| quant_mode | 可选属性 | <ul><li>仅支持"mx"。</li><li>默认值："mx"。</li></ul> | STRING | - |
| round_mode | 可选属性 | <ul><li>FP8仅支持"rint"；FP4支持"rint"、"floor"、"round"。</li><li>分别表示就近取偶数、向负无穷、就近且中点远离零舍入。</li><li>默认值："rint"。</li></ul> | STRING | - |
| scale_alg | 可选属性 | <ul><li>FP8支持0、1；FP4支持0、2。公式见动态MX量化。</li><li>默认值：0。</li></ul> | INT64 | - |
| dst_type_max | 可选属性 | <ul><li>仅在scale_alg=2时生效，支持0或[6,12]，0等价于6。</li><li>默认值：0.0。</li></ul> | FLOAT | - |

x1_scale、x2_scale在算子注册中为可选输入，但当前仅支持的MX模式要求二者均非空，不会自动补充scale。

## 约束说明

- 不支持空Tensor。x1、x2的逻辑rank为2～6，scale的rank为3～7；scale的batch维必须与对应输入逐维一致，不能独立广播。
- 支持连续Tensor及最后两轴的转置视图；对应scale转置时交换倒数第3、倒数第2轴，末维2不变。bias及输出需连续。
- FP4要求K > 2、N为偶数，且输入矩阵的物理内轴为偶数：x1不转置时K为偶数，转置时M为偶数；x2不转置时N为偶数，转置时K为偶数。
- NZ权重还要求K、N均大于1，并满足FRACTAL_NZ的存储shape及补零要求。
- 所有逻辑维度均为已知正整数。x1、x2的每个逻辑维度及广播后的batch维乘积不超过$2^{32}-1$，激活前输出元素数不超过$2^{63}-1$。
- <term>Ascend 950PR&950DT系列产品</term>采用确定性实现。

完整shape、转置和NZ存储约束见[ND接口](docs/aclnnQuantMatmulActivationQuant.md#约束说明)与[WeightNZ接口](docs/aclnnQuantMatmulActivationQuantWeightNz.md#约束说明)。PyTorch的FP4打包方式见[PyTorch接口](docs/torchapi_quant_matmul_activation_quant.md#fp4打包)。

## 调用说明

| 调用方式 | 样例 | 说明 |
| --- | --- | --- |
| ACLNN，ND权重 | [GELU示例](examples/arch35/test_aclnn_quant_matmul_gelu_mx_quant.cpp)、[SwiGLU示例](examples/arch35/test_aclnn_quant_matmul_swiglu_mx_quant.cpp) | 调用[aclnnQuantMatmulActivationQuant](docs/aclnnQuantMatmulActivationQuant.md)。 |
| ACLNN，NZ权重 | [GELU示例](examples/arch35/test_aclnn_quant_matmul_gelu_mx_quant_weight_nz.cpp) | 调用[aclnnQuantMatmulActivationQuantWeightNz](docs/aclnnQuantMatmulActivationQuantWeightNz.md)。 |
| PyTorch | [调用示例](docs/torchapi_quant_matmul_activation_quant.md#调用示例) | 按x2的ND或FRACTAL_NZ格式自动选择ACLNN接口。 |

环境准备与执行方式见[编译与运行样例](../../docs/zh/context/compile_and_run_sample.md)、[PyTorch扩展安装](../../torch_extension/README.md)。测试组织与运行方法见[测试说明](tests/README.md)。
