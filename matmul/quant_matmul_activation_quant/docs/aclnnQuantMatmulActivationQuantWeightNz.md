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

融合MX量化矩阵乘、偏置相加、激活和动态MX量化，支持批量矩阵乘及batch维广播。x1使用ND格式，x2使用FRACTAL_NZ格式。ND权重请使用[aclnnQuantMatmulActivationQuant](aclnnQuantMatmulActivationQuant.md)。

### 量化矩阵乘

令$A=\operatorname{op}(x1)\in\mathbb{R}^{M\times K}$、$B=\operatorname{op}(x2)\in\mathbb{R}^{K\times N}$，其中op按转置参数解释输入矩阵。省略batch下标，对每个广播后的batch分别计算：

$$
C_{m,n}=
\sum_{g=0}^{\lceil K/32\rceil-1}
S^A_{m,g}S^B_{g,n}
\sum_{k=32g}^{\min(32g+32,K)-1} A_{m,k}B_{k,n}
+b_{m,n}
$$

$S^A$、$S^B$分别是`x1ScaleOptional`、`x2Scale`按K轴每32个元素解释的scale；相邻两个scale合并存储在末维2中。$b$为`biasOptional`广播后的偏置，未传入时为0。矩阵乘及偏置相加得到FP32结果$C$。

### 激活

| activationType | 激活结果$Z$ | 输出宽度H |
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

共享指数按`scaleAlg`计算：

$$
E=
\begin{cases}
p-e_{\max}, & \mathrm{scaleAlg}=0\quad(\mathrm{OCP})\\
\lceil\log_2 r(F_{\max})\rceil, & \mathrm{scaleAlg}=1\quad(\mathrm{BLAS},\ \mathrm{FP8})\\
p-2+\mathbf{1}_{\,a>d\,2^{p-2}}, & \mathrm{scaleAlg}=2,\ d\in\{6,7\}\\
\lceil\log_2 r(d)\rceil, & \mathrm{scaleAlg}=2,\ d\notin\{6,7\}
\end{cases}
$$

其中，$d$仅用于FP4的`scaleAlg=2`：`dstTypeMax=0`时取6，否则取`dstTypeMax`的FP32值（范围[6,12]）。$\mathbf{1}$为条件指示函数，条件成立取1，否则取0；等于阈值时不进位。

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
\qquad P_i=\operatorname{Cast}_{D,\ \mathrm{roundMode}}(U_i)
$$

OCP不会根据$F_{\max}$额外上调scale，超出目标类型范围的值按该类型的转换规则处理。

$P_i$按原位置写入`yOut`；第j组的$s_j$写入`yScaleOut[...,m,j//2,j%2]`。scale使用E8M0编码：有限值$s=2^e$的字节编码为$e+127$，**编码0表示$2^{-127}$，不是数值0**。边界处理如下：

- 全零组的量化结果为0，scale写入编码0；为凑齐scale末维2而补出的槽位也写入编码0。
- OCP及`scaleAlg=2`且$d\in\{6,7\}$的路径中，有限组的scale编码为0时，该组量化结果置0。
- 含NaN或Inf的组，scale写入编码255（NaN）。

## 函数原型

本算子采用[两段式接口](../../../docs/zh/context/two_phase_api.md)：先调用`aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize`获取workspace大小和执行器，再调用`aclnnQuantMatmulActivationQuantWeightNz`执行计算。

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
    aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnQuantMatmulActivationQuantWeightNz(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize

### 参数说明

所有Tensor的数据均位于Device侧。下表列出单参数要求，shape、类型和转置的组合约束见[约束说明](#约束说明)。

<table style="table-layout: fixed; width: 1500px">
<colgroup>
  <col style="width: 300px">
  <col style="width: 90px">
  <col style="width: 170px">
  <col style="width: 350px">
  <col style="width: 230px">
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 110px">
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
  </tr>
</thead>
<tbody>
  <tr>
    <td style="white-space: nowrap">x1（const aclTensor*）</td>
    <td>输入</td>
    <td>量化后的左矩阵。</td>
    <td><ul><li>必选，不支持空Tensor。</li></ul></td>
    <td>FLOAT8_E4M3FN、FLOAT8_E5M2、FLOAT4_E2M1</td>
    <td>ND</td>
    <td>2～6维</td>
    <td>√</td>
  </tr>
  <tr>
    <td style="white-space: nowrap">x2（const aclTensor*）</td>
    <td>输入</td>
    <td>量化后的右矩阵。</td>
    <td><ul><li>必选，不支持空Tensor。</li><li>逻辑shape与NZ存储shape须分别设置，见约束说明。</li></ul></td>
    <td>FLOAT8_E4M3FN、FLOAT4_E2M1</td>
    <td>FRACTAL_NZ</td>
    <td>逻辑2～6维；存储4～8维</td>
    <td>√</td>
  </tr>
  <tr>
    <td style="white-space: nowrap">x1ScaleOptional（const aclTensor*）</td>
    <td>输入</td>
    <td>x1沿K轴的分组scale。</td>
    <td><ul><li>当前MX模式必选，名称中的Optional不表示可以传入nullptr。</li><li>不支持空Tensor。</li></ul></td>
    <td>FLOAT8_E8M0</td>
    <td>ND</td>
    <td>3～7维</td>
    <td>√</td>
  </tr>
  <tr>
    <td style="white-space: nowrap">x2Scale（const aclTensor*）</td>
    <td>输入</td>
    <td>x2沿K轴的分组scale。</td>
    <td><ul><li>必选，不支持空Tensor。</li></ul></td>
    <td>FLOAT8_E8M0</td>
    <td>ND</td>
    <td>3～7维</td>
    <td>√</td>
  </tr>
  <tr>
    <td style="white-space: nowrap">biasOptional（const aclTensor*）</td>
    <td>可选输入</td>
    <td>矩阵乘结果的加性偏置。</td>
    <td><ul><li>传入nullptr表示不加偏置；非空时不支持空Tensor。</li><li>shape限制见约束说明。</li></ul></td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>1维或3维</td>
    <td>×</td>
  </tr>
  <tr>
    <td style="white-space: nowrap">transposeX1（bool）</td>
    <td>输入</td>
    <td>是否转置x1的最后两轴。</td>
    <td>false表示不转置，true表示转置；支持的组合见约束说明。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td style="white-space: nowrap">transposeX2（bool）</td>
    <td>输入</td>
    <td>是否转置x2的最后两轴。</td>
    <td>false表示不转置，true表示转置。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td style="white-space: nowrap">groupSize（int64_t）</td>
    <td>输入</td>
    <td>输入量化在M、N、K方向的分组大小。</td>
    <td>仅支持0或4295032864，均表示分组大小[1,1,32]。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td style="white-space: nowrap">activationType（char*）</td>
    <td>输入</td>
    <td>激活函数类型。</td>
    <td>非空字符串，支持"gelu_tanh"、"gelu_erf"、"swiglu"、"silu"。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td style="white-space: nowrap">quantMode（char*）</td>
    <td>输入</td>
    <td>量化模式。</td>
    <td>非空字符串，仅支持"mx"。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td style="white-space: nowrap">roundMode（char*）</td>
    <td>输入</td>
    <td>输出数据转换的舍入模式。</td>
    <td>非空字符串。"rint"表示就近舍入、中点取偶数；"floor"表示向负无穷舍入；"round"表示就近舍入、中点远离零。类型限制见约束说明。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td style="white-space: nowrap">scaleAlg（int64_t）</td>
    <td>输入</td>
    <td>输出scale的计算算法。</td>
    <td>0：OCP共享指数算法；1：BLAS算法；2：FP4动态范围算法。类型限制见约束说明。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td style="white-space: nowrap">dstTypeMax（double）</td>
    <td>输入</td>
    <td>FP4动态范围算法使用的目标最大值。</td>
    <td>scaleAlg=2时，仅支持0.0或[6.0,12.0]，0.0按6.0处理；其他scaleAlg下不生效，建议传0.0。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td style="white-space: nowrap">yOut（aclTensor*）</td>
    <td>输出</td>
    <td>激活并动态量化后的结果。</td>
    <td><ul><li>必选，不支持空Tensor。</li><li>由调用者按输出shape分配内存。</li></ul></td>
    <td>与x1一致</td>
    <td>ND</td>
    <td>2～6维</td>
    <td>√</td>
  </tr>
  <tr>
    <td style="white-space: nowrap">yScaleOut（aclTensor*）</td>
    <td>输出</td>
    <td>yOut沿尾轴的分组scale。</td>
    <td><ul><li>必选，不支持空Tensor。</li><li>由调用者按输出shape分配内存。</li></ul></td>
    <td>FLOAT8_E8M0</td>
    <td>ND</td>
    <td>3～7维</td>
    <td>√</td>
  </tr>
  <tr>
    <td style="white-space: nowrap">workspaceSize（uint64_t*）</td>
    <td>输出</td>
    <td>返回所需Device侧workspace大小，单位为字节。</td>
    <td>不可为nullptr。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td style="white-space: nowrap">executor（aclOpExecutor**）</td>
    <td>输出</td>
    <td>返回包含算子计算流程的执行器。</td>
    <td>不可为nullptr。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
</tbody>
</table>

### 返回值

aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

第一段接口完成入参校验，主要异常如下：

<table style="table-layout: fixed; width: 1000px">
<colgroup>
  <col style="width: 280px">
  <col style="width: 120px">
  <col style="width: 600px">
</colgroup>
<thead>
  <tr><th>返回值</th><th>错误码</th><th>描述</th></tr>
</thead>
<tbody>
  <tr>
    <td>ACLNN_ERR_PARAM_NULLPTR</td>
    <td>161001</td>
    <td>x1、x2、x1ScaleOptional、x2Scale、yOut、yScaleOut、workspaceSize或executor为空指针。</td>
  </tr>
  <tr>
    <td>ACLNN_ERR_PARAM_INVALID</td>
    <td>161002</td>
    <td>Tensor为空、数据类型或格式不支持、shape不匹配，或字符串为空、属性取值及组合不满足约束。x2的NZ存储shape或视图stride不合法时也返回此错误。</td>
  </tr>
</tbody>
</table>

## aclnnQuantMatmulActivationQuantWeightNz

### 参数说明

<table style="table-layout: fixed; width: 1000px">
<colgroup>
  <col style="width: 280px">
  <col style="width: 120px">
  <col style="width: 600px">
</colgroup>
<thead>
  <tr><th>参数名</th><th>输入/输出</th><th>描述</th></tr>
</thead>
<tbody>
  <tr><td>workspace（void*）</td><td>输入</td><td>Device侧workspace地址，按第一段接口返回的大小申请；大小为0时可传nullptr。</td></tr>
  <tr><td>workspaceSize（uint64_t）</td><td>输入</td><td>workspace大小，单位为字节，由第一段接口获取。</td></tr>
  <tr><td>executor（aclOpExecutor*）</td><td>输入</td><td>第一段接口返回的执行器。</td></tr>
  <tr><td>stream（aclrtStream）</td><td>输入</td><td>执行计算任务的Stream。</td></tr>
</tbody>
</table>

### 返回值

aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

### 数据类型、激活与转置

下表中的FP8表示`FLOAT8_E4M3FN`或`FLOAT8_E5M2`，FP4表示`FLOAT4_E2M1`。`yOut`的数据类型始终与`x1`一致，禁止FP8与FP4混用。

| activationType | x1 | x2 | transposeX1 | transposeX2 | scaleAlg | roundMode |
| --- | --- | --- | --- | --- | --- | --- |
| `"gelu_tanh"`、`"gelu_erf"` | FP8 | FLOAT8_E4M3FN | false、true | false、true | 0、1 | `"rint"` |
| `"gelu_tanh"`、`"gelu_erf"` | FP4 | FP4 | false | false、true | 0、2 | `"rint"`、`"floor"`、`"round"` |
| `"swiglu"` | FP8 | FLOAT8_E4M3FN | false | false、true | 0、1 | `"rint"` |
| `"silu"` | FP8 | FLOAT8_E4M3FN | false | false、true | 0、1 | `"rint"` |

WeightNZ下，FP8 GELU支持x1转置；FP4 GELU、SwiGLU和SiLU要求x1不转置。转置视图的处理规则见下文。

### 逻辑shape与scale布局

令`B1`、`B2`分别为x1、x2的0～4个batch维，`B`为两者右对齐广播后的batch维；无batch维时省略该前缀。`K64=ceil(K/64)`、`H64=ceil(H/64)`，H定义见[功能说明](#功能说明)。

下表按连续布局描述逻辑shape，不包含x2的NZ存储补齐维度：

| 参数 | 对应transpose为false | 对应transpose为true |
| --- | --- | --- |
| x1 | `[B1...,M,K]` | `[B1...,K,M]` |
| x1ScaleOptional | `[B1...,M,K64,2]` | `[B1...,K64,M,2]` |
| x2 | `[B2...,K,N]` | `[B2...,N,K]` |
| x2Scale | `[B2...,K64,N,2]` | `[B2...,N,K64,2]` |

- `yOut`的shape为`[B...,M,H]`，`yScaleOut`为`[B...,M,H64,2]`。
- 输入scale的batch维必须与对应输入逐维一致，不能单独广播；每两个相邻的32元素量化组组成一个`[...,2]`存储组。
- 输出尾组不足32个元素时按0补齐参与量化，但不扩展`yOut`；`yScaleOut`中为凑齐末维2而补出的scale槽位写入E8M0编码0。
- `biasOptional`支持`[N]`；仅当输出为三维`[B,M,H]`时，还支持`[B,1,N]`，其中B必须等于广播后的batch大小。
- 所有维度必须为已知正整数。x1、x2的每个逻辑维度及广播后的batch维乘积不超过$2^{32}-1$，激活前输出元素数`M×N×batch维乘积`不超过$2^{63}-1$。

x1、x2支持最后两轴的转置视图。接口根据shape和stride将此类视图恢复为连续视图，并翻转对应的`transposeX1`或`transposeX2`；上表的转置限制按处理后的状态判断。仅当最后两维均为1时，不根据stride翻转标记。输入scale的布局须与对应矩阵的实际转置状态一致，scale转置时交换倒数第3、倒数第2轴，末维2保持不变。

### 维度限制

- SwiGLU要求激活前的N是64的正整数倍。
- 所有激活均要求K、N大于1。
- FP4仅支持GELU，要求K大于2，且K、N均为偶数。

### x2的NZ存储布局

x2同时具有2～6维的逻辑shape和4～8维的storageShape。令`C0=32`（FLOAT8_E4M3FN）或`C0=64`（FLOAT4_E2M1），均以逻辑元素计数，对应32字节。

| transposeX2 | 逻辑shape | storageShape |
| --- | --- | --- |
| false | `[B2...,K,N]` | `[B2...,ceil(N/C0),ceil(K/16),16,C0]` |
| true | `[B2...,N,K]` | `[B2...,ceil(K/C0),ceil(N/16),16,C0]` |

storageShape须逐维匹配，补齐区域须填0。对逻辑尾轴`[R,C]`，视图stride仅支持`[C,1]`或转置视图的`[1,R]`。转置视图按上一节规则处理后，再校验存储布局。

可先通过`aclnnCalculateMatmulWeightSizeV2`计算所需空间，再调用`aclnnTransMatmulWeight`完成ND到NZ的转换；完整流程见[WeightNZ样例](../examples/arch35/test_aclnn_quant_matmul_gelu_mx_quant_weight_nz.cpp)。

### 量化参数

`groupSize=0`与`groupSize=4295032864`等价，均使用`[groupSizeM,groupSizeN,groupSizeK]=[1,1,32]`。非零值按以下方式编码，高16位必须为0：

```cpp
groupSize = (int64_t{1} << 32) | (int64_t{1} << 16) | int64_t{32};
```

scale计算公式及边界处理见[动态MX量化](#动态mx量化)。FP8仅支持`scaleAlg=0/1`，FP4仅支持`scaleAlg=0/2`；`dstTypeMax`仅在`scaleAlg=2`时生效。

### 确定性计算

<!-- npu="950" id7 -->

- <term>Ascend 950PR&950DT系列产品</term>：aclnnQuantMatmulActivationQuantWeightNz默认确定性实现。

<!-- end id7 -->

## 调用示例

完整可运行示例见以下源码，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

- [GELU + MXQuant（WeightNZ）](../examples/arch35/test_aclnn_quant_matmul_gelu_mx_quant_weight_nz.cpp)：包含权重空间计算、ND到NZ转换及本接口的两段式调用。
