# aclnnDualLevelRotateQuant

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持，当前开发状态见下方说明。
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持。
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持。
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持。
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持。
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持。
<!-- end id6 -->

> 当前开发状态：本算子仅适配 A5，内层计算尚未完成，非空输入在第一段接口返回
> `ACLNN_ERR_RUNTIME_ERROR`（361001）。合法空输入可生成空执行计划，输出保持调用前内容。
> 下文给出已确认的接口与数学语义，不表示非空计算已完成设备验证。

## 功能说明

- 接口功能：对输入 x 进行旋转变换和可选的 clamp 操作，再沿尾轴执行两级动态量化，
  输出量化结果 yOut、第一级尺度 level0ScaleOut 和第二级尺度 level1ScaleOut。
- 输入及属性沿用 [aclnnRotateQuantV2](../../rotate_quant/docs/aclnnRotateQuantV2.md) 的 A5 接口。
  相比 RotateQuantV2，增加每 512 个元素的 FP32 一级归一化，原 MX 尺度输出更名为 level1ScaleOut。
- 两级量化的分块顺序参照
  [aclnnDynamicDualLevelMxQuant](../../../quant/dynamic_dual_level_mx_quant/docs/aclnnDynamicDualLevelMxQuant.md)。
  一级块大小固定为 512，二级块大小固定为 32，均不作为公开参数传入。
  yOut 支持 FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2，一级分母取对应类型的最大有限值。

### 计算公式

记 x 的维数为 D，shape 为 `(d0,...,d[D-2],N)`，将前导维合并为 M；一维输入时 M=1。
K 为旋转矩阵的阶数，B=N/K 为每行的旋转块数。
以下公式描述有效数据为有限数、块最大绝对值非零且尺度处于可表示范围内的计算。

#### 1. 旋转变换

将每行沿 N 划分为 B 个 K 元素块，执行右乘旋转：

$$
Z_{m,bK:(b+1)K}
=\operatorname{cast}_{\mathrm{BF16}}\left(X_{m,bK:(b+1)K}R_{e(m),b}\right)
$$

其中，m 为原始行号，b 为列块号，`R[e(m),b]` 的选择规则如下：

| 模式 | rotation 的 shape | 旋转矩阵的选择 |
|---|---|---|
| 普通模式 | `(K,K)` | 所有行及所有列块共享一个矩阵 |
| 普通模式 | `(B,K,K)` | 第 b 个列块使用 rotation[b] |
| M 轴分组模式 | `(E,K,K)` | 第 e 组的所有列块共享 rotation[e] |
| M 轴分组模式 | `(E,B,K,K)` | 第 e 组、第 b 个列块使用 rotation[e,b] |

普通模式由 `groupList=nullptr` 指定；分组模式由 groupList 描述连续行组，e(m) 表示第 m 行所属的组。
旋转结果按 BF16 域处理，即使 x 和 rotation 的类型为 FLOAT16，也不将该中间结果改为 FLOAT16。

#### 2. 可选 clamp

每行沿 N 每 32 个元素为一组。记第 h 个组为
`H[h]=[32*h,min(32*(h+1),N))`，计算：

$$
a^{Z}_{m,h}=\max_{j\in H[h]}|Z_{m,j}|,\qquad
L_{m,h}=\alpha\,a^{Z}_{m,h}
$$

当 alpha 不为 nullptr 且数值在 `(0.0,1.0)` 内时：

$$
z_{m,j}=\operatorname{clamp}\left(Z_{m,j},-L_{m,h(j)},L_{m,h(j)}\right)
$$

否则 `z=Z`。其中 `h(j)=floor(j/32)`。后续一级量化使用 clamp 处理后的 BF16 数据 z。

#### 3. 一级量化

每行沿原始 N 轴按 512 个元素划分一级块，记
`G[g]=[512*g,min(512*(g+1),N))`。最后一个块不足 512 时，仅统计有效元素。

$$
A_{m,g}=\max_{j\in G[g]}|z_{m,j}|
$$

$$
s_{0,m,g}=\operatorname{cast}_{\mathrm{FP32}}
\left(\frac{A_{m,g}}{C_{\mathrm{MAX}}}\right)
$$

$$
t_{m,j}=\operatorname{cast}_{\mathrm{BF16}}
\left(\frac{z_{m,j}}{s_{0,m,g(j)}}\right),\qquad g(j)=\lfloor j/512\rfloor
$$

`s0` 写入 level0ScaleOut，t 为第二级量化的输入。一级分母由 yOut 的类型决定：

| yOut 数据类型 | 一级分母 CMAX | scaleAlg=0 使用的 emax |
|---|---:|---:|
| FLOAT4_E2M1 | 6 | 2 |
| FLOAT8_E4M3FN | 448 | 8 |
| FLOAT8_E5M2 | 57344 | 15 |

一级块可以包含多个 K 宽旋转块。512/32 两级分块始终沿原始 N 轴进行，每行独立计算，
不按旋转块重新划分一级块，也不跨原始行或 M 轴分组边界归约。

#### 4. 二级 MX 量化

对 t 沿 N 每 32 个元素计算一个共享的 E8M0 尺度。记：

$$
a_{m,h}=\max_{j\in H[h]}|t_{m,j}|
$$

根据 scaleAlg 选择第二级尺度 `s1`，再执行最终的类型转换：

$$
y_{m,j}=\operatorname{cast}_{\mathrm{yOut.dtype}}
\left(\frac{t_{m,j}}{s_{1,m,h(j)}},\operatorname{roundMode}\right)
$$

**场景一：scaleAlg=0，支持 FP4 和 FP8。**

按块最大绝对值的指数计算共享尺度：

$$
e_{m,h}=\left\lfloor\log_2(a_{m,h})\right\rfloor-emax
$$

$$
s_{1,m,h}=2^{e_{m,h}}
$$

emax 为上表中目标类型的最大正规数指数。该算法按指数选取尺度，不能保证所有小块均不发生饱和。

**场景二：scaleAlg=1，仅支持 FLOAT8_E4M3FN 和 FLOAT8_E5M2。**

先按 FP8 最大有限值计算浮点尺度，再向上选择可表示的二次幂尺度。
对常规有限正尺度，有：

$$
u_{m,h}=\operatorname{cast}_{\mathrm{FP32}}\left(\frac{a_{m,h}}{C_{\mathrm{MAX}}}\right),\qquad
s_{1,m,h}=2^{\lceil\log_2(u_{m,h})\rceil}
$$

该公式适用于尺度的常规正规数范围；E8M0 范围和非正规数边界沿用 RotateQuantV2 的尺度选择规则。

**场景三：scaleAlg=2，仅支持 FLOAT4_E2M1。**

dstTypeMax 必须为 `[6.0,12.0]` 内的有限值，分两类处理：

- dstTypeMax 为 **6.0 或 7.0**：沿用 RotateQuantV2 的尾数判定规则。
  对常规 BF16 正规数块最大值，写作 `a=2^p*(1+f)`，其中 `0<=f<1`，有：

  $$
  \delta=\begin{cases}
  1,&\operatorname{dstTypeMax}=6.0\ \text{且}\ f>1/2\\
  1,&\operatorname{dstTypeMax}=7.0\ \text{且}\ f>3/4\\
  0,&\text{其他情况}
  \end{cases}
  $$

  $$
  s_1=2^{p-2+\delta}
  $$

  等价地，BF16 的 7 位尾数字段分别大于 64 或 96 时，对共享指数加一。
  这里的“6.0 或 7.0”表示两个取值，不表示分数 6/7。

- dstTypeMax 为 `[6.0,12.0]` 内的其他值：先计算浮点尺度，再按 RotateQuantV2 的 FP4 规则选取 E8M0 尺度。
  对常规有限正规数尺度，有：

  $$
  u_{m,h}=\operatorname{cast}_{\mathrm{FP32}}
  \left(\frac{a_{m,h}}{\operatorname{dstTypeMax}}\right),\qquad
  s_{1,m,h}=2^{\lceil\log_2(u_{m,h})\rceil}
  $$

`scaleAlg`、`dstTypeMax` 仅影响第二级尺度计算，不改变一级分母 CMAX。
roundMode 控制最终 y 的类型转换，不改变两个 BF16 中间结果的类型。

#### 5. 输出及恢复关系

两级尺度按原始尾轴的块位置写入输出，概念上的恢复关系为：

$$
\hat z_{m,j}=s_{0,m,g(j)}\,s_{1,m,h(j)}\,y_{m,j}
$$

该关系包含 BF16 中间转换、尺度存储和最终低精度量化造成的误差。
它恢复的是旋转及可选 clamp 后的数据 z，不直接恢复原始输入 x。

## 函数原型

本算子采用[两段式接口](../../../docs/zh/context/two_phase_api.md)：
先调用 `aclnnDualLevelRotateQuantGetWorkspaceSize` 获取所需 workspace 大小及执行器，
再调用 `aclnnDualLevelRotateQuant` 执行。

```cpp
aclnnStatus aclnnDualLevelRotateQuantGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* rotation,
    const aclTensor* alpha,
    const aclTensor* groupList,
    int64_t groupListType,
    int64_t axis,
    char* roundMode,
    int64_t scaleAlg,
    double dstTypeMax,
    bool trans,
    aclTensor* yOut,
    aclTensor* level0ScaleOut,
    aclTensor* level1ScaleOut,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);
```

```cpp
aclnnStatus aclnnDualLevelRotateQuant(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

## aclnnDualLevelRotateQuantGetWorkspaceSize

### 参数说明

所有 Tensor 均为 Device 侧 Tensor，数据格式为 ND。三路输出须由调用方预先分配。

<table>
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
      <td>x（const aclTensor*）</td>
      <td>必选输入</td>
      <td>待旋转量化的输入张量。</td>
      <td>普通模式支持合法空 Tensor；分组模式 M 可为 0、N 必须大于 0。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>普通模式 1～7 维；分组模式为 (M,N)，仅限二维。</td>
      <td>√</td>
    </tr>
    <tr>
      <td>rotation（const aclTensor*）</td>
      <td>必选输入</td>
      <td>旋转矩阵。</td>
      <td>数据类型与 x 一致。普通模式支持满足 shape 约束的空 Tensor；分组模式不支持空 Tensor。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>普通模式 2 或 3 维；分组模式 3 或 4 维，具体 shape 见约束说明。</td>
      <td>√</td>
    </tr>
    <tr>
      <td>alpha（const aclTensor*）</td>
      <td>可选输入</td>
      <td>clamp 范围的缩放系数。</td>
      <td>可传 nullptr；数值仅在 (0.0,1.0) 内时启用 clamp。</td>
      <td>BFLOAT16</td>
      <td>ND</td>
      <td>(1,)，一维。</td>
      <td>√</td>
    </tr>
    <tr>
      <td>groupList（const aclTensor*）</td>
      <td>可选输入</td>
      <td>M 轴连续行的分组列表，各组使用对应 rotation。</td>
      <td>nullptr 表示普通模式；非空指针时不支持空 Tensor，1≤E≤1024。</td>
      <td>INT64</td>
      <td>ND</td>
      <td>(E,)，一维。</td>
      <td>√</td>
    </tr>
    <tr>
      <td>groupListType（int64_t）</td>
      <td>输入</td>
      <td>groupList 的表示方式。</td>
      <td>0 表示累计和 cumsum，1 表示各组行数 count；groupList 为 nullptr 时也必须取 0 或 1。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>axis（int64_t）</td>
      <td>输入</td>
      <td>量化发生的轴。</td>
      <td>仅支持 -1 或 D-1；分组模式仅支持 -1 或 1。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>roundMode（char*）</td>
      <td>输入</td>
      <td>最终量化结果的类型转换模式。</td>
      <td>nullptr 时采用 rint；FP4 支持 rint、round、floor，FP8 仅支持 rint。</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleAlg（int64_t）</td>
      <td>输入</td>
      <td>第二级 MX 尺度的计算算法。</td>
      <td>FP4 支持 0、2；FP8 支持 0、1。常用取值为 0，调用时须显式传入。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstTypeMax（double）</td>
      <td>输入</td>
      <td>scaleAlg=2 时计算第二级尺度使用的范围参数。</td>
      <td>scaleAlg=2 时为 [6.0,12.0] 内的有限值，其他情况仅支持 0.0；不替代一级分母。</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>trans（bool）</td>
      <td>输入</td>
      <td>是否转置量化结果 y。</td>
      <td>仅支持 false。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut（aclTensor*）</td>
      <td>必选输出</td>
      <td>量化后的结果。</td>
      <td>须预先分配，shape 与 x 一致。其 dtype 决定目标类型，无须额外传入 y_dtype。</td>
      <td>FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2</td>
      <td>ND</td>
      <td>与 x 相同，1～7 维。</td>
      <td>√</td>
    </tr>
    <tr>
      <td>level0ScaleOut（aclTensor*）</td>
      <td>必选输出</td>
      <td>第一级量化的 FP32 尺度，对应公式中的 s0。</td>
      <td>须预先分配；前导维与 x 一致，尾维为 ceil(N/512)。</td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>与 x 的维数相同，1～7 维。</td>
      <td>√</td>
    </tr>
    <tr>
      <td>level1ScaleOut（aclTensor*）</td>
      <td>必选输出</td>
      <td>第二级 MX 尺度，对应公式中的 s1。</td>
      <td>须预先分配；尾两维为 (ceil(N/64),2)，相邻两个尺度成对存放。</td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>比 x 多一维，2～8 维。</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>必选输出</td>
      <td>返回本次调用所需的 Device workspace 字节数。</td>
      <td>不可传 nullptr，按返回值申请 workspace。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>必选输出</td>
      <td>返回包含算子计算流程的执行器。</td>
      <td>不可传 nullptr；传给第二段接口，调用后不可重复使用。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

### 返回值

返回 aclnnStatus 状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。
本接口的主要返回情况如下：

| 返回码 | 错误码 | 描述 |
|---|---:|---|
| ACLNN_SUCCESS | 0 | 当前仅对合法空输入生成空执行计划，workspaceSize 为 0。 |
| ACLNN_ERR_PARAM_NULLPTR | 161001 | x、rotation、三路输出、workspaceSize 或 executor 存在非法 nullptr。 |
| ACLNN_ERR_PARAM_INVALID | 161002 | Tensor 的类型、格式、shape，或 groupListType 等属性不满足约束。 |
| ACLNN_ERR_RUNTIME_ERROR | 361001 | 运行平台不是 A5，或请求当前尚未开放的非空计算。 |
| ACLNN_ERR_INNER_CREATE_EXECUTOR | 561101 | 内部创建执行器失败。 |

当 workspaceSize 和 executor 两个指针本身均有效时，接口先将其指向的值设为 0 和 nullptr；
后续校验失败或非空执行被拒绝时，不返回可执行的计划。第一段返回失败后，不应调用第二段接口。

## aclnnDualLevelRotateQuant

### 参数说明

| 参数名 | 输入/输出 | 描述 |
|---|---|---|
| workspace（void*） | 输入 | Device workspace 地址；workspaceSize=0 时可以为 nullptr。 |
| workspaceSize（uint64_t） | 输入 | 已申请的 workspace 字节数，依据第一段接口返回值确定。 |
| executor（aclOpExecutor*） | 输入 | 第一段成功返回的执行器，不可为 nullptr，执行后不可复用。 |
| stream（aclrtStream） | 输入 | 指定执行任务的 Stream。 |

### 返回值

返回 aclnnStatus 状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。
executor 为 nullptr，或 workspaceSize 非零而 workspace 为 nullptr 时，返回
`ACLNN_ERR_PARAM_NULLPTR`（161001）。
第二段接口提交任务后，读取输出或释放相关资源前应同步等待 Stream 上的任务完成。

## 约束说明

### 输入、类型及属性

- 仅支持 A5。所有输入、输出均须使用 ND 格式，支持非连续 Tensor。
- x 和 rotation 必须同时为 FLOAT16 或同时为 BFLOAT16；alpha 非空时必须为 BFLOAT16 的 `(1,)` Tensor。
- K 只能取 32、64、128、256，rotation 最后两维须相等，N 必须为 K 的整数倍。
  因此非空输入的 N 也是 32 的整数倍，但不要求 N 为 512 的整数倍。
- 普通模式下 x 为 `(*,N)`，维数为 1～7；rotation 为 `(K,K)` 或 `(N/K,K,K)`。
- 分组模式下 x 为 `(M,N)`，仅限二维，M≥0、N>0；rotation 为 `(E,K,K)` 或 `(E,N/K,K,K)`。
  rotation 不支持空 Tensor，E 必须等于 groupList 的长度。
- ACLNN 调用须使用具体的非负 shape。x 各维及合轴后的 M 不得超过 INT32_MAX。
- axis 仅支持 -1 或 D-1，trans 仅支持 false。
- yOut 为 FLOAT4_E2M1 时，roundMode 支持 rint、round、floor，scaleAlg 支持 0、2。
  yOut 为两种 FP8 时，roundMode 仅支持 rint，scaleAlg 支持 0、1。
- scaleAlg=2 时，dstTypeMax 为 `[6.0,12.0]` 内的有限值；其他情况仅支持 0.0。
  一级分母始终按 yOut 类型取 6、448、57344。

支持的 Tensor 类型组合如下，alpha 和 groupList 均可按条件省略：

| x | rotation | alpha | groupList | yOut | level0ScaleOut | level1ScaleOut |
|---|---|---|---|---|---|---|
| FLOAT16 | FLOAT16 | BFLOAT16 | INT64 | FLOAT4_E2M1 | FLOAT32 | FLOAT8_E8M0 |
| BFLOAT16 | BFLOAT16 | BFLOAT16 | INT64 | FLOAT4_E2M1 | FLOAT32 | FLOAT8_E8M0 |
| FLOAT16 | FLOAT16 | BFLOAT16 | INT64 | FLOAT8_E4M3FN | FLOAT32 | FLOAT8_E8M0 |
| BFLOAT16 | BFLOAT16 | BFLOAT16 | INT64 | FLOAT8_E4M3FN | FLOAT32 | FLOAT8_E8M0 |
| FLOAT16 | FLOAT16 | BFLOAT16 | INT64 | FLOAT8_E5M2 | FLOAT32 | FLOAT8_E8M0 |
| BFLOAT16 | BFLOAT16 | BFLOAT16 | INT64 | FLOAT8_E5M2 | FLOAT32 | FLOAT8_E8M0 |

### 分组约束

- groupList 为 nullptr 时不进行 M 轴分组。groupListType 仍须为 0 或 1。
- groupList 非空时，shape 为 `(E,)`，类型为 INT64，`1≤E≤1024`，不能传入空 Tensor。
- groupListType=0：列表为非负、单调不减的累计行数，最后一个值不超过 M。
- groupListType=1：列表元素为非负的各组行数，总和不超过 M。
- 分组从第 0 行开始连续划分。允许空组，空组仍占用 rotation 的组下标；
  例如 count `[0,2,1]` 的两段有效行分别使用 rotation[1] 和 rotation[2]。
- 允许仅覆盖 M 的连续前缀，未覆盖行的 yOut、level0ScaleOut、level1ScaleOut 及其 padding
  均保持调用前内容。全部组为空时不更新输出；M=0 时各组行数应全部为 0。
- groupList 的设备数据值由调用方保证满足上述条件，Host 仅检查其类型、格式及 shape。
  列表值不合法时，不保证输出符合预期。
- M 轴分组用于选择旋转矩阵；每行沿 N 轴的 512/32 两级量化粒度不随 groupList 改变。

### 输出 shape 与尺度布局

三路输出的顺序固定为 yOut、level0ScaleOut、level1ScaleOut。
令 `q0=ceil(N/512)`、`q1=ceil(N/32)`，有：

$$
\operatorname{shape}(yOut)=\operatorname{shape}(x)
$$

$$
\operatorname{shape}(level0ScaleOut)=(d_0,\ldots,d_{D-2},q_0)
$$

$$
\operatorname{shape}(level1ScaleOut)
=(d_0,\ldots,d_{D-2},\lceil q_1/2\rceil,2)
=(d_0,\ldots,d_{D-2},\lceil N/64\rceil,2)
$$

- level0ScaleOut 的维数与 x 相同；level1ScaleOut 的维数比 x 多 1。
- 每行第 h 个有效二级尺度存放于 `level1ScaleOut[...,h/2,h%2]`，其中 `h/2` 采用整数除法。
- q1 为奇数时，最后一个存储字节为 padding，填充值为 E8M0 **编码 0**；
  编码 0 表示数值 `2^-127`，不表示浮点数值零，padding 不参与有效数据恢复。
- padding 仅写入本次处理的行；未覆盖行的原有 padding 内容保持不变。

例如：

| x shape | K | level0ScaleOut shape | level1ScaleOut shape | 每行有效二级尺度/存储字节 |
|---|---:|---|---|---|
| `(4,576)` | 64 | `(4,2)` | `(4,9,2)` | 18/18，无 padding |
| `(4,544)` | 32 | `(4,2)` | `(4,9,2)` | 17/18，最后 1 字节为 padding |
| `(512,)` | 128 | `(1,)` | `(8,2)` | 16/16，无 padding |

### 空 Tensor 与当前开发状态

- 普通模式支持满足全部 metadata 约束的空 x/rotation；输出 shape 仍按上述公式计算。
  空 rotation 仅可能出现在合法的 `(0,K,K)` 列块布局，此时 N=0。
- 分组模式允许 M=0，但 N>0，groupList 和 rotation 仍须非空且满足分组约束。
- 空输入仍须通过必选指针、dtype、ND 格式、shape 和属性检查，成功后返回零 workspace 的空执行计划。
- 当前非空输入返回 361001。全零块、NaN/Inf、一级 FP32 尺度非正规数/下溢及 E8M0 边界的
  完整数值策略仍待内层实现和验证；上述常规公式不作为这些边界情况的执行保证。
- 当前尚未完成非空计算的设备精度、确定性及性能验证。

## 调用示例

完整示例见 [test_aclnn_dual_level_rotate_quant.cpp](../examples/test_aclnn_dual_level_rotate_quant.cpp)。
编译方式参见[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

示例使用 FLOAT16 输入，N=576、K=64，通过命令行选择输出类型和模式：

| 参数 | 取值 | 含义 |
|---|---|---|
| 第一个参数 | fp4 / e4m3 / e5m2 | 选择 FLOAT4_E2M1 / FLOAT8_E4M3FN / FLOAT8_E5M2 |
| 第二个参数 | ordinary | M=4，groupList 为 nullptr，共享 `(64,64)` 旋转矩阵 |
| 第二个参数 | count | M=4，count 为 `[2,1]`，只处理前 3 行 |
| 第二个参数 | cumsum | M=4，累计行数为 `[2,3]`，只处理前 3 行 |
| 第二个参数 | empty | M=0，演示合法空输入及空执行计划 |

调用方式：

```bash
./test_aclnn_dual_level_rotate_quant fp4 ordinary
./test_aclnn_dual_level_rotate_quant e4m3 count
./test_aclnn_dual_level_rotate_quant e5m2 cumsum
./test_aclnn_dual_level_rotate_quant fp4 empty
```

前三条非空示例当前在第一段返回 361001，示例进程以非零状态退出；最后一条演示空输入调用流程。
以下代码与 examples 目录中的完整示例保持一致：

<!-- example-source: ../examples/test_aclnn_dual_level_rotate_quant.cpp -->

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_dual_level_rotate_quant.h"

namespace {
void Check(int status, const char* api)
{
    if (status != ACL_SUCCESS) {
        throw std::runtime_error(std::string(api) + " failed, status=" + std::to_string(status));
    }
}

struct Resources {
    int32_t deviceId = 0;
    bool aclReady = false;
    bool deviceReady = false;
    aclrtStream stream = nullptr;
    void* workspace = nullptr;
    std::vector<void*> buffers;
    std::vector<aclTensor*> tensors;

    ~Resources()
    {
        if (stream != nullptr) {
            aclrtSynchronizeStream(stream);
        }
        for (auto* tensor : tensors) {
            aclDestroyTensor(tensor);
        }
        for (void* buffer : buffers) {
            aclrtFree(buffer);
        }
        if (workspace != nullptr) {
            aclrtFree(workspace);
        }
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        if (deviceReady) {
            aclrtResetDevice(deviceId);
        }
        if (aclReady) {
            aclFinalize();
        }
    }
};

aclTensor* CreateTensor(Resources& resources, const std::vector<int64_t>& shape, aclDataType dtype,
                        const void* initial, size_t bytes, void*& address)
{
    // Give empty tensors a valid backing address without copying nonexistent elements.
    Check(aclrtMalloc(&address, std::max<size_t>(bytes, 1), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    resources.buffers.push_back(address);
    if (bytes != 0) {
        Check(aclrtMemcpy(address, bytes, initial, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy H2D");
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (size_t i = shape.size(); i > 1; --i) {
        strides[i - 2] = strides[i - 1] * shape[i - 1];
    }
    auto* tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND,
                                   shape.data(), shape.size(), address);
    if (tensor == nullptr) {
        throw std::runtime_error("aclCreateTensor failed");
    }
    resources.tensors.push_back(tensor);
    return tensor;
}
} // namespace

int main(int argc, char** argv)
{
    Resources resources;
    try {
        if (argc > 3) {
            throw std::runtime_error("Usage: example [fp4|e4m3|e5m2] [ordinary|count|cumsum|empty]");
        }
        const std::string type = argc > 1 ? argv[1] : "fp4";
        const std::string mode = argc > 2 ? argv[2] : "ordinary";
        if (type != "fp4" && type != "e4m3" && type != "e5m2") {
            throw std::runtime_error("Unknown output dtype");
        }
        if (mode != "ordinary" && mode != "count" && mode != "cumsum" && mode != "empty") {
            throw std::runtime_error("Unknown grouping mode");
        }
        resources.buffers.reserve(8);
        resources.tensors.reserve(8);
        Check(aclInit(nullptr), "aclInit");
        resources.aclReady = true;
        Check(aclrtSetDevice(resources.deviceId), "aclrtSetDevice");
        resources.deviceReady = true;
        Check(aclrtCreateStream(&resources.stream), "aclrtCreateStream");
        const char* name = aclrtGetSocName();
        std::string soc = name == nullptr ? "" : name;
        std::transform(soc.begin(), soc.end(), soc.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (soc.rfind("ascend950", 0) != 0) {
            throw std::runtime_error("This example requires Ascend950 (A5)");
        }

        const bool grouped = mode == "count" || mode == "cumsum";
        const int64_t m = mode == "empty" ? 0 : 4;
        const int64_t n = 576; // Demonstrates a 512-wide block plus a 64-element tail.
        const int64_t k = 64;
        const int64_t e = grouped ? 2 : 1;
        const int64_t level0Count = (n + 511) / 512;
        const int64_t level1Pairs = (n + 63) / 64;
        const auto dtype = type == "fp4" ? ACL_FLOAT4_E2M1 :
                           (type == "e4m3" ? ACL_FLOAT8_E4M3FN : ACL_FLOAT8_E5M2);
        const size_t yBytes = static_cast<size_t>(m * n) / (type == "fp4" ? 2 : 1);
        std::vector<uint16_t> xData(static_cast<size_t>(m * n), 0x3c00); // FP16 1.0.
        std::vector<uint16_t> rotData(static_cast<size_t>(e * k * k), 0);
        for (int64_t group = 0; group < e; ++group) {
            for (int64_t i = 0; i < k; ++i) {
                rotData[static_cast<size_t>(group * k * k + i * k + i)] = group == 0 ? 0x3c00 : 0xbc00;
            }
        }
        std::vector<uint8_t> yData(yBytes, 0);
        std::vector<float> level0Data(static_cast<size_t>(m * level0Count), -1.0f);
        std::vector<uint8_t> level1Data(static_cast<size_t>(m * level1Pairs * 2), 0);
        // Groups cover rows [0,3); row 3 retains initial y/level0/level1 values.
        std::vector<int64_t> groupData = mode == "cumsum" ? std::vector<int64_t>{2, 3} :
                                                               std::vector<int64_t>{2, 1};
        void* xAddress = nullptr;
        void* rotAddress = nullptr;
        void* yAddress = nullptr;
        void* level0Address = nullptr;
        void* level1Address = nullptr;
        void* groupsAddress = nullptr;
        auto* x = CreateTensor(resources, {m, n}, ACL_FLOAT16, xData.data(), xData.size() * sizeof(uint16_t), xAddress);
        const std::vector<int64_t> rotShape = grouped ? std::vector<int64_t>{e, k, k} : std::vector<int64_t>{k, k};
        auto* rotation = CreateTensor(resources, rotShape, ACL_FLOAT16, rotData.data(),
                                      rotData.size() * sizeof(uint16_t), rotAddress);
        auto* y = CreateTensor(resources, {m, n}, dtype, yData.data(), yBytes, yAddress);
        auto* level0 = CreateTensor(resources, {m, level0Count}, ACL_FLOAT, level0Data.data(),
                                    level0Data.size() * sizeof(float), level0Address);
        auto* level1 = CreateTensor(resources, {m, level1Pairs, 2}, ACL_FLOAT8_E8M0, level1Data.data(),
                                    level1Data.size(), level1Address);
        aclTensor* groups = grouped ? CreateTensor(resources, {e}, ACL_INT64, groupData.data(),
                                                   groupData.size() * sizeof(int64_t), groupsAddress) : nullptr;
        char roundMode[] = "rint";
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        const auto status = aclnnDualLevelRotateQuantGetWorkspaceSize(
            x, rotation, nullptr, groups, mode == "cumsum" ? 0 : 1, -1, roundMode, 0, 0.0, false,
            y, level0, level1, &workspaceSize, &executor);
        if (status != ACL_SUCCESS) {
            std::fprintf(stderr, "First API returned %d. Nonempty execution currently returns 361001 because "
                                 "the ops-tensor kernel is not enabled.\n", static_cast<int>(status));
            return 1;
        }
        if (workspaceSize != 0) {
            Check(aclrtMalloc(&resources.workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "workspace allocation");
        }
        Check(aclnnDualLevelRotateQuant(resources.workspace, workspaceSize, executor, resources.stream),
               "aclnnDualLevelRotateQuant");
        Check(aclrtSynchronizeStream(resources.stream), "aclrtSynchronizeStream");
        if (m == 0) {
            std::printf("Empty input: execution completed with workspaceSize=%llu.\n",
                        static_cast<unsigned long long>(workspaceSize));
            return 0;
        }
        Check(aclrtMemcpy(yData.data(), yBytes, yAddress, yBytes, ACL_MEMCPY_DEVICE_TO_HOST), "copy y");
        Check(aclrtMemcpy(level0Data.data(), level0Data.size() * sizeof(float), level0Address,
                          level0Data.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST), "copy level0");
        Check(aclrtMemcpy(level1Data.data(), level1Data.size(), level1Address, level1Data.size(),
                          ACL_MEMCPY_DEVICE_TO_HOST), "copy level1");
        for (size_t i = 0; i < std::min<size_t>(16, yData.size()); ++i) {
            std::printf("y byte[%zu]=0x%02x\n", i, static_cast<unsigned>(yData[i]));
        }
        for (size_t i = 0; i < level0Data.size(); ++i) {
            std::printf("level0[%zu]=%g\n", i, level0Data[i]);
        }
        for (size_t i = 0; i < std::min<size_t>(18, level1Data.size()); ++i) {
            const uint8_t code = level1Data[i];
            std::printf("level1[%zu]: code=%u, value=%g\n", i, static_cast<unsigned>(code),
                        code == 255 ? std::nan("") : std::ldexp(1.0, static_cast<int>(code) - 127));
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
```
