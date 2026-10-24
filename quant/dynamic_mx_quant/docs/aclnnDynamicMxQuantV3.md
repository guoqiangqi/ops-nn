# aclnnDynamicMxQuantV3

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/9.2.0/quant/dynamic_mx_quant)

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

- 接口功能：目的数据类型为FLOAT4类、FLOAT8类的MX量化。在给定的轴axis上，根据每blocksize个数，计算出这组数对应的量化尺度mxscale作为输出mxscaleOut的对应部分，然后对这组数每一个除以mxscale，根据round_mode转换到对应的dstType，得到量化结果y作为输出yOut的对应部分。scaleAlg指定量化算法：0为MX，1为FP8块缩放，2为FLOAT4_E2M1块缩放，3为NVFP4。scaleAlg=0/1/2的mxscaleOut为FLOAT8_E8M0，scaleAlg=3的mxscaleOut为FLOAT8_E4M3FN。相较于aclnnDynamicMxQuantV2，本接口新增maxLowBound参数，其作用范围见各算法说明。

- 计算公式：
  - 场景1，当scaleAlg为0时：
    - 将输入x在axis维度上按k = blocksize个数分组，一组k个数  $\{\{V_i\}_{i=1}^{k}\}$ 动态量化为 $\{mxscale1, \{P_i\}_{i=1}^{k}\}$, k = blocksize

    $$
    shared\_exp = floor(log_2(max_i(|V_i|))) - emax \\
    mxscale = 2^{shared\_exp}\\
    P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space blocksize\\
    $$

    - 量化后的$P_{i}$按对应的$V_{i}$的位置组成输出yOut，mxscale按对应的axis维度上的分组组成输出mxscaleOut。

    - emax: 对应数据类型的最大正则数的指数位。

        |   DataType    | emax |
        | :-----------: | :--: |
        |  FLOAT4_E2M1  |  2   |
        |  FLOAT4_E1M2  |  0   |
        | FLOAT8_E4M3FN |  8   |
        |  FLOAT8_E5M2  |  15  |

  - 场景2，当scaleAlg为1时，只涉及FP8类型：
    - 将长向量按块分，每块长度为k，对每块单独计算一个块缩放因子$S_{fp32}^b$，再把块内所有元素用同一个$S_{fp32}^b$映射到目标低精度类型FP8。如果最后一块不足k个元素，把缺失值视为0，按照完整块处理。
    - 找到该块中数值的最大绝对值：
      $$
      Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
      $$
    - 当maxLowBound > 0时，对最大绝对值进行下界钳位：
      $$
      Amax(D_{fp32}^b)=max(Amax(D_{fp32}^b), maxLowBound)
      $$
    - 将FP32映射到目标数据类型FP8可表示的范围内，其中$Amax(DType)$是目标精度能表示的最大值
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
      - 将输入x在axis维度上按k = blocksize个数分组，一组k个数  $\{\{V_i\}_{i=1}^{k}\}$ 动态量化为 $\{mxscale1, \{P_i\}_{i=1}^{k}\}$, k = blocksize：
      $$
      shared\_exp = \begin{cases} ceil(log_2(max_i(|V_i|))) - emax, & \text{如果} 尾数位的高比特前一/两位 \text{为1，且尾数不全为0} \\ floor(log_2(max_i(|V_i|))) - emax, & \text{其它} \end{cases} \\
      $$
      $$
      P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space blocksize\\
      $$
      - 量化后的$P_{i}$按对应的$V_{i}$的位置组成输出yOut，mxscale按对应的axis维度上的分组组成输出mxscaleOut。
    - 当dstTypeMax != 0.0/6.0/7.0时：
      - 将长向量按块分，每块长度为k，对每块单独计算一个块缩放因子$S_{fp32}^b$，再把块内所有元素用同一个$S_{fp32}^b$映射到目标低精度类型。如果最后一块不足k个元素，把缺失值视为0，按照完整块处理。
      - 找到该块中数值的最大绝对值:
      $$
      Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
      $$
      - 将FP32映射到目标数据类型可表示的范围内，其中当dst_max_value=0时，$Amax(DType)$是目标精度能表示的最大值；当dst_max_value!=0时，$Amax(DType)$是dst_max_value传入值。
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
      - 量化后的$P_{i}$按对应的$V_{i}$的位置组成输出yOut，mxscale按对应的axis维度上的分组组成输出mxscaleOut。

### NVFP4（scaleAlg=3）

沿用 V3 的参数顺序，不增加外部参数。参数组合必须同时满足：

| 参数 | NVFP4取值 |
| --- | --- |
| x | FLOAT16或BFLOAT16，ND格式，rank为1～7，支持非连续输入 |
| axis | `-1`或`rank(x)-1`，仅支持尾轴 |
| dstType / yOut | `40` / FLOAT4_E2M1，ND格式，连续输出 |
| blocksize / scaleAlg / dstTypeMax | `16` / `3` / `0.0` |
| mxscaleOut | FLOAT8_E4M3FN，ND格式，连续输出 |
| maxLowBound | 非负，转换为FP32后必须有限，允许`0.0` |
| roundModeOptional | `"rint"`、`"round"`、`"floor"`；空指针采用`"rint"` |

令尾轴长度为K，K必须是偶数，允许不是16的整数倍。每16个元素组成一块，
最后一块只使用有效元素。合法空Tensor不启动kernel。不计算per-tensor amax，
不接收或计算全局scale系数，相当于global_scale为1。

#### 计算与精度链

1. 在源FLOAT16/BFLOAT16绝对值位模式内完成块最大值规约，再将amax Cast为FP32。NaN在规约时映射为负数哨兵，以有符号整数MAX忽略NaN并识别全NaN块；元素转换时识别FP32乘积中的NaN（包含原始NaN），不把padding计为有效元素。
2. 对非零有限amax，取`a=max(amax, FP32(maxLowBound))`，在FP32中计算`a * invSix`，其中固定FP32常数`invSix=0x1.555556p-3f`（位模式`0x3e2aaaab`），先显式钳位到448，再用Ascend Cast按最近偶数模式转为E4M3FN：`scale=E4M3FN_RNE(min(FP32(a * invSix), 448))`。scale的舍入方式始终为最近偶数，不受roundModeOptional影响。
3. 将已经量化的E4M3FN scale通过Ascend Cast转回FP32，以该值计算FP32倒数`reciprocal=1/FP32(scale)`，然后计算`scaled=FP32(x)*reciprocal`。倒数使用舍入后的scale，不使用量化前的`a * invSix`。
4. 元素乘法在FP32中完成。末端转换用粘滞位保留被舍弃的FP32低位信息，再依次执行FP32→BF16（向零截断）、BF16→`fp4x2_e2m1_t`（按roundModeOptional），避免BF16中转改变E2M1舍入边界的判断。乘积中的NaN（包含原始NaN和0×Inf）在BF16阶段识别并替换为+6，再进行E2M1 Cast。±Inf饱和至±6，±0保留符号。BF16仅用于末端转换，scale、reciprocal和元素乘法均在FP32中完成；整体精度仍按下述普通E2M1最多1个相邻ULP的契约验收。

`rint`按最近偶数舍入（RNE）；`round`按最近值舍入，中点远离零；`floor`向负无穷方向舍入。
E2M1可表示的幅值为`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`。普通有限输出允许最多1个相邻可表示值的ULP距离，
按解码后的有序数值比较，不能以固定绝对误差或原始nibble相减替代。scale、特殊值编码、符号和pad必须精确一致；
该容差不适用于旧scaleAlg=0/1/2的字节精确回归。

#### 特殊值与下限

| 块内情况 | scale及reciprocal | yOut |
| --- | --- | --- |
| 有效元素全部NaN | scale为`0x7F` | 每个有效元素为+6；每对打包为`0x77` |
| 完整块含0～15个NaN，或有效尾块并非全NaN | 忽略NaN后由剩余元素的最大绝对值决定，与NaN位置无关 | 原始NaN固定输出+6，其余元素按下述对应规则计算 |
| 原始amax=0，包括NaN与±0混合 | scale为+0（`0x00`），reciprocal为+0，不应用maxLowBound | 各零保留符号；原始NaN仍输出+6 |
| amax=+Inf，包括NaN与Inf混合 | scale为448（`0x7E`），reciprocal为FP32的1/448 | +Inf为+6、-Inf为-6，原始NaN为+6，有限元素正常缩放 |
| 非零有限amax的scale舍入为0 | scale为+0，reciprocal为+Inf | 非零正/负数饱和到±6；±0乘Inf产生的NaN固定输出+6 |

maxLowBound只钳位非零有限amax；原始amax为0、Inf或有效元素全NaN时不改变相应特殊规则。
增大maxLowBound可能避免scale下溢，但不能把下溢分支的reciprocal改为0。
有效尾块不足16且全部为NaN时同样输出scale `0x7F`及有效数据`0x77`。
进入最终转换的+0/-0保留符号；上述0×Inf规则优先于零符号保留。
E2M1编码为：+0=`0x0`、-0=`0x8`、+6=`0x7`、-6=`0xF`。

#### shape、打包与pad

设输入shape为`[..., K]`，`B=ceil(K/16)`。yOut的逻辑shape仍为`[..., K]`，
每两个连续元素占1字节：前一元素在低4位，后一元素在高4位，每行占`K/2`字节。
创建FLOAT4 Tensor时shape与stride以逻辑元素为单位，分配或回读缓冲区时按打包字节数计算。

mxscaleOut的shape为`[..., ceil(B/2), 2]`，rank比输入多1，每行占`2*ceil(B/2)`字节。
第b块的scale位于该行的`[b/2, b%2]`位置（b从0开始，除法向下取整），按块顺序存储，
不进行非尾轴的两行交织。B为奇数时，该行最后一个补偶数字节固定为`0x00`，包括全NaN行。
例如输入`[2, 18]`对应yOut `[2, 18]`（每行9字节）、mxscaleOut `[2, 1, 2]`（两块均有效）；
输入`[2, 34]`对应yOut `[2, 34]`（每行17字节）、mxscaleOut `[2, 2, 2]`（三块有效，末字节pad）。

UB缓冲区按32字节对齐，按一维任务批量处理block16；对齐输入可以跨行连续处理，
非对齐行的尾块保留有效元素mask，批次不跨越行边界。最大值、scale/倒数、元素量化分别在三个VF中批量计算。
UB对齐与GM scale补偶数独立，GM只搬出有效y字节及上述scale字节，不输出UB dummy数据。
scaleAlg=0/1/2继续使用原有dtype、shape、非尾轴交织及算法语义。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnDynamicMxQuantV3GetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnDynamicMxQuantV3”接口执行计算。

```cpp
aclnnStatus aclnnDynamicMxQuantV3GetWorkspaceSize(
  const aclTensor *x,
  int64_t          axis,
  char            *roundModeOptional,
  int64_t          dstType,
  int64_t          blocksize,
  int64_t          scaleAlg,
  double           dstTypeMax,
  double           maxLowBound,
  const aclTensor *yOut,
  const aclTensor *mxscaleOut,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnDynamicMxQuantV3(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnDynamicMxQuantV3GetWorkspaceSize

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1547px"><colgroup>
  <col style="width: 200px">
  <col style="width: 120px">
  <col style="width: 250px">
  <col style="width: 330px">
  <col style="width: 212px">
  <col style="width: 100px">
  <col style="width: 190px">
  <col style="width: 145px">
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
    </tr></thead>
  <tbody>
    <tr>
      <td>x（aclTensor*）</td>
      <td>输入</td>
      <td>表示输入x，对应公式中Vi和di。</td>
      <td><ul><li>目的类型为FLOAT4_E2M1、FLOAT4_E1M2时，x的最后一维必须是偶数。</li><li>scaleAlg=3时仅支持FLOAT16、BFLOAT16，尾轴长度允许不是16的整数倍。</li><li>x的类型为FLOAT时，仅支持blocksize=32，且量化轴的维度不能小于32。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>axis（int64_t）</td>
      <td>输入</td>
      <td>表示量化发生的轴，对应公式中的axis。</td>
      <td><ul><li>取值范围为[-D, D-1]，D为x的shape的维数。</li><li>scaleAlg=3时仅支持-1或D-1。</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>roundModeOptional（char*）</td>
      <td>输入</td>
      <td>表示数据转换的模式，对应公式中的round_mode。</td>
      <td><ul><li>当dstType为40/41时，支持{"rint", "floor", "round"}。</li><li>当dstType为36/35时，仅支持{"rint"}。</li><li>传入空指针时，采用"rint"模式。</li></ul></td>
      <td>STRING</td>
      <td>ND</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstType（int64_t）</td>
      <td>输入</td>
      <td>表示指定数据转换后yOut的类型，对应公式中的DType。</td>
      <td><ul><li>输入范围为{35, 36, 40, 41}，分别对应输出yOut的数据类型为{35:FLOAT8_E5M2, 36:FLOAT8_E4M3FN, 40:FLOAT4_E2M1, 41:FLOAT4_E1M2}。</li><li>scaleAlg=3时必须为40，yOut类型必须为FLOAT4_E2M1。</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>blocksize（int64_t）</td>
      <td>输入</td>
      <td>表示指定每次量化的元素个数，对应公式中的blocksize。</td>
      <td><ul><li>scaleAlg=3时必须为16；其他算法仅支持32的倍数，不能为0，且不能超过1024。</li><li>当scaleAlg为2时，blocksize必须为32。</li><li>当x的类型为FLOAT时，blocksize必须为32。</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleAlg（int64_t）</td>
      <td>输入</td>
      <td>表示mxscaleOut的计算方法，对应公式中的scaleAlg。</td>
      <td><ul><li>支持取值0、1、2、3；3代表上述NVFP4，其余对应场景1/2/3。</li><li>当dstType为FLOAT4_E1M2时仅支持取值为0；当dstType为FLOAT4_E2M1时支持取值为0、2和3；当dstType为FLOAT8时仅支持取值为0和1。</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstTypeMax（double）</td>
      <td>输入</td>
      <td>表示maxType的取值，对应公式中的Amax(DType)。</td>
      <td><ul><li>scaleAlg=3时必须为0.0，使用FLOAT4_E2M1的最大幅值6。</li><li>其他算法沿用原约束：支持取值0.0和6.0-12.0，取值为0.0代表Amax(DType)为量化结果数据类型的最大值；取值为6.0-12.0代表Amax(DType)为传入值。仅支持在FP4E2M1和blocksize取32时设置非零值。</li></ul></td>
      <td>DOUBLE</td>
      <td>ND</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>maxLowBound（double）</td>
      <td>输入</td>
      <td>表示每个block计算出的最大绝对值的下界钳位值，对应公式中的maxLowBound。</td>
      <td><ul><li>scaleAlg=1或3时生效，其他算法必须为0.0。</li><li>取值为非负数；scaleAlg=3时还要求转换为FP32后有限，拒绝NaN、Inf或转换后溢出的值。</li><li>scaleAlg=1时，当maxLowBound > 0，每个block的最大绝对值与其取较大值。</li><li>scaleAlg=3时仅钳位非零有限amax，原始amax为0、Inf或有效元素全NaN时按NVFP4特殊值规则处理。</li></ul></td>
      <td>DOUBLE</td>
      <td>ND</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut（aclTensor*）</td>
      <td>输出</td>
      <td>表示输入x量化后的对应结果，对应公式中的Pi和di。</td>
      <td><ul><li>shape和输入x一致。</li></ul></td>
      <td>FLOAT4_E2M1、FLOAT4_E1M2、FLOAT8_E4M3FN、FLOAT8_E5M2</td>
      <td>ND</td>
      <td>1-7</td>
      <td>×</td>
    </tr>
    <tr>
      <td>mxscaleOut（aclTensor*）</td>
      <td>输出</td>
      <td>表示每个分组对应的量化尺度，对应公式中的mxscale和Sb。</td>
      <td><ul><li>在量化轴计算B=ceil(x.shape[axis]/blocksize)，该维替换为ceil(B/2)，末尾追加维度2；B为奇数时补偶数的pad填充值为0。</li><li>scaleAlg=3时仅尾轴，shape为[..., ceil(ceil(K/16)/2), 2]，scale按块顺序存储，无两行交织。</li><li>其他算法当axis为非尾轴时，mxscaleOut输出需要对每两行数据进行交织处理。</li></ul></td>
      <td>scaleAlg=3为FLOAT8_E4M3FN；其他算法为FLOAT8_E8M0</td>
      <td>ND</td>
      <td>1-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 253px">
  <col style="width: 140px">
  <col style="width: 762px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>x存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td> x、axis、roundModeOptional、dstType、blocksize、scaleAlg、dstTypeMax、maxLowBound、yOut、mxscaleOut的数据类型和数据格式不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>x、yOut或mxscaleOut的shape不满足校验条件。</td>
    </tr>
    <tr>
      <td>axis、roundModeOptional、dstType、blocksize、scaleAlg、dstTypeMax不符合当前支持的值。</td>
    </tr>
    <tr>
      <td>maxLowBound不为0.0但scaleAlg不是1或3，或maxLowBound为负数；scaleAlg=3时maxLowBound转换为FP32后非有限。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_RUNTIME_ERROR</td>
      <td>361001</td>
      <td>当前平台不在支持的平台范围内。</td>
    </tr>
  </tbody></table>

## aclnnDynamicMxQuantV3

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1149px"><colgroup>
  <col style="width: 173px">
  <col style="width: 124px">
  <col style="width: 852px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnDynamicMxQuantV3GetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性计算：
  - aclnnDynamicMxQuantV3默认确定性实现。
- 关于x、mxscaleOut的shape约束说明如下：
  - rank(mxscaleOut) = rank(x) + 1。
  - axis_change = axis if axis >= 0 else axis + rank(x)。
  - mxscaleOut.shape[axis_change] = ceil(ceil(x.shape[axis_change] / blocksize) / 2)。
  - mxscaleOut.shape[-1] = 2。
  - 其他维度与输入x一致。
- 当x的数据类型为FLOAT时：
  - blocksize必须为32。
  - 量化轴的维度不能小于32。
- maxLowBound约束说明如下：
  - scaleAlg=1或3时生效，其他算法maxLowBound必须为0.0。
  - maxLowBound必须为非负数。
  - scaleAlg=1时，当maxLowBound > 0，每个block计算出的最大绝对值将与maxLowBound取较大值后再用于scale计算。
  - scaleAlg=3时，maxLowBound转换为FP32后还必须有限，只对非零有限amax取下限；零、Inf及全NaN块见NVFP4特殊值规则。
- scaleAlg=3的参数组合、E4M3FN scale、尾轴偶数K、打包与pad约束见上述NVFP4说明；FP32输入、非尾轴、其他dstType、blocksize或非零dstTypeMax均不支持。

## 调用示例

### NVFP4示例（scaleAlg=3）

使用已验证的[test_aclnn_dynamic_mx_quant_nvfp4.cpp](../examples/arch35/test_aclnn_dynamic_mx_quant_nvfp4.cpp)。
程序接收`DEVICE OPAPI_LIBRARY`两个参数，显式加载本地opapi并调用原V3两段式符号。
输入为FLOAT16 `[6, -6]`、shape `[2]`，参数为`axis=-1, dstType=40, blocksize=16, scaleAlg=3, dstTypeMax=0, maxLowBound=0, roundMode="rint"`。
yOut的逻辑shape为`[2]`，实际缓冲区1字节；mxscaleOut为FLOAT8_E4M3FN、shape `[1, 2]`，实际缓冲区2字节。
预期输出为`packed y=f7 scale=38,0`，即y=`0xF7`、scale=`[0x38, 0x00]`（有效scale为1，末字节为pad）。
选择健康设备运行功能用例，允许与已有任务共用；使用调用方的stream和内存管理，不重置设备或结束其他进程。

### FP8示例（原scaleAlg=1）

以下保留原FP8示例，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。
NVFP4的FP4打包缓冲区按上面的独立示例分配。

```Cpp
#include <iostream>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_dynamic_mx_quant_v3.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define CHECK_FREE_RET(cond, return_expr) \
    do {                                  \
        if (!(cond)) {                    \
            Finalize(deviceId, stream);   \
            return_expr;                  \
        }                                 \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

    int64_t
    GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // 固定写法，资源初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

void Finalize(int32_t deviceId, aclrtStream stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

int aclnnDynamicMxQuantV3Test(int32_t deviceId, aclrtStream& stream)
{
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口自定义构造
    std::vector<int64_t> xShape = {1, 4};
    std::vector<int64_t> yOutShape = {1, 4};
    std::vector<int64_t> mxscaleOutShape = {1, 1, 2};
    void* xDeviceAddr = nullptr;
    void* yOutDeviceAddr = nullptr;
    void* mxscaleOutDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* yOut = nullptr;
    aclTensor* mxscaleOut = nullptr;
    //对应BF16的值(0, 8, 64, 512)
    std::vector<uint16_t> xHostData = {0, 16640, 17024, 17408};
    //对应float8_e4m3的值(0, 4, 32, 256)
    std::vector<uint8_t> yOutHostData = {0, 72, 96, 120};
    //对应float8_e8m0的值(2)
    std::vector<uint8_t> mxscaleOutHostData = {128, 0};
    int64_t axis = -1;
    char* roundModeOptional = const_cast<char*>("rint");
    int64_t dstType = 36;
    int64_t blocksize = 32;
    int64_t scaleAlg = 1;
    double dstTypeMax = 0.0;
    double maxLowBound = 0.5;
    // 创建x aclTensor
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &x);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> xTensorPtr(x, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> xDeviceAddrPtr(xDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建yOut aclTensor
    ret = CreateAclTensor(yOutHostData, yOutShape, &yOutDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &yOut);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> yOutTensorPtr(yOut, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> yOutDeviceAddrPtr(yOutDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建mxscaleOut aclTensor
    ret = CreateAclTensor(mxscaleOutHostData, mxscaleOutShape, &mxscaleOutDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &mxscaleOut);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> mxscaleOutTensorPtr(mxscaleOut, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> mxscaleOutDeviceAddrPtr(mxscaleOutDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 调用CANN算子库API，需要修改为具体的API名称
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    // 调用aclnnDynamicMxQuantV3第一段接口
    ret = aclnnDynamicMxQuantV3GetWorkspaceSize(x, axis, roundModeOptional, dstType, blocksize, scaleAlg, dstTypeMax, maxLowBound, yOut, mxscaleOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnDynamicMxQuantV3GetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    std::unique_ptr<void, aclError (*)(void*)> workspaceAddrPtr(nullptr, aclrtFree);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddrPtr.reset(workspaceAddr);
    }
    // 调用aclnnDynamicMxQuantV3第二段接口
    ret = aclnnDynamicMxQuantV3(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnDynamicMxQuantV3 failed. ERROR: %d\n", ret); return ret);

    //（固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    auto size = GetShapeSize(yOutShape);
    std::vector<uint8_t> yOutData(
        size, 0);  // C语言中无法直接打印fp8的数据，需要用uint8读出来，自行通过二进制转成fp8
    ret = aclrtMemcpy(yOutData.data(), yOutData.size() * sizeof(yOutData[0]), yOutDeviceAddr,
                      size * sizeof(yOutData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy yOut from device to host failed. ERROR: %d\n", ret);
              return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("yOut[%ld] is: %d\n", i, yOutData[i]);
    }
    size = GetShapeSize(mxscaleOutShape);
    std::vector<uint8_t> mxscaleOutData(
        size, 0);  // C语言中无法直接打印fp8的数据，需要用uint8读出来，自行通过二进制转成fp8
    ret = aclrtMemcpy(mxscaleOutData.data(), mxscaleOutData.size() * sizeof(mxscaleOutData[0]), mxscaleOutDeviceAddr,
                      size * sizeof(mxscaleOutData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy mxscaleOut from device to host failed. ERROR: %d\n", ret);
              return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("mxscaleOut[%ld] is: %d\n", i, mxscaleOutData[i]);
    }
    return ACL_SUCCESS;
}

int main()
{
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = aclnnDynamicMxQuantV3Test(deviceId, stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnDynamicMxQuantV3Test failed. ERROR: %d\n", ret); return ret);

    Finalize(deviceId, stream);
    return 0;
}
```
