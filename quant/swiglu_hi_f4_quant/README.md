# SwigluHiF4Quant

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960</term> | √ |
| <term>Ascend 950PR/Ascend 950DT</term> | × |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |
| <term>Kirin X90 处理器系列产品</term> | × |
| <term>Kirin 9030 处理器系列产品</term> | × |

## 功能说明

- 算子功能：融合算子，实现 SwiGLU 激活函数与 HiFloat4 块量化的组合计算。先对输入计算 SwiGLU 激活函数，然后对结果进行基于块的 HiFloat4 量化，输出 FP4 量化张量和对应的 HIFLOAT4_SCALE 缩放因子。

- swigluMode为0时的计算公式：

  $$
  swigluOut_i = Swish(A_i) \times B_i
  $$

  $$
  y, hif4Scale = HiF4Quant(swigluOut_i)
  $$

  其中，$A_i$表示$x_i$的前半部分（或后半部分，由activateLeft决定），$B_i$表示$x_i$的另一半部分。

- swigluMode为1时的计算公式：

  $$
  x\_glu = x\_glu.clamp(max=clampLimit)
  $$

  $$
  x\_linear = x\_linear.clamp(min=-clampLimit, max=clampLimit)
  $$

  $$
  out\_glu = x\_glu \times sigmoid(gluAlpha \times x\_glu)
  $$

  $$
  swigluOut_i = out\_glu \times (x\_linear + gluBias)
  $$

  $$
  y, hif4Scale = HiF4Quant(swigluOut_i)
  $$

  其中，$x\_glu$表示$x_i$的偶数索引部分，$x\_linear$表示$x_i$的奇数索引部分。

- HiFloat4量化逻辑（block-wise，block size = 64）：

  - 将SwiGLU输出按每64个元素（记为$V_{64}$）分块，对每个block独立计算量化参数。

  **Step 1：逐级求最大值**

  $$
  V_{max16}[k] = \max_{j=0}^{3} |V_{64}[4k+j]|, \quad k = 0,1,\ldots,15 \quad \text{(每相邻4个元素取绝对值最大，共16个值)}
  $$

  $$
  V_{max8}[m] = \max(V_{max16}[2m],\; V_{max16}[2m+1]), \quad m = 0,1,\ldots,7 \quad \text{(每相邻2个取最大，共8个值)}
  $$

  $$
  V_{max} = \max_{m=0}^{7} V_{max8}[m] \quad \text{(整个block的最大绝对值)}
  $$

  **Step 2：Level-1 缩放因子（E6M2 格式）**

  $$
  SF = V_{max} \times \frac{1}{7} \quad \text{(BF16常数乘法)}
  $$

  $$
  e8 = \text{Cast}_{fp8\_e6m2}(SF) \quad \text{(BF16→E6M2格式转换)}
  $$

  $$
  SF_{rec} = \frac{1}{SF} \quad \text{(BF16倒数)}
  $$

  **Step 3：Level-2 缩放因子（8个E1，每8个元素共享1个）**

  $$
  E1\_8[m] = \begin{cases} 1, & V_{max8}[m] \times SF_{rec} \geq 4 \\ 0, & \text{otherwise} \end{cases}, \quad m = 0,1,\ldots,7
  $$

  **Step 4：Level-3 缩放因子（16个E1，每4个元素共享1个）**

  $$
  E1\_16[k] = \begin{cases} 1, & V_{max16}[k] \times SF_{rec} \times 2^{-E1\_8[\lfloor k/2 \rfloor]} \geq 2 \\ 0, & \text{otherwise} \end{cases}, \quad k = 0,1,\ldots,15
  $$

  **Step 5：量化输出（E1M2 格式，溢出饱和）**

  $$
  V_{in} = V_{64} \times SF_{rec} \times 2^{-E1\_8} \times 2^{-E1\_16} \quad \text{(逐元素缩放)}
  $$

  $$
  y = \text{SatCast}_{fp4x2\_e1m2}(V_{in}) \quad \text{(BF16→E1M2格式转换，溢出饱和)}
  $$

  **输出 scale 组装**：每个block的 scale 为 HIFLOAT4_SCALE 类型，由 e8（E6M2）、E1\_8（8-bit）、E1\_16（16-bit）组合编码而成，共 4 字节 = 32-bit。

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 120px">
  <col style="width: 100px">
  <col style="width: 380px">
  <col style="width: 280px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>输入张量，在 activate_dim 维度上的尺寸必须是 2 的倍数，最后一维必须能被 128 整除</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>group_index</td>
      <td>可选输入</td>
      <td>MoE 分组索引，1 维张量，shape[groupNum]，1 ≤ groupNum ≤ 512</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>activate_dim</td>
      <td>属性</td>
      <td>SwiGLU 的分割维度，当前仅支持 -1</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>activate_left</td>
      <td>属性</td>
      <td>表示 SwiGLU 时激活左半部或右半部</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>swiglu_mode</td>
      <td>属性</td>
      <td>SwiGLU 计算模式：0=传统左右切分，1=奇偶分块变体</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>clamp_limit</td>
      <td>属性</td>
      <td>变体 SwiGLU 的门限值，swiglu_mode=1 时必须大于 0</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>glu_alpha</td>
      <td>属性</td>
      <td>变体 SwiGLU 的缩放参数，swiglu_mode=1 时生效</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>glu_bias</td>
      <td>属性</td>
      <td>变体 SwiGLU 的偏差参数，swiglu_mode=1 时生效</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>属性</td>
      <td>量化轴，沿此维度进行分块量化，当前仅支持 -1</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scale_alg</td>
      <td>属性</td>
      <td>HiFloat4 量化 scale 算法：0=mse_first（默认，有偏，Level-2/3 判定阈值 4/2，网格利用率高 MSE 更优，建议 PTQ 推理场景）；1=unbiased（无偏，阈值 3.75/1.875 即 RNE 中点，消除 [3.5,4)/[1.75,2) 区间的饱和截断偏差，建议训练场景）</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>量化后的 HiFloat4 输出张量，每字节包含 2 个 fp4x2_e1m2 元素</td>
      <td>HIFLOAT4</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>输出</td>
      <td>每个量化块的 FP32 缩放因子，倒数第二维为 ceil(y[-1] / 64)，最后一维固定为[1]</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入 x 支持 2-7 维张量，在 activate_dim 指定维度上的尺寸必须能被 2 整除。
- 输入 x 的最后一维必须能被 128 整除。
- activate_dim 和 axis 当前仅支持 -1。
- HiFloat4 量化的 block size 固定为 64，不可修改。
- scale_alg 仅支持 0（mse_first，默认）或 1（unbiased），其他取值报错；两种模式下 SF 计算、scale 输出格式与反量化计算完全一致。
- 输出 y 的最后一维等于输入 x 最后一维的一半。
- 输出 scale 的-2维为 ceil(y[-1] / 64)，-1维度固定为 [1]。
- group_index 所有元素之和不能大于输入 x 除尾轴之外剩余轴的乘积，每个元素需大于 0。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :------- | :------- | :--- |
| aclnn调用 | [test_aclnn_swiglu_hi_f4_quant](./examples/arch92/test_aclnn_swiglu_hi_f4_quant.cpp) | 通过[aclnnSwigluHiF4Quant](./docs/aclnnSwigluHiF4Quant.md)接口方式调用SwigluHiF4Quant算子。 |
