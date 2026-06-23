# aclnnActsUlq

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

aclnnActsUlq实现ActsULQ（Uniform Linear Quantization）fake quantization算子，用于量化感知训练（QAT）场景。该算子模拟INT8量化过程的前向传播，输出量化后的近似值以及量化损失信息。

- 接口功能：对输入数据进行均匀线性量化模拟，输出量化结果、边界掩码和量化损失。
- 计算公式：

  **1. 计算量化范围**

  $$
  ori\_clip\_min = \begin{cases} 0 & \text{if } fixedMin \\ \min(clampMin, 0) & \text{otherwise} \end{cases}
  $$

  $$
  ori\_clip\_max = \max(clampMax, 255 \times 1.192092896 \times 10^{-7})
  $$

  **2. 计算scale和offset**

  $$
  scale = \frac{ori\_clip\_max - ori\_clip\_min}{255}
  $$

  $$
  offset = round\left(\frac{ori\_clip\_min}{scale}\right)
  $$

  **3. 计算fake quant的clip边界**

  $$
  clip\_min = scale \times offset
  $$

  $$
  clip\_max = scale \times (offset + 255)
  $$

  **4. 对data做clamp**

  $$
  clamped\_x = \min(\max(data, clip\_min), clip\_max)
  $$

  **5. 生成mask**

  $$
  clampMinMask = \begin{cases} 1.0 & \text{if } data \geq clip\_min \\ 0.0 & \text{otherwise} \end{cases}
  $$

  $$
  clampMaxMask = \begin{cases} 1.0 & \text{if } data \leq clip\_max \\ 0.0 & \text{otherwise} \end{cases}
  $$

  **6. 量化**

  $$
  raw\_x = \frac{clamped\_x}{scale}
  $$

  $$
  round\_x = round(raw\_x)
  $$

  **7. 计算clamped_loss**

  $$
  clamped\_loss = \frac{round\_x - raw\_x}{255}
  $$

  **8. 计算loss_m**

  $$
  raw\_m = \frac{ori\_clip\_min}{scale}
  $$

  $$
  round\_m = round(raw\_m)
  $$

  $$
  loss\_m = \frac{round\_m - raw\_m}{255}
  $$

  **9. 根据mask选择loss**

  $$
  xClampedLoss = \begin{cases} clamped\_loss & \text{if } clampMinMask = 1.0 \\ loss\_m & \text{otherwise} \end{cases}
  $$

  $$
  xClampedLoss = \begin{cases} xClampedLoss & \text{if } clampMaxMask = 1.0 \\ loss\_m & \text{otherwise} \end{cases}
  $$

  **10. 计算output**

  $$
  output = round\_x \times scale
  $$

## 函数原型

```cpp
aclnnStatus aclnnActsUlqGetWorkspaceSize(
  const aclTensor  *data,
  const aclTensor  *clampMin,
  const aclTensor  *clampMax,
  bool              fixedMin,
  int64_t           numBits,
  aclTensor        *output,
  aclTensor        *clampMinMask,
  aclTensor        *clampMaxMask,
  aclTensor        *xClampedLoss,
  uint64_t         *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnActsUlq(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnActsUlqGetWorkspaceSize

- **参数说明**

  <table style="table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 300px">
  <col style="width: 350px">
  <col style="width: 250px">
  <col style="width: 100px">
  <col style="width: 100px">
  <col style="width: 100px">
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
      <td>data（aclTensor*）</td>
      <td>输入</td>
      <td>表示输入数据张量，对应公式中data。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型与clampMin、clampMax的数据类型必须一致。</li><li>shape需要与clampMin、clampMax满足broadcast关系。</li></ul></td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>clampMin（aclTensor*）</td>
      <td>输入</td>
      <td>表示量化下界张量，对应公式中clampMin。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型必须与data一致。</li><li>shape需要与data、clampMax满足broadcast关系。</li></ul></td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>clampMax（aclTensor*）</td>
      <td>输入</td>
      <td>表示量化上界张量，对应公式中clampMax。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型必须与data一致。</li><li>shape需要与data、clampMin满足broadcast关系。</li></ul></td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>fixedMin（bool）</td>
      <td>输入</td>
      <td>表示是否固定下界为0，对应公式中fixedMin。true时ori_clip_min=0，false时ori_clip_min=min(clampMin,0)。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>numBits（int64_t）</td>
      <td>输入</td>
      <td>表示量化位宽，对应公式中numBits。当前仅支持8。</td>
      <td>当前仅支持传入8，传入其他值将报错。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>output（aclTensor*）</td>
      <td>输出</td>
      <td>表示量化输出张量，对应公式中output。</td>
      <td><ul><li>不支持空Tensor。</li><li>数据类型必须与data一致。</li><li>shape必须是data、clampMin、clampMax broadcast后的结果shape。</li></ul></td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>clampMinMask（aclTensor*）</td>
      <td>输出</td>
      <td>表示下界掩码张量，对应公式中clampMinMask。值为1.0（data≥clip_min）或0.0。</td>
      <td><ul><li>不支持空Tensor。</li><li>数据类型必须与data一致。</li><li>shape必须与output一致。</li></ul></td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>clampMaxMask（aclTensor*）</td>
      <td>输出</td>
      <td>表示上界掩码张量，对应公式中clampMaxMask。值为1.0（data≤clip_max）或0.0。</td>
      <td><ul><li>不支持空Tensor。</li><li>数据类型必须与data一致。</li><li>shape必须与output一致。</li></ul></td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>xClampedLoss（aclTensor*）</td>
      <td>输出</td>
      <td>表示量化损失张量，对应公式中xClampedLoss。</td>
      <td><ul><li>不支持空Tensor。</li><li>数据类型必须与data一致。</li><li>shape必须与output一致。</li></ul></td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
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
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>data、clampMin、clampMax、output、clampMinMask、clampMaxMask或xClampedLoss存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>data、clampMin或clampMax的数据类型不在支持范围内（仅支持FLOAT、FLOAT16）。</td>
    </tr>
    <tr>
      <td>data、clampMin和clampMax的数据类型不一致。</td>
    </tr>
    <tr>
      <td>output、clampMinMask、clampMaxMask或xClampedLoss的数据类型与data不一致。</td>
    </tr>
    <tr>
      <td>data、clampMin或clampMax的shape维度不在支持范围内（0-8维）。</td>
    </tr>
    <tr>
      <td>numBits的值不为8。</td>
    </tr>
  </tbody></table>

## aclnnActsUlq

- **参数说明**

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead>
    <tr><th>参数名</th><th>输入/输出</th><th>描述</th></tr>
  </thead>
  <tbody>
    <tr><td>workspace</td><td>输入</td><td>在Device侧申请的workspace内存地址。</td></tr>
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnActsUlqGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

## 约束说明

- 确定性说明：aclnnActsUlq默认确定性实现。
- <term>Ascend 950PR/Ascend 950DT</term>：data、clampMin、clampMax仅支持FLOAT16和FLOAT数据类型，numBits仅支持8。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/context/编译与运行样例.md)。

```Cpp
// 调用示例占位，待开发阶段补充
```
