# aclnnNormalizeBBox

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>     |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- 接口功能：NormalizeBBox（框归一化）用于目标检测 Prediction 阶段，将经过 NMS 筛选后得到的预选框绝对像素坐标，按对应图像的高（height）与宽（width）逐 batch 归一化到 `[0, 1]` 区间，得到相对坐标框。每个框由 4 个坐标 `[y_min, x_min, y_max, x_max]` 构成，y 系坐标（第 0、2 位）除以 height、x 系坐标（第 1、3 位）除以 width。逆操作为 `ToAbsoluteBBox`（乘法还原）。

- 计算公式：

  对第 b 个 batch，令 $h = shapeHw[b, 0]$、$w = shapeHw[b, 1]$（int32 转 float）：

  $$
  y_{b,i} = boxes_{b,i} / [h, w, h, w]
  $$

  其中 $i$ 遍历该 batch 内的每个框。boxes 第 0 维为 batch，coord 轴（大小为 4）与 batch 之间可有任意多个中间维（其乘积为每 batch 的框数 num），boxes 的 rank 支持 2~8。`reversedBox` 仅改变 coord 轴在内存中的位置，不改变数学语义：

  - `reversedBox = false`：boxes 形如 `(batch, ..., 4)`，coord 轴在最后一维（如 `(batch, num, 4)`、`(batch, H, W, 4)`）。
  - `reversedBox = true`：boxes 形如 `(batch, 4, ...)`，coord 轴在第 1 维（如 `(batch, 4, num)`、`(batch, 4, H, W)`）。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnNormalizeBBoxGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnNormalizeBBox"接口执行计算。

```cpp
aclnnStatus aclnnNormalizeBBoxGetWorkspaceSize(
  const aclTensor  *boxes,
  const aclTensor  *shapeHw,
  bool              reversedBox,
  aclTensor        *y,
  uint64_t         *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnNormalizeBBox(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnNormalizeBBoxGetWorkspaceSize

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
      <td>boxes（aclTensor*）</td>
      <td>输入</td>
      <td>表示预选框的绝对坐标，对应公式中boxes。每个框由4个坐标[y_min, x_min, y_max, x_max]构成。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型与y保持一致。</li><li>第0维为batch。reversedBox为false时coord轴(大小为4)在最后一维，形如(batch, ..., 4)；reversedBox为true时coord轴在第1维，形如(batch, 4, ...)。batch与coord轴之间的中间维任意(其乘积为每batch的框数num)。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>shapeHw（aclTensor*）</td>
      <td>输入</td>
      <td>表示每个batch对应图像的尺寸信息，逐batch取[h, w, *]，对应公式中h、w。</td>
      <td><ul><li>不支持空Tensor。</li><li>第二维必须为3，仅前2个元素([0]=h, [1]=w)参与计算，第3个元素为保留位不使用。</li><li>第0维(batch)必须与boxes的第0维一致。</li></ul></td>
      <td>INT32</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
    </tr>
    <tr>
      <td>reversedBox（bool）</td>
      <td>输入</td>
      <td>表示boxes的坐标layout开关，对应公式中reversedBox。false表示coord轴在最后一维(batch, ..., 4)，true表示coord轴在第1维(batch, 4, ...)。</td>
      <td>默认值为false。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y（aclTensor*）</td>
      <td>输出</td>
      <td>表示归一化后的相对坐标框，对应公式中y。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型、shape与boxes完全一致。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2-8</td>
      <td>×</td>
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

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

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
      <td>boxes、shapeHw、y存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="6">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="6">161002</td>
      <td>boxes或y的数据类型不在支持的范围之内（仅支持FLOAT、FLOAT16、BFLOAT16）。</td>
    </tr>
    <tr>
      <td>shapeHw的数据类型不是INT32。</td>
    </tr>
    <tr>
      <td>boxes的rank不在[2, 8]范围内，或shapeHw的shape不是2维。</td>
    </tr>
    <tr>
      <td>shapeHw的第二维不等于3。</td>
    </tr>
    <tr>
      <td>reversedBox为false时boxes最后一维不等于4，或reversedBox为true时boxes第二维不等于4。</td>
    </tr>
    <tr>
      <td>boxes与shapeHw的batch维不一致，或y的dtype/shape与boxes不一致。</td>
    </tr>
  </tbody></table>

## aclnnNormalizeBBox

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
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnNormalizeBBoxGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性说明：aclnnNormalizeBBox默认确定性实现（仅含逐元素除法，无累加/规约，相同输入必产生相同输出）。
- 数据类型约束：boxes与y的数据类型必须一致且仅支持FLOAT、FLOAT16、BFLOAT16；shapeHw固定为INT32，计算时在核内转换为boxes的浮点类型参与除法。
- shape约束：boxes与shapeHw的batch维必须一致；shapeHw第二维固定为3，仅[0]=h、[1]=w参与计算。
- 数值约束：当shapeHw中的h或w为0时，结果按IEEE 754产生inf/nan，不做特殊防护（对齐legacy语义，业务侧应保证图像尺寸为正整数）。

## 调用示例

示例代码如下，仅供参考，完整编译与执行过程请参考[examples/test_aclnn_normalize_bbox.cpp](../examples/test_aclnn_normalize_bbox.cpp)。

```Cpp
// 1. 创建 boxes 和 shapeHw 的 aclTensor（省略内存分配细节）
// boxes: shape (1, 2, 4), dtype FLOAT
// shapeHw: shape (1, 3), dtype INT32, 值为 [100, 200, 0]
aclTensor* boxes = nullptr;
aclTensor* shapeHw = nullptr;
aclTensor* out = nullptr;
bool reversedBox = false;

// 2. 调用第一段接口：计算 workspaceSize
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnNormalizeBBoxGetWorkspaceSize(boxes, shapeHw, reversedBox, out, &workspaceSize, &executor);

// 3. 申请 device workspace 内存
void* workspaceAddr = nullptr;
aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);

// 4. 调用第二段接口：执行计算
aclnnNormalizeBBox(workspaceAddr, workspaceSize, executor, stream);
aclrtSynchronizeStream(stream);

// 5. 释放资源（省略）
```
