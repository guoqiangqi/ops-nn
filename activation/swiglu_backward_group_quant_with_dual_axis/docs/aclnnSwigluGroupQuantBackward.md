# aclnnSwigluGroupQuantBackward

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/activation/swiglu_backward_group_quant_with_dual_axis)

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas 推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas 训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：融合算子，完成带可选Clamp和weight的SwiGLU反向计算，并对grad_x分别沿-1轴和-2轴进行CuBLAS算法的动态MX量化，输出FP8结果及E8M0缩放因子。

- 支持场景：
  - 非group场景：不传入groupIndexOptional和weight，返回y1Out、scale1Out、y2Out和scale2Out。
  - group场景：传入groupIndexOptional，可选传入weight和yOrigin；传入weight时额外返回gradWeightOutOptional。
  - 当前仅支持二维输入，x的shape为[T, 2H]，gradY的shape为[T, H]，其中x的尾轴必须为64元素对齐。

- 反向计算公式：

  将x沿最后一维切分为a和b：

  $$
  a = \mathbf{x}[:, 0:H], \qquad b = \mathbf{x}[:, H:2H]
  $$

  当clampLimit > 0时：

  $$
  a_c = \min(a, \text{clampLimit})
  $$

  $$
  b_c = \min(\max(b, -\text{clampLimit}), \text{clampLimit})
  $$

  当clampLimit=-1时，$a_c=a$、$b_c=b$。令：

  $$
  s = \sigma(\alpha a_c) = \frac{1}{1+\exp(-\alpha a_c)}
  $$

  如果不传入weight，$g=\mathbf{gradY}$；如果传入weight，$g=\mathbf{gradY}\times\mathbf{weight}[:,None]$。反向结果为：

  $$
  \mathbf{grad}_{a} =
  g \times (b_c+\text{bias}) \times s
  \times (1+\alpha a_c(1-s)) \times \text{mask}_{a}
  $$

  $$
  \mathbf{grad}_{b} =
  g \times a_c \times s \times \text{mask}_{b}
  $$

  其中，$\text{mask}_{a}=\mathbb{I}(a\leq\text{clampLimit})$，
  $\text{mask}_{b}=\mathbb{I}(-\text{clampLimit}\leq b\leq\text{clampLimit})$。
  未启用Clamp时两个mask均为1。最终：

  $$
  \mathbf{gradX} = \operatorname{concat}(\mathbf{grad}_{a}, \mathbf{grad}_{b})
  $$

- gradWeight计算公式（仅当同时传入weight和yOrigin时计算）：

  $$
  \mathbf{gradWeight}[t] =
  \sum_{h=0}^{H-1}\mathbf{gradY}[t,h]\times\mathbf{yOrigin}[t,h]
  $$

- 双轴动态MX量化：

  以32个元素为一个MX量化块，计算块内绝对值最大值对应的二次幂缩放因子：

  $$
  \text{scale} =
  \operatorname{ceil\_power\_of\_two}
  \left(\frac{\operatorname{amax}}{\text{fp8\_max}}\right)
  $$

  $$
  \text{output} =
  \operatorname{cast}_{\text{dstType}}
  \left(\frac{\mathbf{gradX}}{\text{scale}}\right)
  $$

  dstType=36时使用FLOAT8_E4M3FN的fp8_max，dstType=35时使用FLOAT8_E5M2的fp8_max；两种类型的量化流程一致，仅目标类型的最大值不同。

  - -1轴量化结果为y1Out和scale1Out。
  - -2轴量化结果为y2Out和scale2Out。
  - scale1Out和scale2Out的数据类型均为FLOAT8_E8M0。

- group场景的groupIndexOptional采用cumsum模式。设其元素为
  $\{t_0,t_1,\ldots,t_{G-1}\}$，必须满足：

  $$
  0 < t_0 < t_1 < \cdots < t_{G-1}=T
  $$

  第g组覆盖行区间$[t_{g-1},t_g)$，其中$t_{-1}=0$。groupIndexOptional仅用于-2轴量化分组边界，不改变SwiGLU反向计算的全部T行。

  group场景的scale2Out shape为[floor(T/64)+G, 2H, 2]。其中额外的分组行用于实现group边界偏移排布，不是普通的无效padding；读取scale2Out时必须遵循相同的group布局。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用aclnnSwigluGroupQuantBackwardGetWorkspaceSize接口获取计算所需workspace大小以及包含算子计算流程的执行器，再调用aclnnSwigluGroupQuantBackward接口执行计算。

```Cpp
aclnnStatus aclnnSwigluGroupQuantBackwardGetWorkspaceSize(
    const aclTensor *gradY,
    const aclTensor *x,
    const aclTensor *weightOptional,
    const aclTensor *yOriginOptional,
    const aclTensor *groupIndexOptional,
    double           clampLimit,
    double           alpha,
    double           bias,
    int64_t          quantMode,
    int64_t          dstType,
    const aclTensor *y1Out,
    const aclTensor *scale1Out,
    const aclTensor *y2Out,
    const aclTensor *scale2Out,
    const aclTensor *gradWeightOutOptional,
    uint64_t        *workspaceSize,
    aclOpExecutor   **executor)
```

```Cpp
aclnnStatus aclnnSwigluGroupQuantBackward(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnSwigluGroupQuantBackwardGetWorkspaceSize

- **参数说明：**

  <table><colgroup>
  <col style="width: 190px">
  <col style="width: 120px">
  <col style="width: 300px">
  <col style="width: 360px">
  <col style="width: 220px">
  <col style="width: 100px">
  <col style="width: 120px">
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
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>gradY（aclTensor*）</td>
      <td>输入</td>
      <td>SwiGLU输出的反向梯度。</td>
      <td><ul><li>shape为[T, H]。</li><li>数据类型必须与x一致。</li><li>不支持空Tensor。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x（aclTensor*）</td>
      <td>输入</td>
      <td>SwiGLU前向输入。</td>
      <td><ul><li>shape为[T, 2H]。</li><li>最后一维必须为64的整数倍。</li><li>数据类型必须为FLOAT16或BFLOAT16。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>weightOptional（aclTensor*）</td>
      <td>输入（可选）</td>
      <td>每个token对应的weight。</td>
      <td><ul><li>shape为[T]。</li><li>仅group场景支持传入。</li><li>传入weight时必须同时传入yOrigin。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>yOriginOptional（aclTensor*）</td>
      <td>输入（可选）</td>
      <td>SwiGLU前向输出的原始值，用于计算gradWeight。</td>
      <td><ul><li>shape为[T, H]，必须与gradY一致。</li><li>数据类型必须与x一致。</li><li>必须与weight成对传入。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>groupIndexOptional（aclTensor*）</td>
      <td>输入（可选）</td>
      <td>分组量化边界。</td>
      <td><ul><li>shape为[G]，dtype为INT64。</li><li>采用cumsum模式，必须满足严格递增且最后一个值为T。</li><li>传空指针时表示非group场景。</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>clampLimit（double）</td>
      <td>输入</td>
      <td>Clamp反向传播阈值。</td>
      <td><ul><li>取值为-1.0或大于0。</li><li>-1.0表示不启用Clamp。</li></ul></td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>alpha（double）</td>
      <td>输入</td>
      <td>SwiGLU变体的alpha系数。</td>
      <td>必须大于0，常用值为1.702。</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>bias（double）</td>
      <td>输入</td>
      <td>SwiGLU变体的bias系数。</td>
      <td>当前默认值为0。</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>quantMode（int64_t）</td>
      <td>输入</td>
      <td>量化模式。</td>
      <td>当前仅支持1，表示双轴MX量化。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstType（int64_t）</td>
      <td>输入</td>
      <td>FP8输出类型。</td>
      <td>35表示FLOAT8_E5M2，36表示FLOAT8_E4M3FN。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y1Out（aclTensor*）</td>
      <td>输出</td>
      <td>-1轴量化结果。</td>
      <td>shape与x一致，数据类型由dstType决定。</td>
      <td>FLOAT8_E4M3FN、FLOAT8_E5M2</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scale1Out（aclTensor*）</td>
      <td>输出</td>
      <td>-1轴MX缩放因子。</td>
      <td>shape为[T, ceil(2H/64), 2]，dtype为FLOAT8_E8M0。</td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>y2Out（aclTensor*）</td>
      <td>输出</td>
      <td>-2轴量化结果。</td>
      <td>shape与x一致，数据类型由dstType决定。</td>
      <td>FLOAT8_E4M3FN、FLOAT8_E5M2</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scale2Out（aclTensor*）</td>
      <td>输出</td>
      <td>-2轴MX缩放因子。</td>
      <td><ul><li>非group：shape为[ceil(T/64), 2H, 2]。</li><li>group：shape为[floor(T/64)+G, 2H, 2]，额外行用于group偏移布局。</li><li>dtype为FLOAT8_E8M0。</li></ul></td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gradWeightOutOptional（aclTensor*）</td>
      <td>输出（可选）</td>
      <td>weight的梯度。</td>
      <td><ul><li>仅在weight和yOrigin同时传入时输出。</li><li>shape为[T]，dtype与weight一致。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回Device侧所需workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回包含算子执行流程的op执行器。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口会完成入参校验，错误包括：

  <table><colgroup>
  <col style="width: 260px">
  <col style="width: 130px">
  <col style="width: 760px">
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
      <td>必选输入、输出或workspace/executor指针为空。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>输入输出数据类型、数据格式、shape或属性值不满足约束。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_RUNTIME_ERROR</td>
      <td>361001</td>
      <td>当前平台不在算子支持范围内。</td>
    </tr>
  </tbody>
  </table>

## aclnnSwigluGroupQuantBackward

- **参数说明：**

  <table><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 850px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>由第一段接口获取的workspace大小。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>包含算子执行流程的op执行器。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 输入输出约束：
  - 仅支持二维输入，x为[T, 2H]，gradY/yOrigin为[T, H]。
  - x与gradY的数据类型必须一致，仅支持FLOAT16和BFLOAT16。
  - x的最后一维必须为64的整数倍；不支持空Tensor。
  - 支持非连续Tensor，接口内部会按ND格式转为连续Tensor后计算。
- groupIndex约束：
  - 采用cumsum模式，不是count模式。
  - 必须为非空一维INT64 Tensor，满足严格递增，且最后一个值等于T。
  - 不传groupIndex时为非group场景；weight和yOrigin必须同时传入，且必须同时传入groupIndex。
- weight约束：
  - weight shape为[T]，支持FLOAT16、BFLOAT16和FLOAT。
  - yOrigin shape为[T, H]，数据类型与x一致。
  - 传入weight时才计算gradWeight，gradWeight shape为[T]且数据类型与weight一致。
- 属性约束：
  - clampLimit必须为-1.0或大于0；alpha必须大于0。
  - quantMode仅支持1；dstType仅支持35和36。
  - 不支持interleaved、dim、blockSize等额外参数。
- 输出约束：
  - y1Out/y2Out的数据类型由dstType决定。
  - scale1Out/scale2Out的数据类型为FLOAT8_E8M0。
  - scale2Out的group布局必须与groupIndex的cumsum边界一致。

- 确定性计算：
  - aclnnSwigluGroupQuantBackward默认确定性实现。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include "acl/acl.h"
#include "aclnnop/aclnn_swiglu_group_quant_backward.h"

// aclTensor* gradYTensor、xTensor、weightTensor、yOriginTensor、groupIndexTensor
// 以及 y1Tensor、scale1Tensor、y2Tensor、scale2Tensor、gradWeightTensor
// 需要按上述 shape/dtype 在Device侧创建；不使用的可选Tensor传nullptr。

uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;

auto ret = aclnnSwigluGroupQuantBackwardGetWorkspaceSize(
    gradYTensor, xTensor, weightTensor, yOriginTensor, groupIndexTensor,
    7.0, 1.702, 0.0, 1, 36,
    y1Tensor, scale1Tensor, y2Tensor, scale2Tensor, gradWeightTensor,
    &workspaceSize, &executor);

// 根据workspaceSize申请Device内存workspace，然后执行：
ret = aclnnSwigluGroupQuantBackward(workspace, workspaceSize, executor, stream);
```
