# aclnnApplyFtrl

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | √ |
| <term>Atlas 训练系列产品</term> | √ |

> 本次 RegBase 重写聚焦 <term>Ascend 950PR/Ascend 950DT</term>（arch35 / DAV_3510），其余产品沿用既有实现与支持声明。

## 功能说明

- 接口功能：根据Ftrl-proximal（Follow The Regularized Leader）方案原地更新优化器变量var，同时原地更新梯度累积项accum与校正项linear。用于FTRL优化器的参数更新，与TensorFlow的ApplyFtrl算子兼容。

- 计算公式：

  记accum_new为更新后的累积项，quadratic为二次项中间量，sign为符号函数。

  $$
  accum\_new = accum + grad \times grad
  $$

  $$
  linear = linear + grad - \frac{accum\_new^{-lr\_power} - accum^{-lr\_power}}{lr} \times var
  $$

  $$
  quadratic = \frac{accum\_new^{-lr\_power}}{lr} + 2 \times l2
  $$

  当 $|linear| > l1$ 时：

  $$
  var = \frac{sign(linear) \times l1 - linear}{quadratic}
  $$

  否则：

  $$
  var = 0.0
  $$

  $$
  accum = accum\_new
  $$

  其中var为待更新参数，accum为梯度平方累积项，linear为FTRL校正项，grad为梯度，lr为学习率，l1为L1正则化系数，l2为L2正则化系数，lr_power为学习率幂次。var、accum、linear均为原地更新。

## 函数原型

每个算子分为两段式接口，必须先调用"aclnnApplyFtrlGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnApplyFtrl"接口执行计算。

```cpp
aclnnStatus aclnnApplyFtrlGetWorkspaceSize(
  aclTensor        *varRef,
  aclTensor        *accumRef,
  aclTensor        *linearRef,
  const aclTensor  *grad,
  const aclTensor  *lr,
  const aclTensor  *l1,
  const aclTensor  *l2,
  const aclTensor  *lrPower,
  bool              useLocking,
  uint64_t         *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnApplyFtrl(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnApplyFtrlGetWorkspaceSize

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
      <td>varRef（aclTensor*）</td>
      <td>输入/输出</td>
      <td>待更新的参数张量，对应公式中var，原地更新。</td>
      <td><ul><li>不支持空Tensor。</li><li>数据类型、shape需要与accumRef、linearRef、grad一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>0-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>accumRef（aclTensor*）</td>
      <td>输入/输出</td>
      <td>梯度累积值，对应公式中accum，原地更新为accum_new。</td>
      <td><ul><li>不支持空Tensor。</li><li>数据类型、shape需要与varRef一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>0-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>linearRef（aclTensor*）</td>
      <td>输入/输出</td>
      <td>FTRL校正项，对应公式中linear，原地更新。</td>
      <td><ul><li>不支持空Tensor。</li><li>数据类型、shape需要与varRef一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>0-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>grad（aclTensor*）</td>
      <td>输入</td>
      <td>梯度张量，对应公式中grad。</td>
      <td><ul><li>不支持空Tensor。</li><li>数据类型、shape需要与varRef一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>0-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>lr（aclTensor*）</td>
      <td>输入</td>
      <td>学习率，对应公式中lr。</td>
      <td><ul><li>不支持空Tensor。</li><li>为标量，shape需要为0D或shape size为1。</li><li>数据类型需要与varRef一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>0-1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>l1（aclTensor*）</td>
      <td>输入</td>
      <td>L1正则化系数，对应公式中l1。</td>
      <td><ul><li>不支持空Tensor。</li><li>为标量，shape需要为0D或shape size为1。</li><li>数据类型需要与varRef一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>0-1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>l2（aclTensor*）</td>
      <td>输入</td>
      <td>L2正则化系数，对应公式中l2。</td>
      <td><ul><li>不支持空Tensor。</li><li>为标量，shape需要为0D或shape size为1。</li><li>数据类型需要与varRef一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>0-1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>lrPower（aclTensor*）</td>
      <td>输入</td>
      <td>学习率幂次，对应公式中lr_power。</td>
      <td><ul><li>不支持空Tensor。</li><li>为标量，shape需要为0D或shape size为1。</li><li>数据类型需要与varRef一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>0-1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>useLocking（bool）</td>
      <td>输入</td>
      <td>是否使用锁机制保护更新操作，对应属性use_locking。</td>
      <td>仅支持传入false。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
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
      <td>varRef、accumRef、linearRef、grad、lr、l1、l2、lrPower存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>输入的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>各输入的数据类型与varRef不一致。</td>
    </tr>
    <tr>
      <td>accumRef、linearRef、grad的shape与varRef不一致。</td>
    </tr>
    <tr>
      <td>lr、l1、l2、lrPower不是0D或shape size为1的标量。</td>
    </tr>
  </tbody></table>

## aclnnApplyFtrl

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
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnApplyFtrlGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性说明：aclnnApplyFtrl默认确定性实现。
- var、accum、linear为原地更新，varRef、accumRef、linearRef同时作为输入与输出，计算结束后其内存中的值被更新。
- var、accum、linear、grad四个张量的shape与数据类型必须完全一致。
- lr、l1、l2、lr_power四个标量必须为0D或shape size为1，且数据类型与var一致。
- useLocking仅支持传入false，传入true时行为未定义。
- 当lr为0，或accum为0且lr_power为负时，计算过程会出现除零或负底数幂运算，结果可能为Inf/NaN，属退化输入，行为与原始实现一致。

## 调用示例

> 说明：本算子采用 Route-B 落地（不暴露 aclnn / op_api / torch_npu 可执行入口，也不生成独立的 aclnn 单算子调用示例）。本文档保留 aclnn 语义契约（三路原地更新、FTRL-proximal 计算、Power 分解、标量约束）作为接口层规格描述；实际调用与验证通过以下两条路线进行：

- **图模式调用**：通过[算子 IR](../op_graph/apply_ftrl_proto.h) 构图，参见 [test_geir_apply_ftrl](../examples/test_geir_apply_ftrl.cpp)。
- **Kernel 直调**：直接 `#include` 生产 RegBase kernel（反映 DB+3vf 实现），在 NPU 上验证三路原地回写精度，参见 [kernel_direct_apply_ftrl](../examples/kernel_direct_apply_ftrl/)，可执行 `examples/kernel_direct_apply_ftrl/run.sh` 复现。

编译与运行环境准备请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。
