# InplaceApplyMomentum

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term>| × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

> 说明：InplaceApplyMomentum当前仅在<term>Ascend 950PR&950DT系列产品</term>配置AICore信息库，其余产品暂未适配。

## 功能说明

- 算子功能：根据动量方案更新变量"var"。若设置use_nesterov=True，则使用Nesterov动量。

- 计算公式：

  $$
  accum = accum \times momentum + grad
  $$

  - 若use_nesterov = True：

    $$
    var = var - (grad \times lr + accum \times momentum \times lr)
    $$

  - 若use_nesterov = False：

    $$
    var = var - lr \times accum
    $$

## 参数说明

<table style="table-layout: fixed; width: 1500px"><colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 300px">
<col style="width: 200px">
<col style="width: 170px">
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
    <td>var</td>
    <td>输入</td>
    <td>待更新的参数张量，应来自Variable。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>accum</td>
    <td>输入</td>
    <td>梯度累积值，应来自Variable。shape和dtype必须与var一致。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>lr</td>
    <td>输入</td>
    <td>学习率，标量（0维或元素数为1）。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>grad</td>
    <td>输入</td>
    <td>梯度张量。shape和dtype必须与var一致。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>momentum</td>
    <td>输入</td>
    <td>动量系数，标量（0维或元素数为1）。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>var</td>
    <td>输出</td>
    <td>更新后的参数张量，与输入var共享Device内存。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>accum</td>
    <td>输出</td>
    <td>更新后的梯度累积值，与输入accum共享Device内存。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>use_nesterov</td>
    <td>属性</td>
    <td><ul><li>是否使用Nesterov动量。</li><li>默认值为False。</li></ul></td>
    <td>Bool</td>
    <td>-</td>
  </tr>
  <tr>
    <td>use_locking</td>
    <td>属性</td>
    <td><ul><li>是否使用锁机制保护更新操作。</li><li>默认值为False。</li><li>该属性为兼容TensorFlow接入保留，当前实现不读取该属性，取值不影响计算结果。</li></ul></td>
    <td>Bool</td>
    <td>-</td>
  </tr>
</tbody></table>

## 约束说明

- var、accum、grad必须具有相同的数据类型和形状。
- lr、momentum为标量Tensor（0维或元素数为1），数据类型与var一致。
- 输入Tensor的维度数支持0～8维，超过8维的输入将被拒绝。
- var、accum、grad的元素总数不超过4294967295（2^32-1）。
- var、accum、grad支持空Tensor（元素总数为0）：不执行元素计算，输出shape与输入一致。
- var、accum、grad支持非连续Tensor输入，非连续Tensor输入由框架自动转换为连续Tensor后执行（算子不感知原始stride）。
- lr、momentum支持其数据类型可表示的任意值（含±Inf、NaN）：算子不做数值域校验，特殊值按IEEE 754浮点算术规则传播至其参与计算的全部输出元素。
- FP16/BF16输入的中间计算统一提升至FP32执行，输出前还原至原始数据类型。
- 支持动态Shape构图：输入shape含-1（未知维度标记）或-2（动态rank标记）时，Host形状推导将标记原样透传至输出shape，实际shape约束在执行期以绑定后的真实shape校验。

## 错误行为说明

算子无独立命名错误码，对非法输入一律返回ge::GRAPH_FAILED并以OP_LOGE输出日志（各场景日志特征见下表）。调用方在框架层接到的错误码由GE包装产生、随框架版本而变（设备实测形态：GE图构造必选参数检查E80001、动态编译shape范围检查E80012、Host/Tiling拒绝在执行层表现为通用失败码4294967295），不属于本算子契约。

| 违约场景 | 拒绝阶段 | 日志特征 |
|----------|----------|----------|
| 必选输入缺失 | GE图构造参数检查（E80001）；Host推理判空兜底 | inputShapes[i] is nullptr!；input %s dtype %d not in supported set ...（缺失输入dtype为DT_UNDEFINED） |
| 输入维度数大于8 | Host InferShape / Tiling | input %s rank %zu exceeds max %zu；rank %zu exceeds max %u |
| var、accum、grad形状不一致 | Host InferShape / Tiling | var/accum/grad shape mismatch |
| lr、momentum非标量（元素数不等于1） | Host InferShape / Tiling | %s must be a scalar (element count %ld), got %ld；%s must be a scalar (shape_size=%ld), got %ld |
| dtype不在{FLOAT16, FLOAT, BFLOAT16}内或与var不一致 | Host InferDataType / Tiling | input %s dtype %d not in supported set {DT_FLOAT, DT_FLOAT16, DT_BF16}；input %s dtype %d mismatch with var dtype %d；unsupported dtype %d |
| var、accum、grad元素总数超出[0, 2^32-1] | Tiling | totalElements(%ld) out of range [0, %u] |
| 必选输出var、accum未连接 | Tiling | varOutShape/accumOutShape is nullptr! |

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|----------|----------|------|
| 图模式调用 | [test_geir_inplace_apply_momentum](./examples/arch35/test_geir_inplace_apply_momentum.cpp) | 通过[算子IR](./op_graph/inplace_apply_momentum_proto.h)构图方式调用InplaceApplyMomentum算子。 |
| 图模式调用（动态Shape） | [test_geir_inplace_apply_momentum_dynamic](./examples/arch35/test_geir_inplace_apply_momentum_dynamic.cpp) | 使用动态Shape（`-2`）构图，验证多种实际Shape下的计算正确性。 |
