# InplaceApplyAddSign

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term>| × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

InplaceApplyAddSign是TensorFlow `ResourceApplyAddSign`在Ascend上的等价实现，属于训练优化器算子族。以AddSign算法对可训练变量var与一阶动量m进行原地（in-place）更新，每个训练step根据当前梯度grad计算符号一致性自适应步长并更新var与m，更新后的值原地写回。适用于CV、NLP、推荐系统、生成模型等使用AddSign优化器的训练场景。

计算公式：

$$
m_{out} = beta \times m + (1 - beta) \times grad
$$

$$
var_{out} = var - lr \times (alpha + sign\_decay \times sign(grad) \times sign(m_{out})) \times grad
$$

其中`sign(x)`：x>0返回+1，x<0返回-1，x==0返回0，NaN返回0。var与m原地写回，lr、alpha、sign_decay、beta为单元素标量张量（元素总数为1），按numpy广播规则参与计算。

FP16/BF16输入在内部提升至FP32计算后，以IEEE 754 round-to-nearest-even（CAST_RINT）舍回原类型写回。

## 参数说明

<table style="table-layout: fixed; width: 1576px">
<colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 200px">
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
</tr>
</thead>
<tbody>
<tr>
<td>var</td>
<td>输入</td>
<td>待更新的可训练变量，对应公式中var，原地写回更新后的值。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>m</td>
<td>输入</td>
<td>一阶动量缓冲区，对应公式中m，原地写回更新后的值。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>lr</td>
<td>输入</td>
<td>学习率，对应公式中lr，单元素标量张量（元素总数为1）。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>alpha</td>
<td>输入</td>
<td>步长增量基准值，对应公式中alpha，单元素标量张量（元素总数为1）。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>sign_decay</td>
<td>输入</td>
<td>sign一致性的衰减权重，对应公式中sign_decay，单元素标量张量（元素总数为1）。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>beta</td>
<td>输入</td>
<td>动量衰减系数，对应公式中beta，单元素标量张量（元素总数为1）。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>grad</td>
<td>输入</td>
<td>当前step梯度，对应公式中grad。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>var</td>
<td>输出</td>
<td>更新后的可训练变量，对应公式中var_out，与输入var同shape同dtype，原地写回。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>m</td>
<td>输出</td>
<td>更新后的一阶动量缓冲区，对应公式中m_out，与输入m同shape同dtype，原地写回。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>use_locking</td>
<td>可选属性</td>
<td>是否对var与m的更新加锁，默认false，Ascend单算子执行模式下true与false行为一致。</td>
<td>BOOL</td>
<td>-</td>
</tr>
</tbody>
</table>

## 约束说明

- use_locking属性仅用于接口对齐TensorFlow。
- var、m、grad三个张量输入必须具有相同的shape与数据类型；lr、alpha、sign_decay、beta四个标量输入的数据类型必须与var一致。
- lr、alpha、sign_decay、beta必须为单元素标量张量（元素总数为1）：接受rank=0标量与任意元素总数为1的形态（如(1,)、(1,1)等），元素总数不为1时拒绝。
- 张量输入的维度范围为0-8。
- var、m、grad的元素总数上限为4294966783（UINT32_MAX-512），超出时拒绝执行。
- var、m、grad支持元素总数为0的空张量输入：算子直接成功返回。
- 动态Shape与动态Rank输入的shape/rank约束在运行时按实际输入校验。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|----------|----------|------|
| 图模式调用 | [test_geir_inplace_apply_add_sign](./examples/arch35/test_geir_inplace_apply_add_sign.cpp) | 通过[算子IR](./op_graph/inplace_apply_add_sign_proto.h)构图方式调用InplaceApplyAddSign算子，覆盖静态Shape场景。 |
