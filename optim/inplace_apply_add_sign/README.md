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

InplaceApplyAddSign是TensorFlow `ResourceApplyAddSign`在Ascend上的等价实现，属于训练优化器算子族。以AddSign算法对可训练变量var与一阶动量m进行更新，每个训练step根据当前梯度grad计算符号一致性自适应步长并更新var与m，更新后的值通过输出var与输出m返回。适用于CV、NLP、推荐系统、生成模型等使用AddSign优化器的训练场景。

计算公式：

$$
m_{out} = beta \times m + (1 - beta) \times grad
$$

$$
var_{out} = var - lr \times (alpha + sign\_decay \times sign(grad) \times sign(m_{out})) \times grad
$$

其中`sign(x)`为符号函数：x>0返回+1，x<0返回-1，x==0返回0；NaN输入返回0，与昇腾设备侧sign实现语义一致。更新后的var与m通过输出返回。lr、alpha、sign_decay、beta为标量输入（shape为()或(1,)），以标量值参与计算。

## 参数说明

<table style="table-layout: fixed; width: 1500px">
<colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 600px">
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
<td>待更新的可训练变量，对应公式中var。非连续Tensor输入由框架自动转换为连续Tensor后执行。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>m</td>
<td>输入</td>
<td>一阶动量缓冲区，对应公式中m。非连续Tensor输入由框架自动转换为连续Tensor后执行。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>lr</td>
<td>输入</td>
<td>学习率，对应公式中lr。标量输入，shape为()或(1,)。非连续Tensor输入由框架自动转换为连续Tensor后执行。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>alpha</td>
<td>输入</td>
<td>步长增量基准值，对应公式中alpha。标量输入，shape为()或(1,)。非连续Tensor输入由框架自动转换为连续Tensor后执行。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>sign_decay</td>
<td>输入</td>
<td>sign一致性的衰减权重，对应公式中sign_decay。标量输入，shape为()或(1,)。非连续Tensor输入由框架自动转换为连续Tensor后执行。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>beta</td>
<td>输入</td>
<td>动量衰减系数，对应公式中beta。标量输入，shape为()或(1,)。非连续Tensor输入由框架自动转换为连续Tensor后执行。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>grad</td>
<td>输入</td>
<td>当前step梯度，对应公式中grad。非连续Tensor输入由框架自动转换为连续Tensor后执行。</td>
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
<tr>
<td>var</td>
<td>输出</td>
<td>更新后的可训练变量，对应公式中var_out，shape及数据类型与输入var一致。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>m</td>
<td>输出</td>
<td>更新后的一阶动量，对应公式中m_out，shape及数据类型与输入m一致。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
</tbody>
</table>

## 约束说明

- use_locking属性在Ascend单算子执行模式下true与false行为一致，仅用于接口对齐TensorFlow。
- var、m、grad三个张量输入必须具有相同的shape与数据类型。
- lr、alpha、sign_decay、beta必须为标量且数据类型与var一致：接受rank=0标量，也接受shape为(1,)的标量张量。
- 张量输入的维度范围为0-8。
- var的总元素数不能超过4294967295（2^32-1），超出时算子拒绝执行。
- var、m、grad支持元素个数为0的空张量输入，此时算子不执行任何更新，直接返回。
- 输入shape支持动态构图：未知维以-1标记、未知秩以(-2,)标记，未知标记在图构建阶段原样传播至输出；绑定具体shape后仍含未解析负值维的输入，算子拒绝执行。
- 更新结果通过输出var与输出m返回；输出可与对应输入绑定同一块Device内存，此形态下等价于原地更新。
- FLOAT16、BFLOAT16输入在算子内部提升至FLOAT32计算，计算结果按IEEE 754舍入到最近偶数（RNE）规则舍回原数据类型。
- 违反上述约束的输入，算子在图构建或编译阶段校验并拒绝执行。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|----------|----------|------|
| 图模式调用 | [test_geir_inplace_apply_add_sign](./examples/arch35/test_geir_inplace_apply_add_sign.cpp) | 通过[算子IR](./op_graph/inplace_apply_add_sign_proto.h)构图方式调用InplaceApplyAddSign算子，覆盖静态Shape场景。 |
