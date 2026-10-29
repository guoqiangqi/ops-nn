# SoftMarginLoss

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     √    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：计算输入self和目标target的二分类逻辑损失函数。
- 计算公式:

当`reduction`为'none'时：

$$
\text{out}(self,target)=L=log(1+\exp(-target[i]*self[i]))
$$

如果`reduction`为`mean`或`sum`时，

$$
\text{out}(self,target)=\begin{cases}
mean(L), & \text{if reduction} = \text{'mean'}\\
sum(L), & \text{if reduction} = \text{'sum'}
\end{cases}
$$

- 其中：
- self: 输入张量。
- target: 真实标签，二分类约定取值为 +1（正类）或 -1（负类）。

## 参数说明

<table style="table-layout: auto; width: 100%">
<thead>
    <tr>
    <th style="white-space: nowrap">参数名</th>
    <th style="white-space: nowrap">输入/输出/属性</th>
    <th style="white-space: nowrap">描述</th>
    <th style="white-space: nowrap">数据类型</th>
    <th style="white-space: nowrap">数据格式</th>
    </tr>
</thead>
<tbody>
    <tr>
    <td>input_x（self）</td>
    <td>输入</td>
    <td>公式中的'self'，表示输入张量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT32</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input_y（target）</td>
    <td>输入</td>
    <td>公式中的'target'，表示真实标签。</td>
    <td>BFLOAT16、FLOAT16、FLOAT32</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>output_z（loss）</td>
    <td>输出</td>
    <td>表示self与target经soft_margin_loss计算得到的损失值输出。</td>
    <td>FLOAT16、BFLOAT16、FLOAT32</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>reduction</td>
    <td>属性（可选）</td>
    <td>表示对逐元素损失值进行均值/求和/无归约的归约参数，支持'none'、'mean'、'sum'，省略时默认为'mean'。</td>
    <td>STRING</td>
    <td>-</td>
    </tr>

</tbody></table>

## 约束说明

- 数值边界（算子在float32精度下计算，FLOAT16/BFLOAT16输入同样适用）：
  - 溢出：当逐元素满足 $-target \times self > \ln(FLT\_MAX) \approx 88.72$ 时，$\exp(-target \times self)$ 溢出为+inf，输出 $log(1+inf)=inf$；`reduction`为'mean'或'sum'时，任一元素为inf会使标量输出为inf。典型场景为预测方向严重错误（如target=1且self取较大的负值）。
  - 下溢：当逐元素满足 $target \times self > \ln(2^{24}) \approx 16.64$ 时，$\exp(-target \times self) < 2^{-24}$，$1+\exp(-target \times self)$ 舍入为1，输出为0。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_soft_margin_loss.cpp](examples/test_aclnn_soft_margin_loss.cpp) | 通过[aclnnSoftMarginLoss](docs/aclnnSoftMarginLoss.md)接口方式调用SoftMarginLoss算子。 |
| GE图模式接口 | [soft_margin_loss_proto.h](op_graph/soft_margin_loss_proto.h) | 通过IR原型`REG_OP(SoftMarginLoss)`在GE图模式下注册与调用：输入`input_x`、`input_y`，属性`reduction`（默认`mean`），输出`output_z`。 |
