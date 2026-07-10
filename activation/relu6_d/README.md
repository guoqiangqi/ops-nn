# Relu6D

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |

## 功能说明

- 算子功能：带缩放系数的Relu6激活函数（Relu6D），按元素对输入张量先做下截断（负值置0）、再做上截断（限制到`6*scale`），输出值域为`[0, 6*scale]`。当`scale = 1.0`（默认）时等价于标准Relu6。适用于轻量级网络激活层，限制激活值范围、提升低精度量化数值稳定性。
- 计算公式：

$$
Relu6D(x) = \min(\max(x, 0), 6 \cdot scale)
$$

等价于分段函数：

$$
Relu6D(x) =
\begin{cases}
0, & x \le 0 \\
x, & 0 < x < 6 \cdot scale \\
6 \cdot scale, & x \ge 6 \cdot scale
\end{cases}
$$

其中：

- x: 输入张量
- scale: 阈值缩放系数，上界阈值 = 6*scale，默认1.0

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
    <td>x</td>
    <td>输入</td>
    <td>公式中的'x'，表示Relu6D激活函数的输入张量。</td>
    <td>FLOAT16、FLOAT32、INT32、DT_BF16</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>scale</td>
    <td>属性</td>
    <td>公式中的'scale'，阈值缩放系数，上界阈值 = 6*scale，默认值1.0（对应标准Relu6）。</td>
    <td>FLOAT</td>
    <td>-</td>
    </tr>
    <tr>
    <td>y</td>
    <td>输出</td>
    <td>表示x经Relu6D计算得到的输出张量，shape和dtype与输入x一致。</td>
    <td>FLOAT16、FLOAT32、INT32、DT_BF16</td>
    <td>ND</td>
    </tr>
</tbody></table>

## 约束说明

- 输入x和输出y的shape必须相同。
- 最高支持8维张量。
- scale约束：上界阈值为`6*scale`；`scale = 0`时上界为0，输出恒为0；`scale < 0`时上界`6*scale < 0`，输出恒等于`6*scale`（均为数学上合法的边界语义）。int32下阈值按`static_cast<int32_t>(6*scale)`截断向零。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式(GE IR)  | [test_geir_relu6_d.cpp](examples/test_geir_relu6_d.cpp) | 通过GE IR图模式方式调用Relu6D算子。 |
