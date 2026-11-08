# FusedBiasLeakyRelu

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     √    |
|  <term>Atlas推理系列产品</term>    |     √    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 接口功能：对输入张量x加上偏置bias后，应用带缩放因子的LeakyReLU激活函数。
- 计算公式：

  $$
  FusedBiasLeakyRelu(x, bias) =
  \begin{cases}
  (x + bias) \ast scale, \quad x + bias \geq 0\\
  (x + bias) \ast negative\_slope \ast scale, \quad x + bias < 0
  \end{cases}
  $$

## 参数说明

<table style="table-layout: fixed; width: 1300px"><colgroup>
<col style="width: 160px">
<col style="width: 160px">
<col style="width: 520px">
<col style="width: 260px">
<col style="width: 200px">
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
    <td>表示FusedBiasLeakyRelu的输入数据张量，即公式中的x。支持空Tensor。非连续Tensor输入由框架自动转换为连续Tensor后执行。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
    <tr>
    <td>bias</td>
    <td>输入</td>
    <td>表示偏置张量，即公式中的bias。shape与x在左补前导1维对齐后逐维相同，不支持广播。非连续Tensor输入由框架自动转换为连续Tensor后执行。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>y</td>
    <td>输出</td>
    <td>表示FusedBiasLeakyRelu的输出张量，即公式中的y。shape和数据类型与x相同。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
    <tr>
    <td>negative_slope</td>
    <td>可选属性</td>
    <td>LeakyReLU负半轴斜率系数，即公式中的negative_slope。float类型可选属性，默认值0.2，取值范围为float32可表示的任意值（含非有限值）。</td>
    <td>FLOAT</td>
    <td>-</td>
  </tr>
    <tr>
    <td>scale</td>
    <td>可选属性</td>
    <td>缩放因子，即公式中的scale。float类型可选属性，默认值1.414213562373（即√2），取值范围为float32可表示的任意值（含非有限值）。</td>
    <td>FLOAT</td>
    <td>-</td>
  </tr>
</tbody>
</table>

## 约束说明

- x、bias、y三者的数据类型（dtype）必须一致，仅支持FLOAT16和FLOAT（Tiling侧对x、bias、y的dtype做白名单及一致性校验）。
- x和bias的shape须满足参数说明中bias行的对齐关系，不支持广播（如x=[4,5]与bias=[1,4,5]可执行），Tiling侧做shape一致性校验。
- negative_slope和scale为float类型可选属性，未设置时Tiling侧按默认值下发。
- negative_slope和scale不做取值拒绝校验。当negative_slope为±Inf且x+bias=0时，输出按计算公式y=(x+bias)×scale计算（scale为有限值时输出为0）。
- 张量最高支持8维，支持rank 0（标量）输入（Tiling侧做维数校验，标量按单元素处理）。
- 支持空Tensor（元素数为0，Tiling侧直接返回，Kernel以1个空跑核启动后立即返回，不发生任何计算）。
- 输入为FLOAT16时，算子内部转换为FLOAT32计算，结果存回FLOAT16时采用远离零方向的四舍五入（round half away from zero，数值恰为两个相邻可表示值的中点时向远离零一侧舍入）；输入与输出支持IEEE 754次正规数（subnormal）。
- 张量元素总数（各维度乘积）须在int64可表示范围内，超出时算子在Tiling侧拒绝执行。

## 错误码说明

算子对上述约束进行校验，校验失败时拒绝执行并上报以下错误码：

| 错误码 | 触发条件 |
| --- | --- |
| EZ0019 | x、bias或y的数据类型不在支持列表（FLOAT16、FLOAT）内（Tiling侧校验；x与bias亦在图编译推理阶段校验）。 |
| EZ0012 | x或bias的维数超过8维上限（Tiling侧及图编译推理阶段校验）。 |
| EZ0010 | bias的shape与x左补前导1维对齐后不一致，或y的shape与x不一致（Tiling侧校验及图编译推理阶段InferShape校验）。 |
| EZ0021 | bias或y的数据类型与x不一致（Tiling侧校验及图编译推理阶段InferDataType校验）。 |
| EZ0015 | 张量元素总数超出int64表示范围（Tiling侧校验）。 |

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| 图模式(GEIR)调用 | [test_geir_fused_bias_leaky_relu](./examples/arch35/test_geir_fused_bias_leaky_relu.cpp) | 通过[算子IR](./op_graph/fused_bias_leaky_relu_proto.h)以GE IR图模式（REG_OP注册）调用FusedBiasLeakyRelu算子。 |
| 图模式(GEIR)动态shape调用 | [test_geir_fused_bias_leaky_relu_dynamic](./examples/arch35/test_geir_fused_bias_leaky_relu_dynamic.cpp) | 通过[算子IR](./op_graph/fused_bias_leaky_relu_proto.h)以GE IR图模式（REG_OP注册）调用FusedBiasLeakyRelu算子，覆盖-1未知维与-2未知rank两类动态场景。 |

样例编译运行：在仓库根目录执行`bash build.sh --run_example fused_bias_leaky_relu graph --soc=ascend950`。`--soc`须指定为本算子支持的芯片版本（如ascend950）：本算子样例位于`examples/arch35/`目录，未指定`--soc`时按默认芯片ascend910b收集样例，本算子样例将不被收集而报错退出。
