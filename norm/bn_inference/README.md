# BNInference

## 产品支持情况

| 产品 | 是否支持 |
|:---|:---:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | √ |
| <term>Atlas 推理系列产品</term> | √ |
| <term>Atlas 训练系列产品</term> | √ |

上述表格表示BNInference在完整CANN产品范围内的支持情况。本目录新增的Ascend C实现仅面向Ascend 950PR/Ascend 950DT；下文中的格式和shape范围描述该Ascend 950实现，其他产品沿用CANN已有实现及其支持范围。

## 功能说明

- 算子功能：使用外部给定的逐通道均值和方差，对4D或5D输入执行推理态批归一化，并可分别选择是否执行缩放和偏移。输出`y`的shape、数据类型和数据格式均与`x`一致。
- 计算公式：

  $$
  r_c = variance_c + epsilon
  $$

  $$
  rstd_c = 1 / \sqrt{r_c}
  $$

  $$
  y_i = ((x_i - mean_c) * rstd_c) * gamma_c + beta_c
  $$

  其中，$c$为元素$i$所属的逻辑通道。`scale`存在时$gamma=scale$，缺失时$gamma=1$；`offset`存在时$beta=offset$，缺失时$beta=0$。两个可选输入彼此独立。

- 计算严格按照`Add(variance, epsilon) -> Sqrt -> Div(1, ·) -> Sub(x, mean) -> Mul(rstd) -> Mul(gamma) -> Add(beta)`的顺序执行。即使`scale`或`offset`缺失，也分别保留`Mul(1)`或`Add(0)`步骤。
- 所有数据类型均使用FLOAT32中间计算，最后转换为`x`的数据类型。算子不对`variance + epsilon`做截断或替换，NaN和Inf按各步骤的IEEE规则传播。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 110px">
  <col style="width: 130px">
  <col style="width: 430px">
  <col style="width: 210px">
  <col style="width: 120px">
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
      <td>x</td>
      <td>输入</td>
      <td>待归一化的特征图。NCHW、NHWC支持4D；NCDHW、NDHWC支持5D。逻辑通道轴在NCHW/NCDHW中为第1轴，在NHWC/NDHWC中为末轴。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>NCHW、NHWC、NCDHW、NDHWC</td>
    </tr>
    <tr>
      <td>mean</td>
      <td>输入</td>
      <td>推理使用的逐通道均值，shape为[C]，其中C与x的逻辑通道数相同。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>variance</td>
      <td>输入</td>
      <td>推理使用的逐通道方差，shape为[C]，其中C与x的逻辑通道数相同。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>momentum</td>
      <td>输入</td>
      <td>兼容输入，shape支持0维张量（shape为[]）、[1]或[C]。其数值不参与y的计算。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>可选输入</td>
      <td>逐通道缩放参数，存在时shape为[C]；缺失时按逐通道1参与Mul步骤。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>offset</td>
      <td>可选输入</td>
      <td>逐通道偏移参数，存在时shape为[C]；缺失时按逐通道0参与Add步骤。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>可选属性</td>
      <td>直接加到variance上的数值，默认值为1e-5。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>use_global_stats</td>
      <td>可选属性</td>
      <td>兼容属性，默认值为true；其取值不改变y的计算。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>mode</td>
      <td>可选属性</td>
      <td>兼容属性，默认值为1；其取值不改变y的计算。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>归一化结果，shape、数据类型和数据格式均与x一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>NCHW、NHWC、NCDHW、NDHWC</td>
    </tr>
  </tbody>
</table>

输入数据类型仅支持下表中的组合；`scale`和`offset`存在时使用“仿射参数”列的数据类型，缺失时不要求对应Tensor。

| x | mean/variance | momentum | 仿射参数 | y |
|:---:|:---:|:---:|:---:|:---:|
| FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 |
| FLOAT16 | FLOAT32 | FLOAT32 | FLOAT16 | FLOAT16 |
| BFLOAT16 | FLOAT32 | FLOAT32 | BFLOAT16 | BFLOAT16 |
| FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 |
| FLOAT16 | FLOAT16 | FLOAT32 | FLOAT16 | FLOAT16 |
| BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 |
| BFLOAT16 | BFLOAT16 | FLOAT32 | BFLOAT16 | BFLOAT16 |
| FLOAT16 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT16 |
| BFLOAT16 | FLOAT32 | FLOAT32 | FLOAT32 | BFLOAT16 |
| BFLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | BFLOAT16 |
| FLOAT32 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT32 |

## 约束说明

- `mean`和`variance`的shape必须为[C]；存在的`scale`和`offset`的shape也必须为[C]。
- 本目录新增的Ascend 950实现中，`x`和`y`仅支持NCHW、NHWC、NCDHW、NDHWC，不支持ND、NC1HWC0、NDC1HWC0；该说明不改变其他产品已有实现的格式支持范围。
- 支持空Tensor。`x`的任意维可以为0，输出为同shape的空Tensor；Host仍会校验所有输入契约，Kernel不访问任何输入或输出GM。C=0时，逐通道参数的shape须为[0]。
- shape、元素数和地址偏移按64位处理；实际可分配大小仍受运行环境可用内存限制。
- 图执行框架通过`AutoContiguous`将非连续输入转为连续布局；Kernel仅处理转换后的连续布局，输出为连续Tensor。
- 本算子无归约、原子累加或重叠写，相同输入与同一binary下输出确定。
- 本算子不提供aclnn单算子接口，仅支持GE图模式调用。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|:---|:---|:---|
| 图模式调用 | [test_geir_bn_inference](./examples/arch35/test_geir_bn_inference.cpp) | 通过[算子IR](./op_graph/bn_inference_proto.h)构图并调用BNInference算子，可选择四种公开格式和四种可选输入组合。 |

## 参考资源

- [BatchNorm](../batch_norm/README.md)
