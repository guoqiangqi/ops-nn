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

- 算子功能：执行canndev中`BnHost + BNInferenceD`融合链的推理态批归一化语义。输出`y`的shape、数据类型和数据格式均与`x`一致。
- 本实现不支持直接调用`BNInferenceD`，`BNInference`也不能自动兼容该调用。`BnHost + BNInferenceD`融合链由`BNInference`的原始统计量接口生成，而独立`BNInferenceD`接收预折叠系数；两者的`REG_OP`、ABI和输入语义不同。
- `scale`和`offset`均缺失（4输入）时，计算公式为：

  $$
  factor = momentum_0 == 0 ? 0 : 1 / momentum_0
  $$

  $$
  alpha_c = -factor * mean_c
  $$

  $$
  beta_c = 1 / \sqrt{factor * variance_c + epsilon}
  $$

  $$
  y_i = (x_i + alpha_c) * beta_c
  $$

- `scale`和`offset`均存在（6输入）时，`momentum`的数值不参与计算，计算公式为：

  $$
  s_c = \sqrt{variance_c + epsilon},\quad inv\_s_c = 1 / s_c
  $$

  $$
  beta_c = scale_c * inv\_s_c
  $$

  $$
  alpha_c = (offset_c / scale_c) * s_c - mean_c
  $$

  $$
  y_i = (x_i + alpha_c) * beta_c
  $$

  上述折叠顺序是可观察语义；在`scale=0`、根号输入为Inf等特殊值场景，不能改写为代数上仅在普通有限值域等价的标准BatchNorm展开式。

- 仅有`scale`或仅有`offset`的5输入组合是Ascend 950支持扩展。此时按标准推理态BatchNorm计算，缺失的`scale`按1、缺失的`offset`按0，`momentum`数值不参与计算。canndev的既有`HostBNFusionPass`只生成4输入或6输入链。

- 4输入和6输入链先按`mean/variance`的数据类型量化隐藏的`alpha/beta`，再严格执行`Add(x, alpha) -> Mul(beta)`；低精度`x`的Add结果按`x`的数据类型舍入后再做Mul。5输入扩展使用FLOAT32中间计算。算子不对根号输入做截断或替换，NaN和Inf按各步骤的IEEE规则传播。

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
      <td>待归一化的特征图。NCHW、NHWC支持4D，NCDHW、NDHWC支持5D，ND支持4D或5D。NCHW/NCDHW的逻辑通道轴为第1轴，NHWC/NDHWC为末轴；storage format为ND时，origin format为NCHW/NCDHW取第1轴，为NHWC/NDHWC取末轴，origin format仍为ND时沿用第1轴。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>NCHW、NHWC、NCDHW、NDHWC、ND</td>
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
      <td>shape支持rank=0（shape为[]）、[1]或[C]。4输入链只读取展平后的首元素并据此计算factor；[C]的其余元素不参与计算。6输入链及5输入扩展不读取其数值。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>可选输入</td>
      <td>逐通道缩放参数，存在时shape为[C]。与offset同时存在时进入canndev 6输入折叠链；单独存在时进入Ascend 950标准BatchNorm扩展。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>offset</td>
      <td>可选输入</td>
      <td>逐通道偏移参数，存在时shape为[C]。与scale同时存在时进入canndev 6输入折叠链；单独存在时进入Ascend 950标准BatchNorm扩展。</td>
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
      <td>NCHW、NHWC、NCDHW、NDHWC、ND</td>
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
- 本目录新增的Ascend 950实现中，`x`和`y`仅支持公开格式NCHW、NHWC、NCDHW、NDHWC、ND。storage format为ND时保留公开origin format语义：NCHW/NHWC用于4D，NCDHW/NDHWC用于5D。该说明不改变其他产品已有实现的格式支持范围。
- 支持空Tensor。`x`的任意维可以为0，输出为同shape的空Tensor；Host仍会校验所有输入契约，Kernel不访问任何输入或输出GM。C=0时，逐通道参数的shape须为[0]。
- shape、元素数和地址偏移按64位处理；实际可分配大小仍受运行环境可用内存限制。
- 图执行框架通过`AutoContiguous`将非连续输入转为连续布局；Kernel仅处理转换后的连续布局，输出为连续Tensor。
- 本算子无归约、原子累加或重叠写，相同输入与同一binary下输出确定。
- 本算子不提供aclnn单算子接口，仅支持GE图模式调用。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|:---|:---|:---|
| 图模式调用 | [test_geir_bn_inference](./examples/arch35/test_geir_bn_inference.cpp) | 通过[算子IR](./op_graph/bn_inference_proto.h)构图并调用BNInference算子，可选择NCHW、NHWC、NCDHW、NDHWC或4D/5D ND storage format，并覆盖四种可选输入组合。ND storage下的通道轴遵循公开origin format。 |

## 参考资源

- [BatchNorm](../batch_norm/README.md)
