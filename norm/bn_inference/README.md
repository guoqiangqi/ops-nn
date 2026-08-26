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

- 算子功能：输出`y`的shape、数据类型和数据格式均与`x`一致。`mode`用于选择完整BN语义或预折叠语义。
- `mode`为非0整数（默认值为1）时，执行canndev中`BnHost + BNInferenceD`融合链的完整推理态批归一化语义。保留所有非0取值的历史行为，是为了兼容canndev中此前未解释`mode`具体数值的调用。

  兼容性说明：canndev当前实现忽略`mode`数值，因此在canndev上显式传`mode=0`仍执行完整BN。Ascend 950为`mode=0`赋予预折叠语义是有意扩展，不是canndev已有语义的原样迁移。原始统计量调用应使用默认`mode=1`或任意非0值；显式使用`mode=0`且期待完整BN的canndev调用不能不改参数直接迁移到Ascend 950。该扩展不改变REG_OP定义。
- 在上述完整BN模式下，`scale`和`offset`均缺失（4输入）时，计算公式为：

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

- 在完整BN模式下，`scale`和`offset`均存在（6输入）时，`momentum`的数值不参与计算，计算公式为：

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

- 在完整BN模式下，仅有`scale`或仅有`offset`的5输入组合是Ascend 950支持扩展。此时按标准推理态BatchNorm计算，缺失的`scale`按1、缺失的`offset`按0，`momentum`数值不参与计算。canndev的既有`HostBNFusionPass`只生成4输入或6输入链。

- `mode=0`时，`mean`和`variance`分别解释为Host已计算好的预折叠系数`alpha`和`beta`，`momentum`、`epsilon`和`use_global_stats`不参与数值计算：

  $$
  base_i = (x_i + mean_c) * variance_c
  $$

  - `scale/offset`均缺失：$y_i = base_i$。
  - 仅`scale`存在：$y_i = base_i * scale_c$。
  - `scale/offset`均存在：$y_i = base_i * scale_c + offset_c$。
  - 仅`offset`存在：接口明确报错。该组合在canndev`BNInferenceD`中也没有有效计算分支。

- `mode=0`复用公共`BNInference`的REG_OP和输入顺序，用于提供预折叠数值语义；它不等于注册了`BNInferenceD`算子。已有图中的`BNInferenceD`节点仍不能直接绑定本kernel，因为两者的算子类型、REG_OP和ABI不同。
- 完整BN的4输入和6输入链先按`mean/variance`的数据类型量化隐藏的`alpha/beta`，再严格执行`Add(x, alpha) -> Mul(beta)`；低精度`x`的Add结果按`x`的数据类型舍入后再做Mul。完整BN的5输入扩展使用FLOAT32中间计算。预折叠模式在可选仿射前保留`base`的`x.dtype`Tensor边界。算子不做非契约性的有限值替换，NaN和Inf按各步骤的IEEE规则传播。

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
      <td>shape为[C]，其中C与x的逻辑通道数相同。mode非0时表示逐通道均值；mode=0时表示预折叠系数alpha。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>variance</td>
      <td>输入</td>
      <td>shape为[C]，其中C与x的逻辑通道数相同。mode非0时表示逐通道方差；mode=0时表示预折叠系数beta。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>momentum</td>
      <td>输入</td>
      <td>shape支持rank=0（shape为[]）、[1]或[C]。非空x在mode非0的4输入链中只读取展平后的首元素并据此计算factor，因此该路径的momentum必须至少有1个元素；[C]的其余元素不参与计算。其他完整BN路径、mode=0及空Tensor路径均不读取其数值；C=0的空Tensor允许momentum为[0]。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>可选输入</td>
      <td>逐通道缩放参数，存在时shape为[C]。mode非0时参与完整BN路径；mode=0时在预折叠base之后执行额外逐通道Mul。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>offset</td>
      <td>可选输入</td>
      <td>逐通道偏移参数，存在时shape为[C]。mode非0时参与完整BN路径；mode=0时必须与scale同时存在，并在额外Mul后执行Add。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>可选属性</td>
      <td>mode非0时直接加到variance上的数值，默认值为1e-5；mode=0时不参与计算。</td>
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
      <td>默认值为1。mode=0选择预折叠语义；任意非0整数选择完整BN语义。</td>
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
- `mode=0`时不支持仅有`offset`而没有`scale`；该约束在空Tensor路径上也会校验。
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
