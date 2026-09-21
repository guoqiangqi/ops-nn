# DynamicAUGRU

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Ascend 950PR/Ascend 950DT | √ |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | × |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | × |
| Atlas 200I/500 A2 推理产品 | × |
| Atlas 推理系列产品 | × |
| Atlas 训练系列产品 | × |

## 功能说明

DynamicAUGRU实现由注意力分数调节更新门的门控循环单元（Attention-based Update Gate GRU），用于处理用户行为等序列数据。算子按时间步更新隐藏状态，返回完整的隐藏状态序列及门控中间结果，支持有效序列长度和逐元素掩码控制。

记`T`为时间步数，`B`为批大小，`I`为输入特征维度，`H`为隐藏状态维度。输入`x`的shape为`[T, B, I]`，七个输出的shape均为`[T, B, H]`。

### 计算公式

时间下标从0开始，$h_{-1}$为`init_h[0]`；未提供初始状态时取零。每个时间步的输入投影和隐藏状态投影为：

$$
G^x_t = x_t W_x + b_x, \qquad G^h_t = h_{t-1} W_h + b_h
$$

其中，$W_x$、$W_h$分别对应`weight_input`、`weight_hidden`，$b_x$、$b_h$分别对应`bias_input`、`bias_hidden`，未提供的偏置按零处理。将投影的最后一维分为更新门、重置门和候选状态三段，下标分别记为$z$、$r$、$n$。`gate_order="zrh"`时存储顺序为$z,r,n$，`gate_order="rzh"`时为$r,z,n$。

$$
\begin{aligned}
z_t &= \sigma(G^x_{t,z} + G^h_{t,z}) \\
r_t &= \sigma(G^x_{t,r} + G^h_{t,r}) \\
n_t &= \tanh(G^x_{t,n} + r_t \odot G^h_{t,n}) \\
\widehat{z}_t &= (1-a_t) \odot z_t \\
\widetilde{h}_t &= n_t + \widehat{z}_t \odot (h_{t-1}-n_t)
\end{aligned}
$$

$\sigma$为Sigmoid函数，$\odot$为逐元素乘法，$a_t$为`weight_att[t]`，沿隐藏维度广播。

### 序列控制

- 未提供`seq_length`时，$h_t = \widetilde{h}_t$。
- `seq_length`为INT32张量`[B]`时，对第$b$个样本，仅当$t < \mathrm{seq\_length}[b]$时使用$\widetilde{h}_{t,b}$，否则保持$h_{t-1,b}$。
- `seq_length`为FLOAT16张量`[T, B, H]`时，将其作为掩码$m_t$，按$h_t = h_{t-1} + m_t \odot (\widetilde{h}_t-h_{t-1})$更新。掩码为0时保留旧状态，为1时使用新状态，其他数值按该公式计算。

`y`和`output_h`均返回$h_t$组成的完整序列。序列控制只作用于隐藏状态及后续递推，其他五个输出仍为当前时间步计算得到的中间结果。

## 参数说明

所有张量使用ND格式。表中的FLOAT表示32位浮点数。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| x | 输入 | 序列特征，对应$x_t$，shape为`[T, B, I]`。 | FLOAT16 | ND |
| weight_input | 输入 | 输入投影权重，对应$W_x$，shape为`[I, 3H]`。 | FLOAT16 | ND |
| weight_hidden | 输入 | 隐藏状态投影权重，对应$W_h$，shape为`[H, 3H]`。 | FLOAT16 | ND |
| weight_att | 输入 | 注意力分数，对应$a_t$，shape为`[T, B]`。 | FLOAT16 | ND |
| bias_input | 可选输入 | 输入偏置，对应$b_x$，shape为`[3H]`，缺省时按零处理。 | FLOAT16、FLOAT | ND |
| bias_hidden | 可选输入 | 隐藏状态偏置，对应$b_h$，shape为`[3H]`，缺省时按零处理。 | FLOAT16、FLOAT | ND |
| seq_length | 可选输入 | INT32类型时为有效长度，shape为`[B]`；FLOAT16类型时为逐元素掩码，shape为`[T, B, H]`；缺省时不进行序列控制。 | INT32、FLOAT16 | ND |
| init_h | 可选输入 | 初始隐藏状态，shape为`[1, B, H]`，缺省时按零处理。 | FLOAT16、FLOAT | ND |
| y | 输出 | 应用序列控制后的隐藏状态$h_t$，shape为`[T, B, H]`。 | FLOAT16、FLOAT | ND |
| output_h | 输出 | 与`y`相同的完整隐藏状态序列，shape为`[T, B, H]`。 | FLOAT16、FLOAT | ND |
| update | 输出 | 更新门$z_t$，shape为`[T, B, H]`。 | FLOAT16、FLOAT | ND |
| update_att | 输出 | 注意力调节后的更新门$\widehat{z}_t$，shape为`[T, B, H]`。 | FLOAT16、FLOAT | ND |
| reset | 输出 | 重置门$r_t$，shape为`[T, B, H]`。 | FLOAT16、FLOAT | ND |
| new | 输出 | 候选隐藏状态$n_t$，shape为`[T, B, H]`。 | FLOAT16、FLOAT | ND |
| hidden_new | 输出 | 候选状态对应的隐藏投影$G^h_{t,n}$，包含隐藏侧偏置，尚未乘以重置门，shape为`[T, B, H]`。 | FLOAT16、FLOAT | ND |
| direction | 可选属性 | 计算方向，默认值为`"UNIDIRECTIONAL"`，仅支持该值。 | STRING | - |
| cell_depth | 可选属性 | 循环单元层数，默认值为`1`，仅支持该值。 | INT | - |
| keep_prob | 可选属性 | 保留概率，默认值为`1.0`，仅支持该值，不执行Dropout。 | FLOAT | - |
| cell_clip | 可选属性 | 状态裁剪参数，默认值为`-1.0`，仅支持该值，不执行裁剪。 | FLOAT | - |
| num_proj | 可选属性 | 投影降维参数，默认值为`0`，仅支持该值，不执行投影降维。 | INT | - |
| time_major | 可选属性 | 是否按时间维优先排列，默认值为`true`，仅支持该值。 | BOOL | - |
| activation | 可选属性 | 候选状态激活函数，默认值为`"tanh"`，仅支持该值。 | STRING | - |
| gate_order | 可选属性 | 权重、偏置的门排列顺序，默认值为`"zrh"`，支持`"zrh"`和`"rzh"`。 | STRING | - |
| reset_after | 可选属性 | 是否在隐藏投影及偏置相加后应用重置门，默认值为`true`，仅支持该值。 | BOOL | - |
| is_training | 可选属性 | 训练模式标记，默认值为`true`，支持`true`和`false`；两种取值均返回七个输出。 | BOOL | - |

## 约束说明

- 仅支持单层、单向、时间维优先的前向计算。
- 运行时`T`、`B`、`I`、`H`均须大于0，不支持空张量。各输入的关联维度须满足参数表中的shape关系。
- `bias_input`、`bias_hidden`和`init_h`中已提供的张量须使用相同数据类型，七个输出与其保持一致。三者均未提供时，输出类型为FLOAT16。
- `seq_length`的数据类型与shape须成对匹配。INT32长度小于等于0时，该样本全程保持初始状态；长度大于等于`T`时，全部时间步有效。
- 支持编译阶段的动态shape和动态rank，运行时须解析为满足约束的具体shape。
- 内部状态递推使用FP32计算，输出按声明的数据类型写回；输出舍入值不反馈到递推。将序列拆成多次调用时，不保证与一次完整调用逐位相同。

## 调用说明

通过图模式调用`DynamicAUGRU`，算子原型见[dynamic_augru_proto.h](op_graph/dynamic_augru_proto.h)。本目录不提供aclnn接口。

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| 图模式 | [静态图样例](examples/arch35/test_geir_dynamic_augru.cpp) | 构造静态shape图，校验七个输出的shape、数据类型和数值。 |
| 图模式 | [动态图样例](examples/arch35/test_geir_dynamic_augru_dynamic.cpp) | 验证动态shape和动态rank图的多组运行时输入。 |

## 编译安装

先按[《环境部署》](../../docs/zh/install/quick_install.md)安装配套的CANN与编译依赖，并加载CANN环境变量。进入仓库根目录，编译Ascend 950算子包：

```bash
# 仅编译DynamicAUGRU算子。
bash build.sh --pkg --soc=ascend950 --ops=dynamic_augru -j16
```

生成的安装包位于`build_out`目录，安装和自定义算子环境变量配置参见[《快速入门》](../../docs/QUICKSTART.md)，完整构建参数参见[《编译执行》](../../docs/zh/install/build.md)。

## 本地验证

在已安装Python、NumPy和PyTorch的环境中，于仓库根目录执行CPU参考实现自测：

```bash
python3 rnn/dynamic_augru/tests/golden/cpu_golden.py
```

成功时进程返回0，测试报告以`OK`结束。CPU参考实现使用FP64，三方GPU参考入口使用FP32。该自测用于验证参考实现，设备侧计算请通过[静态图样例](examples/arch35/test_geir_dynamic_augru.cpp)和[动态图样例](examples/arch35/test_geir_dynamic_augru_dynamic.cpp)验证。

## 贡献指南

代码贡献参见[《贡献指南》](../../CONTRIBUTING.md)，文档贡献参见[《文档贡献指南》](../../docs/CONTRIBUTING_DOCS.md)。

## 许可证

本算子遵循[CANN Open Software License Agreement Version 2.0](../../LICENSE)。
