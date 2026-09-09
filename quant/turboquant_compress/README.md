# TurboquantCompress

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| <term>Ascend 950PR/Ascend 950DT</term> | × |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

把MLA（Multi-head Latent Attention）的KV latent按token压缩为TurboQuant 4bit slot，减少KV cache存储占用。模式0保留原始范数，模式1存储码本范数修正后的scale。

对每个token计算范数并归一化，使用16个升序码本中心的15个相邻中点边界得到4bit索引，再将相邻两个索引打包为一个字节。

$$
norm_i = \sqrt{\sum_{d=0}^{511} latent_{i,d}^{2} + \epsilon}, \qquad
u_{i,d} = latent_{i,d} \times \frac{1}{norm_i}, \qquad \epsilon = 10^{-16}
$$

$$
nibble_{i,d} = \sum_{b=0}^{14}\left[u_{i,d} \ge \frac{centroids_b + centroids_{b+1}}{2}\right]
$$

$$
slot_{i,k} = nibble_{i,2k}\;|\;(nibble_{i,2k+1} \ll 4), \qquad 0 \le k < 256
$$

$$
scale_i = \begin{cases}
norm_i, & output\_mode = 0, \\
\displaystyle\frac{norm_i}{\sqrt{\sum_{d=0}^{511} centroids_{nibble_{i,d}}^{2} + \epsilon}}, & output\_mode = 1.
\end{cases}
$$

其中，`i`为token索引，`d`为latent维度索引，`b`为码本边界索引，`k`为输出字节索引，方括号表示条件成立时取1、否则取0。平方和、归一化和scale修正使用FLOAT32计算，scale最终转换为FLOAT16存储。

| 输出模式 | 每个slot的字节数 | 字节布局 |
| --- | --- | --- |
| 0 | 320 | `[0, 256)`存放索引，低4bit对应偶数维；`[256, 258)`存放小端FLOAT16 scale；`[258, 320)`填0。 |
| 1 | 258 | `[0, 256)`存放同样的索引；`[256, 258)`存放小端FLOAT16修正scale，无填充。 |

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| latent | 输入 | 待压缩的KV latent，对应公式中的`latent`。shape为`[numTokens, 512]`，`numTokens`可为0。 | FLOAT32 | ND |
| centroids | 输入 | 4bit码本，对应公式中的`centroids`。共16个元素，按展平顺序升序排列，推荐shape为`[16]`。 | FLOAT32 | ND |
| slot | 输出 | 压缩结果，对应公式中的`slot`。模式0的shape为`[numTokens, 320]`，模式1为`[numTokens, 258]`，字节布局见功能说明。 | UINT8 | ND |
| output_mode | 可选属性 | 输出模式，对应公式中的`output_mode`。取值为0或1，默认值为0。 | INT64 | - |

## 约束说明

- 用于MLA推理的KV latent压缩。调用方负责signed Hadamard量化基旋转和码本生成，输入应为旋转后且未归一化的latent；算子不执行旋转。正交变换在实数运算下保持L2范数，浮点旋转、归约和归一化仍会产生舍入误差。
- 码本按展平顺序升序排列，算子不执行排序，也不校验码本数值和有序性。调用方应提供有限码本，并保证中点及平方和计算不会溢出；码本拟合的目标分布由调用方决定。
- 有限正常值按相邻中点边界选择最近码本中心，恰好落在中点时取较大索引；超出首末中心范围时取边界索引。浮点计算在边界附近可能影响索引选择。
- 读取方必须使用相同码本、量化基和输出布局；模式1的scale包含码本向量范数修正，不能按模式0的范数语义解码。
- FLOAT16 scale采用最近偶数舍入，最大有限值为65504。接近上界的值可能先舍入为65504，发生转换溢出时存为正无穷，无法恢复原幅值；模式1应检查修正后的scale。有限latent的FLOAT32平方和也可能溢出，不能仅凭输入有限保证输出有限。
- 非有限latent不作特殊修复。在有限且计算不溢出的码本前提下，含NaN的token得到全0索引和NaN scale；含正负无穷且不含NaN的token中，无穷所在维度索引为0，其余有限维度的索引等于满足`0 >= (centroids[b] + centroids[b+1]) / 2`的边界数，scale为正无穷。该边界数取决于码本，不固定为8。
- FLOAT32归约顺序可能与CPU参考实现不同，scale在FLOAT16舍入中点附近可能相差1ULP。跨后端按位一致性需单独验证，不能由同一设备上的重复运行一致性推断。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| aclnn API | [test_aclnn_turboquant_compress](examples/test_aclnn_turboquant_compress.cpp) | 通过[aclnnTurboquantCompress](docs/aclnnTurboquantCompress.md)两段式接口调用。 |
| PyTorch API | [调用示例](../../torch_extension/cann_ops_nn/docs/zh/turboquant_compress.md#调用示例) | 通过[turboquant_compress](../../torch_extension/cann_ops_nn/docs/zh/turboquant_compress.md)接口调用。 |
| GE图模式 | [graph_convert_turboquant_compress](torch_extension/graph_convert_turboquant_compress.py) | 通过[算子IR](op_graph/turboquant_compress_proto.h)构图调用。 |

## 参考资源

- [TurboQuantCompressLatent](../../experimental/quant/turbo_quant_compress_latent/README.md)：实现来源。原experimental算子保留，新算子使用独立注册名、Kernel入口及ACLNN/PyTorch接口。
- [测试指南](tests/test_guide.md)：编译、验证步骤及当前测试结果。原experimental算子的历史性能数据不作为新接口的实测结果。

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| --- | --- | --- | --- | --- |
| chen-weipeng12 | 个人开发者 | TurboQuantCompressLatent | 2026/08/04 | 原实验算子的AscendC实现及开源仓适配。 |
| chen-weipeng12 | 个人开发者 | TurboquantCompress | 2026/09/08 | 基于实验算子新增正式目录算子，接入独立接口与测试。 |
