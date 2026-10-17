# LpNormReduceV2

## 产品支持情况

| 产品                                                     | 是否支持 |
| :------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                   |    √     |
| <term>Atlas A3系列产品</term>                             |    ×     |
| <term>Atlas A2系列产品</term>                             |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                    |    ×     |
| <term>Atlas推理系列产品</term>                            |    ×     |
| <term>Atlas训练系列产品</term>                            |    ×     |

## 功能说明

- 算子功能：计算Lp范数的归约段。对输入`x`逐元素取绝对值后，沿属性`axes`指定的轴做归约，归约算子由属性`p`决定。本算子只做归约，不做最后的$\frac{1}{p}$次开方。完整的Lp范数由LpNormReduceV2与匹配的LpNormUpdateV2两个算子串联得到（两者均支持FLOAT16、FLOAT和BFLOAT16）。kernel由本仓PyPTO-Pro DSL编写（`op_kernel/lp_norm_reduce_v2.py`），host侧交付（OpDef/tiling/infershape/aclnn）为标准AscendC工程结构。
- 计算公式：记$a_i = \lvert x_i \rvert$，$S$为规范化后的归约轴集合（`axes`为空表示全轴，负轴按`axis + rank`折算，重复轴去重）。

  当`p`为0时，统计非零元素个数：

  $$
  y = \sum_{i \in S}{[a_i \neq 0]}
  $$

  当`p`为其余有限值（含非整数阶与负阶）时：

  $$
  y = \sum_{i \in S}{a_i^p}
  $$

  当`p`为2147483647.0（表示$+\infty$）时：

  $$
  y = \max\limits_{i \in S}{a_i}
  $$

  当`p`为-2147483648.0（表示$-\infty$）时：

  $$
  y = \min\limits_{i \in S}{a_i}
  $$

## 参数说明

| 参数名  | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| ------- | -------------- | ---- | -------- | -------- |
| x       | 必选输入       | 公式中的`x`，表示待归约张量。rank范围为0到8，支持动态shape与动态rank。 | FLOAT16、FLOAT、BFLOAT16 | ND |
| y       | 必选输出       | 公式中的输出`y`。数据类型与`x`一致，shape由`axes`与`keepdim`决定。 | FLOAT16、FLOAT、BFLOAT16 | ND |
| p       | 可选属性       | 公式中的`p`，表示范数的阶。默认值为2.0。2147483647.0表示正无穷，-2147483648.0表示负无穷（Float属性无法稳定携带±inf，全链路按家族约定编码下发）；其余取值支持非整数阶与负阶（`x=0`且`p<0`时对应项为$+\infty$，与canndev行为对齐）。 | FLOAT | - |
| axes    | 可选属性       | 公式中的归约轴集合$S$。默认值为{}。空列表表示对所有轴归约；取值范围为[-rank(`x`), rank(`x`))，支持负轴与重复轴（按首次出现去重）；**rank≤8内支持任意轴集合，含非连续axes（如{0,2}）**。 | LISTINT | - |
| keepdim | 可选属性       | 决定输出张量是否保留归约轴。为true时归约轴保留为长度1；为false时删除归约轴，全轴归约时输出为0维标量。默认值为false。 | BOOL | - |
| epsilon | 可选属性       | 为与LpNormUpdateV2家族接口签名保持一致而保留的属性，在本算子的归约段不参与计算，由后续LpNormUpdateV2消费。默认值为1e-12。 | FLOAT | - |

### 产品差异说明

| 产品 | 实现与数据类型 | shape/rank能力及限制 |
| ---- | -------------- | -------------------- |
| <term>Ascend 950PR&950DT系列产品</term> | 使用本仓PyPTO-Pro kernel（`op_kernel/lp_norm_reduce_v2.py`，AscendC工程方式接入）实现；支持FLOAT16、FLOAT、BFLOAT16和ND格式。 | 支持静态shape、动态shape和动态rank，rank范围为0到8；axes在rank≤8内支持任意轴集合（含非连续axes，详见约束说明）；`p`为FLOAT，支持非整数阶与负阶。 |
| <term>Atlas A3系列产品</term><br><term>Atlas A2系列产品</term><br><term>Atlas 200I/500 A2推理产品</term><br><term>Atlas推理系列产品</term><br><term>Atlas训练系列产品</term> | 不支持。 | 不支持。 |

## 约束说明

以下输入边界描述<term>Ascend 950PR&950DT系列产品</term>实现。

- 本算子只输出Lp范数的归约结果，不做$\frac{1}{p}$次开方；完整Lp范数可再串联匹配的LpNormUpdateV2算子（两者均支持FLOAT16、FLOAT和BFLOAT16）。
- 输入rank范围为0到8（含0维标量，空`axes`表示全轴归约）。已知rank下越界轴会报错，重复轴按首次出现去重。
- **非连续axes（如{0,2}）走多段fiber循环通路支持**：归约轴拆为单轴段逐段累加，rank≤8内轴集合无限制（外层段≤6、夹层/前缀mid轴≤6，恰好覆盖rank≤8的全部合法组合）。≥2个前缀非归约轴时全部并入mid轴统一编址。
- 归约轴长度为0时报错（±inf无单位元；求和类空归约按aclnn家族约定由调用方FillScalar填0，不进入kernel）；非归约轴长度为0时输出为空张量，kernel空转。
- 为保证字节偏移及对齐计算可表示，`x`所有非零维度的乘积不得超过$\lfloor (\text{INT64\_MAX} - 4096) / 4 \rfloor$（含空Tensor）。实际可运行shape还受设备与主机内存容量限制。
- FLOAT16和BFLOAT16输入的绝对值、幂与归约累加中间过程以FLOAT32完成，结束后按最近偶舍入（CAST_RINT）转换回输入数据类型；输出数据类型始终与输入一致。
- 全归约且`keepdim=false`的0维标量输出兼容`[]`与`[1]`两种物化形式。
- kernel无workspace、无跨核atomic，每个输出元素在单核内按固定归约树累加，结果位稳定（确定性归约）。
- 仅注册ascend950；其他芯片需先确认kernel指令集后扩展`AICore().AddConfig`。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| -------- | -------- | ---- |
| aclnn接口 | [test_aclnn_lp_norm_reduce_v2](./examples/test_aclnn_lp_norm_reduce_v2.cpp) | 通过aclnnLpNormReduceV2接口（`aclnnLpNormReduceV2GetWorkspaceSize` + `aclnnLpNormReduceV2`两段式）调用LpNormReduceV2算子。 |
| 图模式   | -        | 通过[LpNormReduceV2算子IR入口](op_graph/lp_norm_reduce_v2_proto.h)构图调用；该头文件保留带防重定义宏的REG_OP声明。 |
