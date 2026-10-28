# SigmoidCrossEntropyWithLogits

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                      |    √     |
| <term>Atlas A3系列产品</term>                                 |    ×     |
| <term>Atlas A2系列产品</term>                                 |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                        |    ×     |
| <term>Atlas推理系列产品</term>                                 |    ×     |
| <term>Atlas训练系列产品</term>                                  |    ×     |

注：本仓（cann/ops-nn）中本算子注册与编包的SoC形态为ascend950、ascend350、ascend960dt（内核目录arch35，见`op_host/config/`），其中仅ascend950对应上表中的Ascend 950PR&950DT系列产品；ascend350、ascend960dt暂无公开产品系列名映射。上表按本仓可核验证据填写，未标记支持的产品系列不在本仓交付范围，其支持情况以CANN商用软件包的算子支持列表为准。

## 功能说明

- 算子功能：计算输入logits与标签target之间的Sigmoid Cross Entropy损失。

- 计算公式：

  $$
  \text{loss} = \max(\text{predict}, 0) - \text{predict} \times \text{target} + \log(1 + \exp(-|\text{predict}|))
  $$

  其中：

  - predict为输入的logits
  - target为标签值
  - loss为计算得到的损失值

## 参数说明

<table style="table-layout: fixed; width: 910px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 200px">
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
    </tr></thead>
  <tbody>
    <tr>
      <td>predict</td>
      <td>输入</td>
      <td>预测值logits。</td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>target</td>
      <td>输入</td>
      <td>标签值。必须与predict具有相同的数据类型和形状。</td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>loss</td>
      <td>输出</td>
      <td>损失值。数据类型、数据格式和形状与predict一致，由predict推导。</td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 数据类型与形状一致性：

  - predict、target、loss三者必须具有相同的数据类型和形状。
  - 输出loss的数据类型与形状由输入predict推导；用户指定的loss数据类型或形状与predict不一致时，算子在Tiling阶段拒绝执行。

- 数据类型范围：predict、target、loss仅支持FLOAT16、FLOAT、BFLOAT16；predict数据类型不在该范围内时，算子在Tiling阶段拒绝执行。

- Rank与逐维范围：

  - 最小Rank为0（标量Tensor），Rank无显式最大值限制，各维大小无显式上下界限制。
  - rank=0的标量输入按一维Tensor{1}处理。
  - 不支持空Tensor：任一维为0或元素数为0的输入（含predict、target、loss）会被算子在Tiling阶段拒绝执行。该限制为本实现在原生语义之上新增的shape限制。

- 动态shape与动态Rank：

  - 支持动态shape（未知维以-1表示）与动态Rank（UnknownRank）输入，InferShape将输入shape原样传播给输出loss；UnknownRank输入（以-2表示）传播后输出loss同为UnknownRank。

- 数据排布与连续性：

  - predict、target、loss的数据格式为ND，按连续内存语义访问。
  - 输入与输出均不支持非连续Tensor：带存储偏移的连续视图、转置/切片/步长变化的输入，以及非连续输出的回写，均不在本算子支持范围内；请在构图前对输入完成连续化拷贝。

- 输入输出重叠与原地修改：

  - loss为独立输出Tensor，不支持输入与输出存储重叠，不支持原地（in-place）修改。
  - 输入predict、target在算子执行后保持不变（输入保留语义）。

- 约束不满足时的行为：上述任一约束不满足（如predict、target数据类型不一致，target或loss形状与predict不一致，空Tensor等）时，算子在Tiling阶段以ge::GRAPH_FAILED拒绝执行，错误详情通过昇腾错误日志输出；本算子不定义执行框架标准返回值之外的其它公开错误码数值。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :---------------- | :--------------------------- | :--------------------------------------------------- |
| GE图模式 | [test_geir_sigmoid_cross_entropy_with_logits](examples/test_geir_sigmoid_cross_entropy_with_logits.cpp) | 通过[算子IR](op_graph/sigmoid_cross_entropy_with_logits_proto.h)构图方式调用SigmoidCrossEntropyWithLogits算子。该样例仅演示GE构图与调用流程，输出仅落盘与逐元素打印，不含参考值比对，数值验证范围有限。 |

构建、运行样例与测试（需已安装CANN开发环境并完成环境变量设置）：

```bash
# 构建并运行GE图模式样例
bash build.sh --run_example sigmoid_cross_entropy_with_logits graph --soc=ascend950

# 构建并执行Host侧UT（算子注册、InferShape、Tiling）
bash build.sh -u --ophost --ops=sigmoid_cross_entropy_with_logits --soc=ascend950
```
