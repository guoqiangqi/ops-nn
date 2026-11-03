# LambNextRight

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     √    |
|  <term>Atlas推理系列产品</term>    |     √    |
|  <term>Atlas训练系列产品</term>    |     √    |
|  <term>Kirin X90处理器系列产品</term> | × |
|  <term>Kirin 9030处理器系列产品</term> | × |

产品支持口径：本表按该产品线所用同版本 CANN 中 LambNextRight 的可用性标注。Ascend 950PR&950DT 由本仓 AscendC 实现（arch35）交付；Atlas A3/A2、Atlas 200I/500 A2推理、Atlas推理、Atlas训练系列产品由同版本 CANN 内置 TBE 实现（canndev 各 SoC op_info 注册）提供本算子，不由本仓交付；上述产品行的支持声明不等于本仓实现在对应产品上完成过验证。

## 功能说明

- 算子功能：BERT LAMB优化器图融合算子：计算二阶矩next_v及其偏差校正后的分母sqrt(v_unbiased)+epsilon。

- 计算公式：

  $y1 = input\_mul2 \times mul2\_x + input\_square^2 \times mul3\_x\quad(next\_v)$

  $y2 = \sqrt{y1 \times truediv1\_recip} + add2\_y$

## 参数说明

<table style="table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>input_square</td>
      <td>输入</td>
      <td>支持空Tensor。公式中的input_square（梯度g），主张量，shape支持0-8维，需与其他输入满足broadcast规则。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input_mul2</td>
      <td>输入</td>
      <td>支持空Tensor。公式中的input_mul2（二阶矩v），主张量，shape需与其他输入满足broadcast关系，全部输入的broadcast结果决定各输出的shape。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mul2_x</td>
      <td>输入</td>
      <td>支持空Tensor。公式中的mul2_x（beta2），shape支持0-8维，需与其他输入满足broadcast规则。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mul3_x</td>
      <td>输入</td>
      <td>支持空Tensor。公式中的mul3_x（1-beta2），shape支持0-8维，需与其他输入满足broadcast规则。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>truediv1_recip</td>
      <td>输入</td>
      <td>支持空Tensor。公式中的truediv1_recip（偏差校正分母的倒数），shape支持0-8维，需与其他输入满足broadcast规则。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>add2_y</td>
      <td>输入</td>
      <td>支持空Tensor。公式中的add2_y（epsilon），shape支持0-8维，需与其他输入满足broadcast规则。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y1</td>
      <td>输出</td>
      <td>支持空Tensor。公式中的y1（next_v），shape取全部输入的broadcast结果。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y2</td>
      <td>输出</td>
      <td>支持空Tensor。公式中的y2（偏差校正分母），shape取全部输入的broadcast结果。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 所有输入的shape需两两满足broadcast规则，输出shape为全部输入的broadcast结果。
- 所有输入及输出的维度数为0~8。当全部输入均为0维时，y1、y2的shape为(1,)。
- 六个输入各自支持FLOAT16或FLOAT。图模式下六个输入的dtype可以不同，GE会在算子前插入自动cast，将全部输入统一为input_square的dtype后再进入算子，输出dtype与input_square一致；非图通路要求全部输入及输出dtype一致。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|---|---|---|
| 图模式调用 | [test_geir_lamb_next_right](./examples/test_geir_lamb_next_right.cpp) | 通过[算子IR](./op_graph/lamb_next_right_proto.h)构图方式调用LambNextRight算子。 |

Ascend 950PR&950DT系列产品的图模式支持动态shape（未知维用`-1`表示）和动态rank（未知秩用`[-2]`表示）。输入描述方式及执行时的具体化条件见[算子IR](./op_graph/lamb_next_right_proto.h)。

[算子IR](./op_graph/lamb_next_right_proto.h)定义中保留的实验性（EXPERIMENTAL）警示与支持情况一节源自 canndev 基线注册的原样拷贝；本仓交付的 Ascend 950PR&950DT AscendC 实现不受该警示限制，可按本文档的约束与调用说明使用。
