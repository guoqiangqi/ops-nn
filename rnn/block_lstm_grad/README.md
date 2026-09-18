# BlockLstmGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：统一TF BlockLSTMGrad（V1+V2）反向传播计算。基于正向输入与前向缓存，计算BlockLSTM的输入、权重、偏置及各门控的梯度。
- 计算公式：

  **变量定义**

  * **前向输入**：$x$ (`x` [T,B,I])，$cs_{prev}$ (`csPrev` [B,H])，$h_{prev}$ (`hPrev` [B,H])，$w$ (`w` [I+H,4H])，$b$ (`b` [4H])
  * **前向缓存**：$i, cs, f, o, ci, co, h$ (各门激活值与细胞状态 [T,B,H])
  * **梯度输入**：$\delta cs$ (`csGrad` [T,B,H])，$\delta h$ (`hGrad` [T,B,H])
  * **输出梯度**：$\delta x$ (`xGradOut`)，$\delta cs_{prev}$ (`csPrevGradOut`)，$\delta h_{prev}$ (`hPrevGradOut`)，$\delta w$ (`wGradOut`)，$\delta wci$ (`wciGradOut`)，$\delta wcf$ (`wcfGradOut`)，$\delta wco$ (`wcoGradOut`)，$\delta b$ (`bGradOut`)

  **反向计算过程**

  沿时间步反向递归，计算各门控的预激活梯度 $\delta a_i, \delta a_f, \delta a_g, \delta a_o$，并逐步回传细胞状态梯度与隐藏状态梯度。基于门控梯度进一步计算输入梯度 $\delta x$、权重梯度 $\delta w$ 与偏置梯度 $\delta b$。

  $$
  \begin{aligned}
  \delta c_{total} &= \delta h_t \cdot o_t \cdot (1 - \tanh^2(c_t)) + \delta c_t \\
  \delta a_i &= (\delta c_{total} \cdot g_t) \cdot i_t \cdot (1 - i_t) \\
  \delta a_f &= (\delta c_{total} \cdot c_{t-1}) \cdot f_t \cdot (1 - f_t) \\
  \delta a_g &= (\delta c_{total} \cdot i_t) \cdot (1 - g_t^2) \\
  \delta a_o &= (\delta h_t \cdot \tanh(c_t)) \cdot o_t \cdot (1 - o_t)
  \end{aligned}
  $$

  $\delta w$ 和 $\delta b$ 通过对时间步和Batch维度求和累加得到，算子先按 cluster 写入 workspace partial，再以固定顺序归约求和（确定性结果）。

## 参数说明

<table style="undefined;table-layout: fixed; width: 885px"><colgroup>
  <col style="width: 194px">
  <col style="width: 138px">
  <col style="width: 300px">
  <col style="width: 133px">
  <col style="width: 120px">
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
      <td>seq_len_max</td>
      <td>输入</td>
      <td>表示序列最大长度。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>表示BlockLSTM正向输入。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>cs_prev</td>
      <td>输入</td>
      <td>表示BlockLSTM正向输入细胞状态初始值。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>h_prev</td>
      <td>输入</td>
      <td>表示BlockLSTM正向输入隐藏状态初始值。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>w</td>
      <td>输入</td>
      <td>表示BlockLSTM正向权重矩阵。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>wci</td>
      <td>输入</td>
      <td>表示peephole权重ci。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>wcf</td>
      <td>输入</td>
      <td>表示peephole权重cf。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>wco</td>
      <td>输入</td>
      <td>表示peephole权重co。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>b</td>
      <td>输入</td>
      <td>表示BlockLSTM正向偏置。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>i</td>
      <td>输入</td>
      <td>表示BlockLSTM正向输入门激活值。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>cs</td>
      <td>输入</td>
      <td>表示BlockLSTM正向细胞状态。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>f</td>
      <td>输入</td>
      <td>表示BlockLSTM正向遗忘门激活值。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>o</td>
      <td>输入</td>
      <td>表示BlockLSTM正向输出门激活值。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>ci</td>
      <td>输入</td>
      <td>表示BlockLSTM正向候选状态。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>co</td>
      <td>输入</td>
      <td>表示BlockLSTM正向tanh(cs)值。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>h</td>
      <td>输入</td>
      <td>表示BlockLSTM正向隐藏状态。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>cs_grad</td>
      <td>输入</td>
      <td>表示BlockLSTM正向输出细胞状态的梯度。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>h_grad</td>
      <td>输入</td>
      <td>表示BlockLSTM正向输出隐藏状态的梯度。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>use_peephole</td>
      <td>属性</td>
      <td>是否使用peephole。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gate_order</td>
      <td>属性</td>
      <td>门控顺序。支持"ifco"和"icfo"。</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>x_grad</td>
      <td>输出</td>
      <td>表示输入x的梯度。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>cs_prev_grad</td>
      <td>输出</td>
      <td>表示输入细胞状态初始值的梯度。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>h_prev_grad</td>
      <td>输出</td>
      <td>表示输入隐藏状态初始值的梯度。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>w_grad</td>
      <td>输出</td>
      <td>表示权重矩阵w的梯度。由确定性归约直接写入，无需调用方清零初始化。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>wci_grad</td>
      <td>输出</td>
      <td>表示peephole权重ci的梯度。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>wcf_grad</td>
      <td>输出</td>
      <td>表示peephole权重cf的梯度。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>wco_grad</td>
      <td>输出</td>
      <td>表示peephole权重co的梯度。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>b_grad</td>
      <td>输出</td>
      <td>表示偏置b的梯度。由确定性归约直接写入，无需调用方清零初始化。</td>
      <td>FLOAT/FLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 所有输入与输出参数的数据类型必须为FLOAT或FLOAT16，且需保持一致。
- 仅支持Ascend 950PR/Ascend 950DT。
- w_grad和b_grad由确定性归约直接写入，无需调用方清零初始化。
- gate_order支持"ifco"（默认）和"icfo"两种门控顺序。
- 输入维度I和H无对齐要求（与TF一致）：任意I/H均可，算子在内部按C0粒度垫齐，不影响调用方。
- seq_len_max须满足 0 <= seq_len_max <= T。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| GEIR调用 | [test_geir_block_lstm_grad](examples/test_geir_block_lstm_grad.cpp) | 通过GEIR图模式调用BlockLstmGrad算子。 |
