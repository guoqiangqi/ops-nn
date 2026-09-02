# RnnGenMaskV2

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term>                            |     √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |     x     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |     x     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |     ×    |
| <term>Atlas 推理系列产品</term>                             |     ×     |
| <term>Atlas 训练系列产品</term>                              |     ×   |

## 功能说明

- 算子功能：根据每个batch的实际序列长度 `seq_length` 生成0/1掩码（mask）张量，用于RNN系列算子处理不定长序列时屏蔽无效时间步。在有效时间步处填充1，在无效时间步处填充0。

- 计算公式：

  $$
  \text{seq\_mask}[t, b, :] = \begin{cases} 1, & t < \text{seq\_length}[b] \\ 0, & t \geq \text{seq\_length}[b] \end{cases}
  $$

  其中：
  - $t$ 为时间步索引，取值范围为 $[0, \text{num\_step})$。
  - $b$ 为batch索引，取值范围为 $[0, \text{batch\_size})$。
  - $\text{seq\_length}[b]$ 为第 $b$ 个batch的实际序列长度。

- 输入输出shape：
  - 输入 `seq_length` 的shape为 $[B]$。
  - 输入 `x` 的shape为 $[T, B, I]$。
  - 输出 `seq_mask` 的shape为 $[T, B, H]$，其中 $H$ 为属性 `hidden_size` 指定的隐藏层大小。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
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
      <td>seq_length</td>
      <td>输入</td>
      <td>每个batch的实际序列长度，shape为 $[B]$。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>输入的序列数据，shape为 $[T, B, I]$，仅在获取 num_step、batch_size 等维度信息时使用。</td>
      <td>FLOAT32、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>seq_mask</td>
      <td>输出</td>
      <td>生成的掩码张量，shape为 $[T, B, H]$，有效时间步处为1，无效时间步处为0。类型与x一致。</td>
      <td>FLOAT32、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>hidden_size</td>
      <td>属性</td>
      <td>隐藏层大小，即输出最后一维 $H$ 的大小。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- `seq_length` 为1维张量，长度等于batch_size；也允许为标量（BlockLSTM兼容语义，此时batch_size须为1）。
- `x` 为不低于2维的张量，取前两维作为 $[T, B]$（3维 $[T, B, I]$ 为典型形态，多余维度不参与计算）。
- 输出 `seq_mask` 的类型与输入 `x` 保持一致。
- `seq_length` 中每个元素的取值需满足 $0 \leq \text{seq\_length}[b] \leq T$。

## 实现说明（ascend950/arch35）

本算子在Ascend 950上采用regbase（arch35）范式实现，针对纯写带宽受限特性做了极致优化：

- 输出按行（一行H个元素，行号r = t*B + b）连续组织，输出tile整块连续搬出，配合输出队列双缓冲实现VEC填充与MTE3搬出的流水重叠；
- **BRCB策略**（H按32B块对齐且较小、B为8的倍数、T不少于半数核时）：行值通过Subs/Maxs/Mins向量化比较得到，再用Brcb指令将每行值广播成H个连续元素，k=H/blockElems次调用覆盖整个tile，指令数最少；T不足半数核时按T切核无法占满核，自动退化为DUP满核切分；
- **DUP策略**（通用）：行值按等值游程合并后Duplicate填充（相邻同值行合并为一次Duplicate），任意H/B/T均正确；H非32B对齐时退化为逐元素标量填充保证正确性。

实测（Ascend 950DT，msprof采集）：T=1024、B=512、H=1024（fp32，输出2.1GB）时kernel执行约675us，
有效写带宽约3.2TB/s，已达硬件写带宽上限。

## 调用说明

算子以二进制方式发布（`op_host/config/ascend950/rnn_gen_mask_v2_binary.json`），通过GE Graph模式调用：

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| GE Graph（图模式）  | [examples/arch35/test_geir_rnn_gen_mask_v2.cpp](./examples/arch35/test_geir_rnn_gen_mask_v2.cpp) | 构图执行并与CPU golden全量比对，覆盖fp32/fp16、BRCB/DUP策略及大小规模用例。 |

编译部署与运行验证步骤：

```bash
# 1. 编译自定义算子包（ascend950）
bash build.sh --pkg --soc=ascend950 --ops=rnn_gen_mask_v2 -j16

# 2. 安装并生效
./build_out/cann-ops-nn-custom_linux-*.run
source ${ASCEND_HOME_PATH}/opp/vendors/custom_nn/bin/set_env.bash

# 3. 编译并执行example（含golden比对）
bash build.sh --run_example rnn_gen_mask_v2 graph --soc=ascend950

# UT验证（无需NPU，CPU仿真）
bash build.sh -u --ophost --soc=ascend950 --ops=rnn_gen_mask_v2
bash build.sh -u --opkernel --soc=ascend950 --ops=rnn_gen_mask_v2
```
