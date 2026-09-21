# DynamicAUGRUGrad

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term>                            |     √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |     √     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |     √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |     ×    |
| <term>Atlas 推理系列产品</term>                             |     ×    |
| <term>Atlas 训练系列产品</term>                              |     √   |

## 功能说明

- 算子功能：带注意力更新门的GRU（**AUGRU**）**反向算子**。给定前向的输入、权重、注意力与各门控中间结果以及上层梯度，按 BPTT（时间步从 `T-1` 到 `0`）计算输入、初始隐状态、权重与偏置的梯度，并额外输出注意力梯度 `dw_att`。传入 `seq_length` 时在 kernel 内在线生成变长掩码（`seq_mask[t,b] = (t < seq_length[b]) ? 1 : 0`），不传时等价全 1 掩码。

- 计算公式（单层单向，gate_order 为 zrh；rzh 时 z/r 槽位互换），设 $u_t = z_t \cdot (1 - \text{att}_t)$，按时间步倒序：

  $$
  \text{grad\_h}_t = \text{mask}_t \odot \text{dh}_{\text{prev}} + \text{dy}[t]
  $$

  $$
  \text{dnt} = \text{grad\_h}_t \odot (1 - u_t) \odot (1 - n_t^2), \qquad \text{dr} = \text{dnt} \odot r_t \odot (1 - r_t) \odot \tilde{n}_t
  $$

  $$
  \text{dz} = \text{grad\_h}_t \odot (h_{t-1} - n_t) \odot (1 - \text{att}_t) \odot z_t \odot (1 - z_t), \qquad \text{dw\_att}_t = -\sum_h (\text{grad\_h}_t \odot (h_{t-1} - n_t) \odot z_t)
  $$

  $$
  \text{dh}_{\text{prev}} = [\text{dr}, \text{dz}, \text{dnt} \odot r_t] \cdot W_{hh}^T + \text{grad\_h}_t \odot u_t
  $$

  循环结束后聚合（权重为 kernel 布局 `w_input[I,3H]`、`w_hidden[H,3H]`）：

  $$
  d w_{input} = x^T \cdot [\text{dr}, \text{dz}, \text{dnt}], \quad d w_{hidden} = h_{prev}^T \cdot [\text{dr}, \text{dz}, \text{dnt} \odot r_t], \quad d x = [\text{dr}, \text{dz}, \text{dnt}] \cdot W_{in}^T
  $$

  $$
  d b_{input} = \sum_{T,B} [\text{dr}, \text{dz}, \text{dnt}], \qquad d b_{hidden} = \sum_{T,B} [\text{dr}, \text{dz}, \text{dnt} \odot r_t]
  $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px"><col style="width: 170px"><col style="width: 352px"><col style="width: 213px"><col style="width: 100px">
  </colgroup>
  <thead><tr><th>参数名</th><th>输入/输出/属性</th><th>描述</th><th>数据类型</th><th>数据格式</th></tr></thead>
  <tbody>
    <tr><td>x</td><td>输入</td><td>前向输入序列，[T, B, I]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>weight_input</td><td>输入</td><td>输入侧权重，[I, 3H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>weight_hidden</td><td>输入</td><td>隐状态侧权重，[H, 3H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>weight_att</td><td>输入</td><td>注意力得分（已按H广播），[T, B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>y</td><td>输入</td><td>前向输出（占位输入，不参与计算），[T, B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>init_h</td><td>输入</td><td>初始隐状态，[B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>h</td><td>输入</td><td>前向各步隐状态输出，[T, B, H]（h[t] 为第 t 步输出）。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>dy</td><td>输入</td><td>各时间步输出梯度，[T, B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>dh</td><td>输入</td><td>末时刻隐状态梯度，[B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>update</td><td>输入</td><td>前向更新门激活值 z_t，[T, B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>update_att</td><td>输入</td><td>注意力作用后的更新门 u_t = z_t·(1-att_t)，[T, B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>reset</td><td>输入</td><td>前向重置门激活值 r_t，[T, B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>new</td><td>输入</td><td>前向新门激活值 n_t，[T, B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>hidden_new</td><td>输入</td><td>新门隐状态侧预激活值，[T, B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>seq_length</td><td>可选输入</td><td>每个batch的实际序列长度，[B]；传入后kernel内在线生成掩码，缺省时等价全1掩码。</td><td>INT32</td><td>ND</td></tr>
    <tr><td>mask</td><td>可选输入</td><td>dropout预留占位（不参与计算）。</td><td>UINT8</td><td>ND</td></tr>
    <tr><td>dw_input</td><td>输出</td><td>d w_input，[I, 3H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>dw_hidden</td><td>输出</td><td>d w_hidden，[H, 3H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>db_input</td><td>输出</td><td>d b_input，[3H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>db_hidden</td><td>输出</td><td>d b_hidden，[3H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>dx</td><td>输出</td><td>d x，[T, B, I]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>dh_prev</td><td>输出</td><td>初始隐状态梯度，[B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>dw_att</td><td>输出</td><td>注意力梯度，[T, B]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>direction</td><td>属性</td><td>仅支持"UNIDIRECTIONAL"。</td><td>STRING</td><td>-</td></tr>
    <tr><td>cell_depth</td><td>属性</td><td>仅支持1（单层）。</td><td>INT</td><td>-</td></tr>
    <tr><td>keep_prob / cell_clip</td><td>属性</td><td>占位（dropout/clip不生效）。</td><td>FLOAT</td><td>-</td></tr>
    <tr><td>num_proj</td><td>属性</td><td>仅支持0（无投影）。</td><td>INT</td><td>-</td></tr>
    <tr><td>time_major</td><td>属性</td><td>仅支持true。</td><td>BOOL</td><td>-</td></tr>
    <tr><td>gate_order</td><td>属性</td><td>权重/梯度中门的排列顺序，"zrh"（默认）或"rzh"。</td><td>STRING</td><td>-</td></tr>
    <tr><td>reset_after</td><td>属性</td><td>仅支持true（默认），传false报错。</td><td>BOOL</td><td>-</td></tr>
  </tbody></table>

## 约束说明

- x 为 3D 定长 [T, B, I]；I、H 为正数；H、I 任意（非 16 对齐时按 padded 布局处理，pad 区恒 0）。
- 支持 FLOAT32 与 FLOAT16；两种 dtype 复用同一条 fp32 cube 通路（fp16 仅在输入/输出边界做 Cast，精度以 fp32 累加为准）。
- 除 seq_length（INT32）、mask（UINT8）外全部浮点输入/输出与 x 的 dtype 一致。
- `seq_length` 元素满足 0 ≤ seq_length[b] ≤ T；越界值不额外校验，kernel 按 `t < seq_length[b]` 比较天然钳位（大于 T 等价 T、小于 0 等价 0）。
- 双向、多层（cell_depth>1）、投影（num_proj>0）暂不支持。
- `keep_prob` 仅接受 1.0/-1.0（dropout 不生效），`cell_clip` 仅接受 -1.0（clip 不生效），其余取值报错。

## 调用说明

算子以二进制方式发布（`op_host/config/ascend950/dynamic_augru_grad_binary.json`），通过 GE Graph 模式调用：

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式 | [test_geir_dynamic_augru_grad](examples/arch35/test_geir_dynamic_augru_grad.cpp)  | 通过[算子IR](op_graph/dynamic_augru_grad_proto.h)构图方式调用，与CPU golden全量比对，覆盖fp32与fp16、有无seq_length、zrh/rzh门序等用例。         |

编译部署与运行验证步骤：

```bash
# 1. 编译自定义算子包（ascend950）
bash build.sh --pkg --soc=ascend950 --ops=dynamic_augru_grad -j16

# 2. 安装并生效
./build_out/cann-ops-nn-custom_linux-*.run
source ${ASCEND_HOME_PATH}/opp/vendors/custom_nn/bin/set_env.bash

# 3. 编译并执行example（含golden比对）
bash build.sh --run_example dynamic_augru_grad graph --soc=ascend950

# UT验证（opkernel用dav模拟器做全量golden比对）
bash build.sh -u --ophost --soc=ascend950 --ops=dynamic_augru_grad
bash build.sh -u --opkernel --soc=ascend950 --ops=dynamic_augru_grad
```

## 三方精度回归

`tests/assets/golden.py` 使用 FP64 CPU Golden 和关闭 TF32 的 FP32 Torch 参考。
普通 Golden 调用按接口 dtype 输出，TTK Promote 模式保留 FP64 结果。
FP16、FP32 均按实际输出 dtype 的 `cross_check / L0` 标准比较七个输出。

在 TTK 仓库内，配置 GPU endpoint 并加载当前自定义算子包后执行：

```bash
python -m ttk kernel \
  -i ${OPS_NN_ROOT}/rnn/dynamic_augru_grad/tests/st/arch35/ttk_kernel_dynamic_augru_grad_precision.csv \
  --plugin ${OPS_NN_ROOT}/rnn/dynamic_augru_grad/tests/assets/golden.py \
  -d false -b release --compare cross_check --provider torch \
  --config xpu.conf.yaml --seed 20260921 --single-log \
  --dump in,out,golden --dump-on-fail -o precision_result.csv
```

该 CSV 包含长隐藏维、非对齐归约及小 H 小值相消的六条回归用例。定位时保存输入 dump，
修复前后通过 `manual_input_binaries` 回放同一输入；仅固定随机种子不能跨
输入生成器版本保证输入一致。检查结果中的实际标准、阈值及逐输出指标。

Kernel 在原有计算路径中融合 `1 - new * new` 和 `grad_h * (1 - update_att)`，
对递推、输入梯度和权重梯度矩阵乘使用短 K 分块，并以 Kahan 合并部分和。
权重梯度在 T×B 超过 48 时启用分块，仍保留原有流量护栏。
分块保留完整 ND 物理行距；递推与输入梯度共享临时缓冲，其大小为
`2 * max(B * HPad, T * B * I)` 个 FP32 元素，纳入 Host workspace 预算。
分块会增加矩阵乘调用和搬运，
性能比较应固定设备、预热和采样设置，单独记录精度修复的性能代价。
