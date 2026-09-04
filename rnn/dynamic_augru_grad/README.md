# DynamicAUGRUGrad

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term>                            |     √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |     ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |     ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |     ×    |
| <term>Atlas 推理系列产品</term>                             |     ×    |
| <term>Atlas 训练系列产品</term>                              |     ×   |

说明：canndev 中的 `DynamicAUGRUGrad`（融合pass拆解方案）运行于 Ascend 910/910B/910_93
（`AUGRUHiddenGradCell` 注册于上述芯片的 op_info）；本实现运行于 Ascend 950（arch35，
单 kernel 方案），两者为跨芯片互补关系，接口与数值语义一致。

## 与 canndev 实现对照

| 维度 | canndev（910/910B/910_93） | 本实现（950/arch35） |
| :--- | :--- | :--- |
| 执行形态 | 融合 pass 拆解：T个`AUGRUHiddenGradCell`(tik) + T个BatchMatMul + ConcatD×4 + MatMul×3 + ReduceSumD×3 + `RnnGenMask`（非对齐时另有 TransData/SplitVD 对齐 pass） | 单 Ascend C kernel（regbase 范式，向量+cube 混合）一次产出全部输出 |
| 调用通路 | TF plugin(AutoMappingFn) → GE Graph → 融合 pass 拆图 → 子算子执行 | GE Graph 直接执行（二进制发布） |
| seq_length 掩码 | 图上插独立 `RnnGenMask` 节点物化 [T,B,H] mask 张量后喂 cell | kernel 内按时间步 GM 标量读 seq_length 在线生成（融合 RnnGenMaskV2 能力），无 mask 张量物化 |
| dtype | float16 / float32（fp32 走 fp16 中转） | float32 / float16（cube 统一 fp32 累加） |
| gate_order | zrh / rzh | zrh / rzh |
| 非对齐形状 | H/I 非 16 对齐时 align pass 走 TransData+pad | H、I 均任意（workspace 按 HPad=Ceil(H,16)*16 padded 布局等价 pad，已验证 H=20/52/1000 与 I=20） |
| keep_prob/cell_clip/num_proj/reset_after | 融合 pass 不读取（占位） | 同样占位，tiling 校验取值与默认语义一致 |
| y / mask 输入 | 占位（融合 pass 从不读取 mask） | 占位（一致） |
| 动态 shape(-1) | 融合 pass NOT_CHANGED 拒绝 | tiling 显式报错拒绝 |

## 功能说明

- 算子功能：带注意力更新门的GRU（**AUGRU**）**反向算子**，接口与 canndev 同名算子
  （`ops/built-in/op_proto/rnn.cc` 的 `DynamicAUGRUGrad`）一一对齐。给定前向的输入、权重、注意力与
  各门控中间结果以及上层梯度，按 BPTT（时间步从 `T-1` 到 `0`）计算输入、初始隐状态、权重与
  偏置的梯度，并额外输出注意力梯度 `dw_att`。

- **融合 RnnGenMaskV2**（[rnn_gen_mask_v2](../rnn_gen_mask_v2/README.md)，对应本仓库 21447b9a 提交）：
  canndev 融合 pass 原本在图上插入独立的 `RnnGenMask` 节点，将 `seq_length` 物化为 `[T, B, H]`
  掩码张量后再喂给反向 cell。本实现将掩码生成**内联进 kernel**：每个时间步通过 GM 标量读取
  `seq_length[b]` 在线生成 0/1 掩码并直接作用于梯度回传
  `grad_h_t = mask[t,b] * dh_prev + dy[t]`，等价于
  `seq_mask[t,b] = (t < seq_length[b]) ? 1 : 0` 逐位相乘，省去独立算子 launch 与掩码张量的
  GM 读写往返（T=1024、B=512、H=1024 时约 4GB 流量）。不传 `seq_length` 时等价全 1 掩码。

- 计算公式（单层单向，gate_order 为 zrh；rzh 时 z/r 槽位互换），按时间步倒序：

  $$
  \text{grad\_h}_t = \text{mask}_t \odot \text{dh}_{\text{prev}} + \text{dy}[t], \qquad u_t = z_t \cdot (1 - \text{att}_t)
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

- 输入输出、属性与 canndev `DynamicAUGRUGrad` 完全一致（16 输入 / 7 输出 / 8 属性）；其中
  `y`（前向输出）与 `mask`（dropout 遗留）为 canndev 兼容占位输入，不参与数值计算
  （canndev 融合 pass 同样未读取 `mask`，真实数据流仅 `seq_length`）。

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
    <tr><td>y</td><td>输入</td><td>前向输出（canndev兼容占位，不参与计算），[T, B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>init_h</td><td>输入</td><td>初始隐状态，[B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>h</td><td>输入</td><td>前向各步隐状态输出，[T, B, H]（h[t] 为第 t 步输出）。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>dy</td><td>输入</td><td>各时间步输出梯度，[T, B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>dh</td><td>输入</td><td>末时刻隐状态梯度，[B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>update</td><td>输入</td><td>前向更新门激活值 z_t，[T, B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>update_att</td><td>输入</td><td>注意力作用后的更新门 u_t = z_t·(1-att_t)，[T, B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>reset</td><td>输入</td><td>前向重置门激活值 r_t，[T, B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>new</td><td>输入</td><td>前向新门激活值 n_t，[T, B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>hidden_new</td><td>输入</td><td>新门隐状态侧预激活值，[T, B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>seq_length</td><td>可选输入</td><td>每个batch的实际序列长度，[B]；传入后kernel内联生成掩码，缺省时等价全1掩码。</td><td>INT32</td><td>ND</td></tr>
    <tr><td>mask</td><td>可选输入</td><td>dropout预留占位（canndev兼容，不参与计算）。</td><td>UINT8</td><td>ND</td></tr>
    <tr><td>dw_input</td><td>输出</td><td>d w_input，[I, 3H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>dw_hidden</td><td>输出</td><td>d w_hidden，[H, 3H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>db_input</td><td>输出</td><td>d b_input，[3H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>db_hidden</td><td>输出</td><td>d b_hidden，[3H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>dx</td><td>输出</td><td>d x，[T, B, I]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>dh_prev</td><td>输出</td><td>初始隐状态梯度，[B, H]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>dw_att</td><td>输出</td><td>注意力梯度，[T, B]。</td><td>FLOAT32、FLOAT16</td><td>ND</td></tr>
    <tr><td>direction</td><td>属性</td><td>仅支持"UNIDIRECTIONAL"（与canndev一致）。</td><td>STRING</td><td>-</td></tr>
    <tr><td>cell_depth</td><td>属性</td><td>仅支持1（单层）。</td><td>INT</td><td>-</td></tr>
    <tr><td>keep_prob / cell_clip</td><td>属性</td><td>占位（dropout/clip不生效，与canndev行为一致）。</td><td>FLOAT</td><td>-</td></tr>
    <tr><td>num_proj</td><td>属性</td><td>仅支持0（无投影）。</td><td>INT</td><td>-</td></tr>
    <tr><td>time_major</td><td>属性</td><td>仅支持true。</td><td>BOOL</td><td>-</td></tr>
    <tr><td>gate_order</td><td>属性</td><td>权重/梯度中门的排列顺序，"zrh"（默认）或"rzh"。</td><td>STRING</td><td>-</td></tr>
    <tr><td>reset_after</td><td>属性</td><td>占位（默认true）。</td><td>BOOL</td><td>-</td></tr>
  </tbody></table>

## 约束说明

- x 为 3D 定长 [T, B, I]；I、H 为正数；H、I 任意（非 16 对齐时 workspace 按
  HPad=Ceil(H,16)*16 padded 布局：dGi/dGh 行距 3*HPad、槽位偏移 HPad，pad 列/行恒 0
  对 matmul 无贡献，等价于 canndev 的 align pass 能力；大 H 走 hTile 分块）。
- 支持 FLOAT32 与 FLOAT16；两种 dtype 复用同一条 fp32 cube 通路（fp16 仅在输入/输出边界做 Cast，
  精度以 fp32 累加为准）。
- 除 seq_length（INT32）、mask（UINT8）外全部浮点输入/输出与 x 的 dtype 一致。
- `seq_length` 元素满足 0 ≤ seq_length[b] ≤ T。
- 双向、多层（cell_depth>1）、投影（num_proj>0）暂不支持（tiling 显式拒绝）。

## 实现说明（ascend950/arch35）

单 kernel 完成完整 BPTT，采用 regbase 范式（向量 + cube 混合，`KERNEL_TASK_TYPE` 由编译器按
matmul 声明推导为 AIC 模式）。按 regbase 三层模型组织：

- **kernel 外壳**：TPipe/GlobalTensor/TBuf，Init/Process 编排 BPTT 循环与 cube matmul；
- **UB 数据流**：fp32 路径整批装载/写出（一批 8 个 DataCopyPad 仅首尾各一次事件同步），
  fp16 经 TQue 暂存队列转 fp32；
- **VF 计算体**（`ComputeGateGradsVf`，regbase 核心）：`__VEC_SCOPE__` 内以
  `RegTensor`/`MaskReg`/`Reg::DataCopy` 完成门梯度全链计算——9 个操作数从 UB 装载进
  寄存器，约 18 步计算寄存器驻留不落 UB，结果存回 6 个独立结果缓冲（操作数/结果缓冲
  完全分离，无同址读写）；恒 1 常量驻留寄存器（省去逐 tile 的 UB Duplicate）。

- **时间步主循环**（T-1 → 0，每步三段）：
  1. 向量阶段（按核切 batch，bTile×hTile 分块）：加载 dy/dhPrevWs，**内联掩码**
     （GM 标量读 seq_length，L2 命中，规避 MTE2 与标量读的流水同步问题），VF 体计算
     各门梯度并批量写出 dGi/dGh/hPrev/dhFromH 至 workspace；dw_att 逐行 WholeReduceSum 归约；
  2. cube 阶段：`dhPrevWs = dGh[t] @ w_hidden^T`（matmul，B 转置）；
  3. 向量阶段：`dhPrevWs += dhFromH`（h 通路梯度）。
- **收尾**：dh_prev 输出；dw_input/dw_hidden/dx 三个 matmul（A 转置×2、B 转置×1）；
  db_input/db_hidden 沿 T·B 列归约（列块按 blockDim 跨核循环，任意核数均全覆盖）。
- **数据通路**：cube 统一 fp32；workspace（dGi/dGh/hPrev/dhPrevWs/dhFromH）恒为 fp32，
  fp32 模式下 matmul 操作数/输出直接别名原始 GM 张量（零拷贝）；VF 体恒读 fp32，
  无 dtype 分支。
- **真机关键同步**（模拟器不可复现的流水竞争，均已实测修复）：
  - MTE2 载入前置 V/MTE3→MTE2 等待，防止 UB 缓冲跨迭代复用竞争（bias 归约曾因此丢数据）；
  - VF 存储后的批量写出前置 `SyncVtoM3`（V 全排空），后续 LocalTensor 消费者可见；
  - BPTT 循环结束后、StoreDhPrev 前全核 SyncAll（非 matmul 核曾读到 matmul 核未写完的 0）；
  - kernel 结尾排空 MTE3，防止尾部写出被丢弃。

## 调用说明

算子以二进制方式发布（`op_host/config/ascend950/dynamic_augru_grad_binary.json`，当前仅 fp32 条目），
通过 GE Graph 模式调用：

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| GE Graph（图模式）  | [examples/arch35/test_geir_dynamic_augru_grad.cpp](./examples/arch35/test_geir_dynamic_augru_grad.cpp) | 构图执行并与CPU golden全量比对，覆盖fp32与fp16、T=1/多步BPTT/有无seq_length/zrh门序/大规模共8组用例。 |

编译部署与运行验证步骤：

```bash
# 1. 编译自定义算子包（ascend950）
bash build.sh --pkg --soc=ascend950 --ops=dynamic_augru_grad -j16

# 2. 安装并生效
./build_out/cann-ops-nn-custom_linux-*.run
source ${ASCEND_HOME_PATH}/opp/vendors/custom_nn/bin/set_env.bash

# 3. 编译并执行example（含golden比对，注意先source set_env）
bash build.sh --run_example dynamic_augru_grad graph --soc=ascend950

# UT验证（opkernel无需NPU，dav_3510模拟器全量golden比对）
bash build.sh -u --ophost --soc=ascend950 --ops=dynamic_augru_grad
bash build.sh -u --opkernel --soc=ascend950 --ops=dynamic_augru_grad
```

实测（Ascend 950PR 真机）：fp32 与 fp16 全部用例输出与 CPU golden 全量一致
（25 用例 / 982 万元素零差异，含 T=64/B=32/I=128/H=128 大规模与性能用例，
以及 H=20/52 非对齐、H=1000/1024 大 H 用例）。

性能（端到端，含 GE host 开销，10 轮均值，共享设备取 3 次最小值）：T=64/B=32/
I=128/H=128 约 3.3ms（VF 化较 LocalTensor 版本提速约 16%）；H=1024 大 H 用例约
4.8ms；中小规模（B<32）端到端由 GE 框架开销主导（~0.6ms 基线）。kernel 内已做
优化：VF 门梯度链寄存器驻留（约 18 步计算不落 UB）、批量 MTE 装载/写出（事件同步
从每 tile ~30 次降至 ~6 次）、恒 1 常量驻留寄存器、末轮 dh_prev 写出与累加合并、
bias 归约按行块读入累加。
