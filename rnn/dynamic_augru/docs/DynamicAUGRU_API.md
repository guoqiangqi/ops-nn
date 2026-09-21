# DynamicAUGRU 输入输出 API 报告（Ascend 950 首版）

## 1. 算子作用

`DynamicAUGRU` 是在 GRU 更新门上引入 attention 的序列建模算子。普通 GRU 决定“保留多少旧状态、写入多少候选状态”，AUGRU 再用当前目标与每个历史行为的相关度调节这一更新强度。它主要用于推荐、CTR 预估和用户行为序列建模。

对第 `t` 个时间步：

```text
gx = x_t × weight_input + bias_input
gh = h_(t-1) × weight_hidden + bias_hidden
z  = sigmoid(gx_z + gh_z)
r  = sigmoid(gx_r + gh_r)
n  = tanh(gx_n + r × gh_n)
z_att = (1 - attention_t) × z
h_calc = n + z_att × (h_(t-1) - n)
```

若提供 `INT32 seq_length[B]`，kernel 内直接判断 `t < seq_length[b]`：有效位置使用 `h_calc`，无效位置保持 `h_(t-1)`。该路径等价于原先的 `RnnGenMaskV2 + DynamicAUGRU`，但不生成或搬运 `[T,B,H]` mask。

## 2. 产品与实现范围

| 项目 | 首版支持情况 |
| --- | --- |
| SoC | Ascend 950 |
| 实现 | regbase / Ascend C `_apt` kernel |
| 数据格式 | ND |
| 方向 | 单向、time-major |
| 前反向 | 仅前向；不包含实验状态的 `DynamicAUGRUGrad` |
| 公开接口 | 沿用图算子 `DynamicAUGRU`；本版不新增 aclnn 两段式接口 |
| 旧平台 | 本目录只声明 Ascend 950；canndev 中既有 TIK/TVM 实现保持不变 |

首版 kernel 使用一个 AIC/AIV 混合任务保证时间递推顺序，已经使用 `TCubeTiling` 和 `matmul::Matmul`。它是功能基线，不代表最终多核性能版本；后续需要按 `[B,H]` tile 扩展多核并完成 950 真机调优。

## 3. 输入

逻辑维度：`T` 为时间步，`B` 为 batch，`I` 为输入特征维，`H` 为隐藏维。

| 序号 | 名称 | 是否必选 | shape | dtype | 说明 |
| ---: | --- | --- | --- | --- | --- |
| 0 | `x` | 是 | `[T,B,I]` | FP16 | 时间主序序列特征 |
| 1 | `weight_input` | 是 | `[I,3H]` | FP16 | 输入侧 z/r/n 三组权重 |
| 2 | `weight_hidden` | 是 | `[H,3H]` | FP16 | 隐藏侧 z/r/n 三组权重 |
| 3 | `weight_att` | 是 | `[T,B]` | FP16 | 各时间步对当前目标的 attention score |
| 4 | `bias_input` | 否 | `[3H]` | FP16/FP32 | 输入侧偏置，dtype 必须等于状态 dtype |
| 5 | `bias_hidden` | 否 | `[3H]` | FP16/FP32 | 隐藏侧偏置，dtype 必须等于状态 dtype |
| 6 | `seq_length` | 否 | `[B]` | INT32 | 950 推荐路径，每个 batch 的有效长度 |
| 6 | `seq_length` | 否 | `[T,B,H]` | FP16 | 旧图兼容 mask；新图不应主动生成 |
| 7 | `init_h` | 否 | `[1,B,H]` | FP16/FP32 | 初始状态；缺省为 0，dtype 必须等于状态 dtype |

状态 dtype 由 `bias_input`、`bias_hidden`、`init_h` 中第一个存在的状态输入确定；都缺省时为 FP16。若多个状态输入同时存在，它们必须同 dtype。

## 4. 输出

七个输出 shape 均为 `[T,B,H]`，dtype 均等于状态 dtype。

| 序号 | 名称 | 含义 |
| ---: | --- | --- |
| 0 | `y` | 应用变长序列控制后的隐藏状态序列 |
| 1 | `output_h` | 兼容既有接口的隐藏状态序列；不是只返回最后一步 |
| 2 | `update` | 原始更新门 `z` |
| 3 | `update_att` | attention 调整后的更新门 `(1-attention)×z` |
| 4 | `reset` | 重置门 `r` |
| 5 | `new` | 候选隐藏态 `n` |
| 6 | `hidden_new` | 隐藏侧 candidate 线性结果 `gh_n`，尚未乘 reset gate |

`seq_length` 只控制 `y/output_h` 和下一步递推状态；五个训练中间输出仍记录该位置按 AUGRU 公式计算的门值。

## 5. 属性

| 名称 | 类型 | 默认值 | Ascend 950 首版约束 |
| --- | --- | --- | --- |
| `direction` | String | `UNIDIRECTIONAL` | 仅默认值 |
| `cell_depth` | Int | `1` | 仅 1 |
| `keep_prob` | Float | `1.0` | 仅 1.0 |
| `cell_clip` | Float | `-1.0` | 仅 -1.0 |
| `num_proj` | Int | `0` | 仅 0 |
| `time_major` | Bool | `true` | 仅 true |
| `activation` | String | `tanh` | 仅 tanh |
| `gate_order` | String | `zrh` | `zrh`、`rzh` |
| `reset_after` | Bool | `true` | 仅 true |
| `is_training` | Bool | `true` | true/false；七个输出始终存在 |

## 6. Shape、数值和异常约束

- 运行时 `T/B/I/H` 必须大于 0；首版不支持空 Tensor。
- 动态 shape 可进入编译图，但在运行时 tiling 阶段必须解析出合法正维度。
- `seq_length[b]` 推荐处于 `[0,T]`。小于等于 0 会使该 batch 全程保持初态；大于等于 `T` 等价于没有 padding。
- 输出舍入值不反馈到内部递推。当前 kernel 已禁用补偿路由，所有 Shape 使用 FP32/Cube；CPU Torch Golden 使用 FP64，GPU/XPU 三方入口使用普通 FP32 计算；不新增接口dtype，不改变验收阈值。FP16/FP32分段调用均不保证与整段调用逐位一致。通路规则和验收状态见详细设计第18.5节，历史包结果不能外推为当前候选全量通过。
- Ascend 950 验收使用绝对误差与相对误差联合判定，不要求逐 bit 相同。

## 7. 具体例子：用行为序列更新“跑鞋兴趣”

为了能手算，设 `B=1、I=1、H=1、T=4`。这里 `I=1` 只是示例简化；真实业务的 `I` 通常是几十或几百。用户依次浏览跑鞋、运动袜、手机，最后一个位置是 padding：

```text
x.shape = [4,1,1]
weight_att = [[0.9], [0.7], [0.1], [0.0]]
seq_length = [3]
init_h = [[[0]]]
```

权重和偏置会在算子内部得到原始更新门 `z≈0.6`，候选状态可近似理解为 `[0.8,0.7,-0.3,0.9]`。`z` 不是输入，因为它由 `x_t`、两组权重、偏置和上一隐藏态计算；需要观察时可读取输出 `update`。

```text
t=0: z_att=(1-0.9)×0.6=0.06, h≈0.752
t=1: z_att=(1-0.7)×0.6=0.18, h≈0.709
t=2: z_att=(1-0.1)×0.6=0.54, h≈0.245
t=3: 3 >= seq_length[0]，保持 h≈0.245
```

如果用户随后又产生一个动作，在线推理可将上次最后状态 `0.245` 作为下一次 `T=1` 调用的 `init_h`，并传入新动作特征与新的 attention。若候选目标从跑鞋换成手机，历史行为的 attention 会整体变化，通常应针对新目标重算整段历史，而不是只追加最后一步。

## 8. 与旧链路的兼容关系

| 场景 | 910B/910C 既有路径 | Ascend 950 路径 |
| --- | --- | --- |
| 无变长控制 | `DynamicAUGRU` | `DynamicAUGRU` |
| INT32 长度 | `RnnGenMaskV2` 后接 `DynamicAUGRU` | `DynamicAUGRU(seq_length=[B])` 内部判断 |
| 已物化旧 mask | FP16 `[T,B,H]` | 保留兼容输入，但不推荐新图使用 |

本算子已经支持直接连接 INT32 `seq_length`，因此新图不需要先物化 mask。若上游图仍含
`RnnGenMask/RnnGenMaskV2`，预期的图融合策略是把原始长度重新连接到 `DynamicAUGRU`：独占
mask 节点可删除，共享 mask 节点必须保留。但该图融合 pass 尚未迁入 `ops-nn-public`，不属于
本目录当前已实现能力。

## 9. 测试与验收入口

- 输入定制：`tests/assets/inputs.py`
- Torch 参考计算、精度比较、TTK CPU 插件及自测：`tests/golden/cpu_golden.py`
- Host 推导 UT：`tests/ut/op_host/test_dynamic_augru_infershape.cpp`
- 目录结构、运行方法和设备覆盖要求：[测试设计](DynamicAUGRU_Test_Design.md)

CPU Torch Golden 使用 FP64，Torch GPU/XPU 三方入口使用普通 FP32 计算，按公开 dtype 写回七输出。
TTK Promote 模式保留 CPU FP64 输出供三方比较；普通调用仍按公开 dtype 写回。
FP16/FP32 精度比较均使用 TTK 内置 `cross_check / L0`，需要配置 XPU 服务；不再使用自定义 isclose。
NaN 位置及 Inf 位置、符号必须一致。输入定制支持非对齐和命名 NaN/Inf 专项。

Host UT 验证生产推导函数，不能替代真机精度、内存和性能验收。
TTK Kernel 模式也不能替代整图 fusion-pass 验证。
