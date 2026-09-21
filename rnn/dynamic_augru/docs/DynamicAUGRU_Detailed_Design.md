# DynamicAUGRU 算子详细设计（Ascend 950）

当前转测整改：已交付 op_graph proto（双层去重宏）及独立 InferDataType 注册；dtype 由 def 的 `DTYPE_Y` 展开，TilingKey 不含状态 dtype。正式 CPU Golden 使用 Torch FP64 计算，GPU/XPU 三方入口保持普通 FP32，参考实现、NumPy I/O 桥接和 CPU 自测统一放在 `tests/golden/cpu_golden.py`。第 18 节中的 FP64 诊断和历史验收数据描述旧参考，不能作为新参考及当前修改的验收结果。当前 kernel 已移除旧补偿路由，全部 Shape 使用统一的官方 Matmul/regbase 路径，路径内采用局部补偿，递推保留单份 FP32 状态；SIMT 分支及未使用的补偿头文件已移除。第 18 节保留历史尝试记录，其中已删除的文件名和历史性能、精度数据不代表当前实现。当前执行方式见测试设计。

官方 API 默认 Tanh 基线已完成 390 条三方比对：379 条通过、11 条精度失败，执行与越界检查全部通过。
改用官方分段 Tanh 后，原 11 条失败输入回放中 6 条通过、5 条仍失败。
K=32 独立分段投影阶段，原 11 条失败输入中 9 条通过、2 条仍失败；另 30 条边界回归为 29 条通过、1 条新增退化。
状态减法局部 TwoDiff 阶段合计 40/41 通过，剩余 precision_boundary_19。
当前在同一 regbase 路径中采用短段投影补偿归并及近零 reset 重排。输入维度不超过 64 时，输入投影使用 K=8 分块，并通过官方 Tanh 恒等式及寄存器融合乘加计算候选激活前值；其余输入投影保持 K=16。隐藏投影保持 K=8，状态更新保留局部 TwoDiff。
2026-09-21 冻结基线已完成全量 390 条三方验证：390/390 精度及内存检查通过，2730 项输出全部通过 cross_check/L0。性能实测相对修复前寄存器融合版，耗时比几何平均增加 4.593%，短输入组增加 8.590%；性能优化尚未进行。
详细结果见[测试设计](DynamicAUGRU_Test_Design.md)。下述旧实现记录不代表当前实现精度通过。

> 历史记录（2026-09-09，dot2_gm.WmxjCK）：382正向精度/内存全部通过，21非法属性预期Host拒绝；
> 原阈值不变，2674输出全100%。当前12例性能测量进行中，现场同卡共享，尚无独占性能结论。
> 计算通路为Cube快速路径+双FP32补偿点积累计，见18.5、18.7；不包含18.6的UB缓存候选。
> 历史纯补偿/缓存/混合包证据分别保留，不能混用。

## 1. 文档信息

| 项目 | 内容 |
| --- | --- |
| 文档用途 | 算子详细设计专家评审 |
| 目标 SoC | Ascend 950 |
| 实现范式 | regbase / Ascend C |
| 算子名称 | `DynamicAUGRU` |
| 版本 | V1.4 |
| 日期 | 2026-09-04 |
| 实现目录 | `/home/huangpeng98/agent-use/ops-nn-public/rnn/dynamic_augru/` |

## 2. 设计结论

Ascend 950 新增独立的 regbase 前向实现，对外沿用既有图算子名 `DynamicAUGRU`。Kernel
直接支持 INT32 `[B]` 的有效序列长度，把旧链路中 `RnnGenMaskV2` 的有效位判断融合到状态
更新过程。当计算图直接传入 INT32 长度时，不再生成或搬运 FP16 `[T,B,H]` mask。为了兼容
已经物化 mask 的旧图，保留 FP16 mask 输入分支。这里的“融合”指 Kernel 内融合长度判断；
本仓库尚未实现自动改写旧图、删除 `RnnGenMaskV2` 节点的图融合 pass，详见第 11 节。

本版使用 1、4 或 28 个 AIC/AIV 混合任务组，按独立 batch 分核，小状态保留单组；batch 不小于 128 时最多使用 28 组，否则最多 4 组，并受设备可用核数限制。时间维递推
必须串行；输入投影只计算一次，隐藏投影和向量门计算逐时间步执行。FP32 精度修正及其
性能影响属于本轮验收范围，详见测试设计与修复日志。

本目录只交付算子定义、InferShape/InferDataType、Host tiling、950 Kernel、binary 配置、Golden
和测试用例。canndev 内部图融合 pass 使用的 `PatternFusionBasePass` API 与 `ops-nn-public`
公开接口不同，未直接复制或伪造进本仓库；因此“INT32 长度直连 Kernel”已经实现，而“整图
自动消除已有 `RnnGenMaskV2` 节点”是明确的后续集成边界。

## 3. 背景与算子作用

DynamicAUGRU 用 attention 调节 GRU 更新门，适合推荐和 CTR 场景中的目标相关用户行为建模。
设用户历史行为为 `x_t`，当前候选物品与该行为的相关度为 `a_t`。普通 GRU 先计算原始更新门、
重置门和候选状态；AUGRU 再使高相关行为更强地写入兴趣状态，低相关行为更多保留旧状态。

以“根据历史行为判断用户是否会点击跑鞋”为例：浏览跑鞋、运动袜、手机的 attention 可分别是
`0.9、0.7、0.1`。当原始更新门近似为 `0.6` 时，attention 调整后的保留系数分别为
`0.06、0.18、0.54`；跑鞋行为使状态明显更新，手机行为则更多保留既有运动兴趣。若
`seq_length=[3]`，第四个 padding 时间步直接保持第三步状态，不污染最终兴趣表示。

## 4. 范围与非目标

### 4.1 本版范围

- Ascend 950、ND、time-major、单向前向计算。
- FP16 的 `x/weight_input/weight_hidden/weight_att`。
- FP16 或 FP32 状态、bias、`init_h` 与七个输出。
- `zrh`、`rzh` 两种门排列。
- 无序列控制、INT32 `[B]` 长度、FP16 `[T,B,H]` 兼容 mask 三种模式。
- 可选的 input bias、hidden bias 和初始隐藏状态。
- 动态 shape 图接入及运行时确定 shape 的 tiling。

### 4.2 非目标

- 不实现 `DynamicAUGRUGrad`。
- 不新增 aclnn 两段式公开接口。
- 不支持双向、projection、dropout、cell clip 或非 tanh 激活。
- 不在本版完成多核性能优化或性能指标验收。
- 本轮不对 910B/910C 做测试；目标目录只声明 `ascend950`，canndev 中的旧平台实现保持不变。
- 不在本目录实现 canndev 图融合 pass；整图改写需在对应框架仓使用其公开接口另行集成。

## 5. 数学语义

### 5.1 变量和运算约定

`T` 是时间步数，`B` 是 batch 中的序列数，`I` 是输入特征数，`H` 是隐藏特征数。
它们是 shape 的轴长度；`t`、`b` 分别是从 0 开始的时间步、序列下标，`:` 表示取该轴全部元素。
下面按一个时间步、整个 batch 描述计算，除权重、bias 和 attention 外，中间结果均为 `[B,H]`，
尚未拆分的投影 `gx/gh` 为 `[B,3H]`。

| 变量 | Shape | 含义及接口对应关系 |
| --- | --- | --- |
| `x_t` | `[B,I]` | 当前时间步输入，即输入 `x[T,B,I]` 的 `x[t,:,:]` |
| `h_prev` | `[B,H]` | 上一时间步经序列控制后的隐藏状态；首步取 `init_h[0,:,:]`，缺省为 0 |
| `W_input` | `[I,3H]` | 输入权重 `weight_input`，将输入特征投影到三组隐藏特征 |
| `W_hidden` | `[H,3H]` | 隐藏权重 `weight_hidden`，将历史状态投影到三组隐藏特征 |
| `b_input`、`b_hidden` | 各 `[3H]` | 对应可选 `bias_input`、`bias_hidden`，沿 batch 轴广播；缺省时省略相应加法 |
| `gx`、`gh` | 各 `[B,3H]` | 输入侧、历史隐藏状态侧的线性投影结果，尚未经过激活函数 |
| `gx_z/gx_r/gx_n` | 各 `[B,H]` | `gx` 中分别用于更新门、重置门和候选状态的三段 |
| `gh_z/gh_r/gh_n` | 各 `[B,H]` | `gh` 中分别用于更新门、重置门和候选状态的三段 |
| `z` | `[B,H]` | 原始更新门，对应输出 `update`；经 attention 调整后控制旧状态保留比例 |
| `r` | `[B,H]` | 重置门，对应输出 `reset`，调节隐藏侧候选投影参与候选状态计算的程度 |
| `hidden_new` | `[B,H]` | 隐藏侧候选线性结果 `gh_n`，不是最终的新隐藏状态 |
| `new` | `[B,H]` | 经过重置门调节和 tanh 激活的候选隐藏状态 |
| `attention_t` | `[B]` | 输入 `weight_att[t,:]`；每条序列一个 attention 标量，沿隐藏轴广播 |
| `update_att` | `[B,H]` | attention 调整后的更新门，决定 `new` 与 `h_prev` 的混合权重 |
| `h_calc` | `[B,H]` | 根据门和 attention 算出的状态，尚未应用序列长度或 mask 控制 |
| `seq_length` | `[B]`（INT32 模式） | 每条序列的有效长度；`seq_length[b]` 决定第 b 条序列在哪些时间步更新 |
| `valid(t,b)` | 布尔标量 | 第 b 条序列在时间步 t 是否有效，同一判断用于全部 H 个隐藏特征 |
| `mask` | `[T,B,H]`（FP16 模式） | 同一 `seq_length` 输入位置传入的兼容 mask，用于逐元素状态选择 |
| `h_t` | `[B,H]` | 应用序列控制后的最终状态，写入 `y[t,:,:]` 和 `output_h[t,:,:]`，并传给下一步 |

`3H` 表示三段长度为 H 的结果拼接。`gate_order=zrh` 时物理段顺序为更新门、重置门、
候选状态；`gate_order=rzh` 时前两段交换，候选段始终在最后。公式下标 `z/r/n` 表示语义，
不随物理段顺序改变。

下面用 `@` 表示矩阵乘法，`*` 表示逐元素乘法；加减和激活函数也逐元素执行。
`sigmoid(v)=1/(1+exp(-v))`，对有限实数输出介于 0 和 1 之间；`tanh` 将有限实数映射到
-1 和 1 之间，浮点实现可能舍入到端点。公式使用纯文本，不依赖 LaTeX 渲染。

### 5.2 每个时间步的门和候选状态计算

对 `t=0,...,T-1`，使用当前输入 `x_t` 和上一状态 `h_prev`：

```text
# 输入侧投影：[B,I] @ [I,3H] -> [B,3H]；bias 沿 B 轴广播。
gx = x_t @ W_input + b_input
# 隐藏侧投影：[B,H] @ [H,3H] -> [B,3H]。
gh = h_prev @ W_hidden + b_hidden

# 两侧的 z 段相加后激活，得到每条序列、每个隐藏特征的原始更新门。
z = sigmoid(gx_z + gh_z)
# 两侧的 r 段相加后激活，得到重置门。
r = sigmoid(gx_r + gh_r)
# 保留隐藏侧候选线性结果，作为一个训练中间量输出。
hidden_new = gh_n
# r 在隐藏侧线性投影之后生效（reset-after），再结合当前输入生成候选状态。
new = tanh(gx_n + r * hidden_new)

# attention_t 每条序列一个标量；显式扩展为 [B,1]，向 H 轴广播。
# weight_att 在此直接使用，不再执行 sigmoid。
update_att = (1 - attention_t[:,None]) * z
# 混合候选状态和旧状态，此时尚未判断该时间步是否有效。
h_calc = new + update_att * (h_prev - new)
# 等价的数学表达：h_calc = (1 - update_att) * new + update_att * h_prev。
```

按本实现的门定义，`update_att=0` 时采用 `new`，`update_att=1` 时保留 `h_prev`。
当 attention 处于 `[0,1]` 时，attention 越大，旧状态的保留权重越小；若上游传入超出该
范围的 attention，公式仍直接计算，不能再解释为两个状态的凸组合。

### 5.3 序列控制和状态传递

未提供 `seq_length` 时，所有位置均采用 `h_t=h_calc`。INT32 长度模式在 Kernel 内按
每条序列判断，下面 `?:` 表示条件选择，而不是算术 mask 乘法：

```text
# 时间下标从 0 开始，例如有效长度为 3 时，仅 t=0、1、2 有效。
valid(t,b) = (t < seq_length[b])
# 有效步接受本次计算，无效步保持上一状态，整行 H 个特征一起选择。
h_t[b,:] = valid(t,b) ? h_calc[b,:] : h_prev[b,:]
```

兼容 mask 模式计算：

```text
# 在通常的有限值计算中，mask=1 选择本次状态，mask=0 保持旧状态。
# 这里是逐元素算术计算；NaN/Inf 的区别见下文。
h_t[b,:] = h_prev[b,:] + mask[t,b,:] * (h_calc[b,:] - h_prev[b,:])

# 两种模式最终均写回完整状态序列，并将本步状态用于下一步递推。
y[t,:,:] = h_t
output_h[t,:,:] = h_t
h_prev = h_t
```

以上是数学状态传递；实际 FP16/FP32 写回和隐藏 Matmul 输入转换按第 8.6、10.5 节执行。
七个输出均保留全部 T 个时间步，`output_h` 并非仅输出最终时间步。

`seq_length` 或 mask 只控制 `y/output_h` 及下一步递推状态。`update`、`update_att`、
`reset`、`new` 和 `hidden_new` 仍输出当前位置按公式计算的训练中间量。

浮点输入中的 NaN/Inf 不在 Host 侧拦截或归一化，按 Matmul 和 Ascend C 向量指令的 IEEE
非有限值语义参与运算。INT32 length 模式使用真实条件分支：无效时间步最终把 `h_prev`
写回 `y/output_h`，因此即使该步 `x` 或 attention 为 NaN/Inf，也不会污染递推状态；该步的
五个训练中间量仍反映实际计算结果。旧 FP16 mask 是算术选择，`mask=0` 不能承诺屏蔽 NaN，
因为 `0 × NaN` 仍为 NaN。这一区别属于既有接口语义，Golden 和专项用例均显式覆盖。

## 6. 接口设计

逻辑维度为 `T`（时间）、`B`（batch）、`I`（输入特征）和 `H`（隐藏特征）。完整 API
见 `DynamicAUGRU_API.md`。

### 6.1 输入摘要

| 名称 | Shape | Dtype | 必选 | 说明 |
| --- | --- | --- | --- | --- |
| `x` | `[T,B,I]` | FP16 | 是 | 时间主序输入 |
| `weight_input` | `[I,3H]` | FP16 | 是 | 输入投影权重 |
| `weight_hidden` | `[H,3H]` | FP16 | 是 | 隐藏投影权重 |
| `weight_att` | `[T,B]` | FP16 | 是 | attention score |
| `bias_input` | `[3H]` | FP16/FP32 | 否 | dtype 等于状态 dtype |
| `bias_hidden` | `[3H]` | FP16/FP32 | 否 | dtype 等于状态 dtype |
| `seq_length` | `[B]` | INT32 | 否 | 950 推荐输入 |
| `seq_length` | `[T,B,H]` | FP16 | 否 | 旧图兼容 mask |
| `init_h` | `[1,B,H]` | FP16/FP32 | 否 | 缺省为 0 |

状态 dtype 按 `bias_input -> bias_hidden -> init_h -> x` 的优先级推导。多个状态输入存在时
必须同 dtype；所有状态输入都缺省时输出为 FP16，不存在“无状态输入但推导为 FP32”的图接口组合。

### 6.2 输出摘要

七个输出均为 `[T,B,H]`，dtype 等于状态 dtype：

| 序号 | 名称 | 语义 |
| ---: | --- | --- |
| 0 | `y` | 应用序列控制后的隐藏状态序列 |
| 1 | `output_h` | 与旧接口兼容的完整隐藏状态序列 |
| 2 | `update` | 原始更新门 `z` |
| 3 | `update_att` | attention 调整后的更新门 |
| 4 | `reset` | 重置门 `r` |
| 5 | `new` | 候选隐藏状态 |
| 6 | `hidden_new` | 隐藏侧 candidate 线性结果 `gh_n` |

### 6.3 属性输入设计

除第 6.1 节的八个张量输入外，算子还接受以下十项属性。属性名称、类型、顺序和默认值
与 `op_host/dynamic_augru_def.cpp` 一致。它们全部为 OPTIONAL，省略时由框架补入默认值；
可选不代表支持任意值，Ascend 950 的实际支持范围由 Host `CheckAttributes` 校验。

| 索引 | 属性 | 类型 | 默认值 | 含义及当前 Ascend 950 行为 |
| ---: | --- | --- | --- | --- |
| 0 | `direction` | string | `UNIDIRECTIONAL` | 序列递推方向；只支持单向，不生成反向状态或双向拼接输出 |
| 1 | `cell_depth` | int | `1` | cell 深度配置；当前只接受 1，不在算子内堆叠多层 cell |
| 2 | `keep_prob` | float | `1.0` | dropout 保留概率；只接受 1.0，不执行 dropout |
| 3 | `cell_clip` | float | `-1.0` | 状态裁剪配置；只接受 -1.0，表示关闭裁剪 |
| 4 | `num_proj` | int | `0` | 隐藏状态 projection 配置；只接受 0，不启用额外投影层 |
| 5 | `time_major` | bool | `true` | 时间主序布局；只接受 true，x 为 `[T,B,I]`，七输出为 `[T,B,H]` |
| 6 | `activation` | string | `tanh` | 候选隐藏状态的激活函数；只接受 tanh，更新门和重置门仍使用 sigmoid |
| 7 | `gate_order` | string | `zrh` | 两组权重和 bias 中三段门投影的物理顺序；支持 zrh 和 rzh，候选段始终在最后 |
| 8 | `reset_after` | bool | `true` | 重置门在隐藏侧线性投影之后生效；只接受 true，即 `new=tanh(gx_n+r*gh_n)` |
| 9 | `is_training` | bool | `true` | 保留的训练标志；Host 读取并检查属性指针，true/false 均合法；Kernel 无训练/推理分支，始终计算并写回七输出 |

索引为从 0 开始的属性序号，不是张量输入序号。Host 依次读取索引 0～9；不支持的值
返回 `GRAPH_FAILED`，例如 direction=`BIDIRECTIONAL`、cell_depth=2、keep_prob=0.5、
cell_clip=0、num_proj=1、time_major=false、activation=`relu`、reset_after=false。
gate_order 除精确的 `zrh/rzh` 外也会被拒绝，例如 `ZRH` 或空字符串。属性类型由框架
接口约束，不应向 Host 传入类型不匹配的 RuntimeAttrs。

`is_training=false` 不会被该 Host 校验拒绝，也不会关闭五个训练中间量的计算或将七输出
改成仅输出 y。它不代表独立的推理优化路径。具体验证记录见测试设计中的新增属性专项。

支持值判断集中在 `op_host/dynamic_augru_tiling.cpp`，由实际 Host tiling 调用；错误日志
指出具体属性名。固定浮点属性使用精确比较，NaN/Inf 及偏离支持值的相邻浮点数均被拒绝。
错误类型由框架 schema 负责校验；bool 类型的 true/false 不应当作非法编码。

### 6.4 属性与张量、计算分支的关系

- `gate_order` 决定 `weight_input[I,3H]`、`weight_hidden[H,3H]` 和 bias `[3H]` 的切段
  解释。切换门序时，若要保持同一数学模型，必须同步交换这四个张量中存在的 z/r 段；
  仅修改属性字符串会改变计算。Host 将门序写入 tiling data，不为它新增 tiling key。
- `activation=tanh` 与 `reset_after=true` 固定第 5 节的候选状态公式；当前不通过属性切换
  其他激活或 reset-before 算法。
- `direction`、`cell_depth`、`num_proj`、`time_major` 限制当前单向、单 cell 深度、无额外
  projection、时间主序接口。普通输入投影 `x @ weight_input` 仍执行，不受 num_proj=0 禁用。
- `keep_prob=1.0`、`cell_clip=-1.0` 分别关闭 dropout 和裁剪，因此 Kernel 没有对应计算分支。
- 长度、mask、无序列控制三种模式由张量 `seq_length` 的存在性和 dtype/shape 决定，
  不是由这些属性选择。状态 dtype 由 bias/init_h/x 推导，也不是独立属性。

测试 CSV 的 `attributes` 字段中出现的 `seq_length` 列表用于覆盖同名张量输入的数据，
不属于 def 的十项属性。`T/B/I/H` 同样来自张量 shape，不属于属性输入。

一个显式传入全部默认属性的调用配置如下（纯文本示意）：

```text
张量：
    x=[T,B,I]，weight_input=[I,3H]，weight_hidden=[H,3H]
    weight_att=[T,B]
    bias_input/bias_hidden=[3H]（可选）
    seq_length=INT32 [B] 或 FP16 [T,B,H]（可选）
    init_h=[1,B,H]（可选）

属性：
    direction   = "UNIDIRECTIONAL"
    cell_depth  = 1
    keep_prob   = 1.0
    cell_clip   = -1.0
    num_proj    = 0
    time_major  = true
    activation  = "tanh"
    gate_order  = "zrh"
    reset_after = true
    is_training = true
```

省略这些属性应得到相同默认配置。编译 shape 含 -1 或 [-2] 时，属性约束仍然有效；
shape 未知不表示 time_major=false 或其他不支持的配置变为合法。

## 7. 总体架构

```mermaid
flowchart LR
    G[计算图] --> D[DynamicAUGRU OpDef]
    D -->|INT32 seq_length B| L[Kernel 内生成有效位]
    D -->|FP16 mask T,B,H| M[旧图兼容分支]
    L --> S[InferShape / InferDataType]
    M --> S
    S --> T[Host Tiling]
    T --> K{Tiling Key}
    K --> F16[FP16 State Kernel]
    K --> F32[FP32 State Kernel]
    F16 --> O[七个输出]
    F32 --> O
```

代码按 `ops-nn-public` regbase 方式组织：kernel 入口为 `op_kernel/dynamic_augru_apt.cpp`，直接
包含 `arch35/` 实现头文件；不生成 `dynamic_augru_apt.h`。

根目录 `CMakeLists.txt` 使用 `add_modules_sources` 接入仓库构建，限定
`SUPPORT_COMPUTE_UNIT=ascend950` 和 `SUPPORT_TILING_DIR=arch35`。四种可发布二进制组合由
`op_host/config/ascend950/dynamic_augru_binary.json` 声明：FP16/FP32 状态分别搭配 INT32
length 或 FP16 mask。无序列控制在运行时由同一组 length 二进制覆盖，tiling key 仍区分
none/length/mask 六条 Kernel 分支。

## 8. 全量执行路径

本节从计算图接入开始，描述 Host 校验、binary/tiling 选择、workspace 规划、Kernel 递推和输出
写回的完整流程。特别说明：INT32 length 路径是 `RnnGenMaskV2` 功能融合路径；FP16 mask 路径
只是消费预生成 mask 的兼容路径，不能据此认为上游 `RnnGenMaskV2` 节点已经被融合或删除。

### 8.1 三种序列控制路径

第 6 个可选输入在接口上仍名为 `seq_length`，Host 根据“是否存在、dtype、rank”确定实际语义：

| 路径 | 第 6 个输入 | `sequenceMode` | 两种 dtype 共用的普通路径 key | 状态选择 | `RnnGenMaskV2` 关系 |
| --- | --- | ---: | --- | --- | --- |
| 无序列控制 | 缺省 | 0 | 1000 | 所有时间步使用 `h_calc` | 不涉及 mask 算子 |
| INT32 length | INT32 `[B]` | 1 | 1001 | `t < length[b]` 时使用 `h_calc`，否则保持 `h_prev` | 有效长度判断已融入本 Kernel，不需要生成 `[T,B,H]` mask |
| 预生成 mask 兼容 | FP16 `[T,B,H]` | 2 | 1002 | `h_prev + mask × (h_calc-h_prev)` | 本 Kernel 只消费 mask；旧图中的 `RnnGenMaskV2` 仍可能单独执行 |

四个发布 binary 分别覆盖 FP16/FP32 状态与 INT32 length/FP16 mask 输入签名。第 6 个输入缺省时，
框架可匹配可选 length 签名的 binary，但 Host 下发的 普通路径 key 明确为 1000，Kernel 不读取
第 6 个输入。因此 binary 文件名中出现 `length` 不代表无序列控制路径执行了 length 判断。

### 8.2 端到端生命周期

```mermaid
flowchart TD
    A[计算图调用 DynamicAUGRU] --> B[OpDef 解析 8 输入 7 输出 10 属性]
    B --> C[InferShape 和 InferDataType]
    C -->|非法 shape| X[GRAPH_FAILED 不启动 Kernel]
    C --> D[运行时 binary 匹配与 Host tiling]
    D --> E{第 6 个输入}
    E -->|缺省| N[sequenceMode 0]
    E -->|INT32 B| L[sequenceMode 1]
    E -->|FP16 T B H| M[sequenceMode 2]
    E -->|其他 dtype 或 shape| X
    N --> K[组合状态 dtype 得到 tiling key]
    L --> K
    M --> K
    K --> P[生成两份 Matmul tiling 和 workspace 布局]
    P -->|属性 dtype 容量或溢出失败| X
    P -->|成功| Q[blockDim 1 启动 AIC AIV 混合 Kernel]
    Q --> R[一次计算全部 x 乘 W_input]
    R --> S[由 init_h 或 0 初始化双份状态]
    S --> T[按 t 串行递推]
    T --> U[每步计算 h_prev 乘 W_hidden]
    U --> V[逐 b 和 H tile 计算五个中间量及 h_calc]
    V --> W{sequenceMode}
    W -->|0| W0[result 等于 h_calc]
    W -->|1 且无效| W1[result 等于 h_prev]
    W -->|1 且有效| W2[result 等于 h_calc]
    W -->|2| W3[result 等于 h_prev 加 mask 乘差值]
    W0 --> Y[写七输出并更新下一步状态]
    W1 --> Y
    W2 --> Y
    W3 --> Y
    Y -->|还有时间步| T
    Y -->|t 等于 T| Z[返回七个 T B H 输出]
```

### 8.3 Host 侧执行步骤

1. **图接入**：OpDef 按固定顺序接收 4 个必选输入、4 个可选输入、7 个输出和 10 个属性，
   所有 tensor 格式为 ND，只注册 Ascend 950 AICore 实现。
2. **静态推导**：InferShape 校验已知维度关系并把七个输出推导为 `[T,B,H]`；InferDataType 按
   `bias_input -> bias_hidden -> init_h -> x` 选择状态 dtype。动态未知维可继续传播，真正运行时
   必须解析为正的 `T/B/I/H`。
3. **运行时校验**：Host tiling 再校验实际 rank、shape、必选输入 FP16 dtype、状态输入与七输出
   dtype 一致性，以及单向、time-major、tanh、reset-after 等属性约束。任一条件失败即返回
   `GRAPH_FAILED`，不会进入正常 Kernel 执行。
4. **分支编码**：根据第 6 个输入选择 none/length/mask，根据输出选择 FP16/FP32 状态；
   `gate_order` 和三个可选状态输入的存在性写入 tiling data，不额外扩张 tiling key。
5. **资源规划**：生成 `[T×B,I]×[I,3H]` 和 `[B,H]×[H,3H]` 两份 `TCubeTiling`，计算四段
   512 Byte 对齐的用户 workspace，并按 UB 容量得到 `tileHidden`。所有 workspace 乘法先做
   `uint64_t` 溢出检查。
6. **下发**：序列模式 0/1/2 生成 1000–1002，补偿路径加 10000；状态 dtype 由 def profile 生成的 `DTYPE_Y` 选择，设置
   `blockDim=1`、local memory、workspace size 和完整 tiling data，然后启动 binary release Kernel。

### 8.4 Kernel 公共主路径

Kernel 入口先取得用户 workspace，再根据 tiling key 实例化 `DynamicAUGRUBase<half>` 或
`DynamicAUGRUBase<float>`。`Init` 只绑定 tiling 标记为存在的可选 GM 地址，并初始化 UB buffer；
`Process` 在 Host 指定的 1～4 个 AIC/AIV 组上执行；小状态保留单组：

1. 一次性计算 `x × weight_input`，若 `bias_input` 存在则在 Matmul 中加偏置，结果以 FP32
   `[T×B,3H]` 保存到 `inputProjection`。
2. 若 `init_h` 缺省，把初始状态置 0；否则读取 `[1,B,H]` 并转 FP32。仅维护 `stateFp32`，
   同时供向量递推和 hidden Matmul 使用。隐藏权重及可选 bias 在本次调用中仅转换一次为 FP32。
3. 对 `t=0..T-1` 严格串行：先计算 `stateFp32 × weightHiddenFp32`，可选加
   FP32 `bias_hidden`，把 FP32 `[B,3H]` 结果写入 `hiddenProjection`；关闭 HF32 截断模式。
4. 对每个 batch、每个 `H` tile，按 `zrh/rzh` 选择 z/r gate 偏移，计算
   `update/reset/hidden_new/new/update_att`，再得到未施加序列控制的 `h_calc`。
5. 按 8.5 节执行 none/length/mask 三选一状态选择，得到最终 `result`。
6. 把 `result` 同时写到 `y`、`output_h` 和下一时间步状态；把五个训练中间量写到其各自输出。
   每步末尾同步后再进入下一个时间步。

### 8.5 三条 Kernel 状态选择分支

三条路径都先完整计算门值、中间量和 `h_calc`，差异只发生在最终状态选择：

```text
none:
    result = h_calc

INT32 length:
    batchValid = (t < seq_length[b])
    result = batchValid ? h_calc : h_prev

FP16 pre-generated mask:
    result = h_prev + mask[t,b,:] * (h_calc - h_prev)
```

- **none**：Kernel 不绑定、不读取第 6 个输入。
- **INT32 length**：每个 `(t,b)` 直接读取一个 INT32 长度并计算布尔有效位，不申请 mask
  workspace，也不产生 `[T,B,H]` GM mask；这是 `RnnGenMaskV2` 功能真正融入算子的路径。
- **预生成 mask**：每个 H tile 从 GM 读取 FP16 mask、转为 FP32 后做算术混合。这条路径仍承担
  mask 的 GM 读流量；若 mask 来自上游 `RnnGenMaskV2`，该算子仍然存在并已经执行。
- 序列控制只改变 `result`、`y/output_h` 和后续递推状态；`update/update_att/reset/new/hidden_new`
  始终输出当前位置按公式得到的值。
- INT32 length 使用条件覆盖，无效步即使当前 `x/attention` 含 NaN/Inf，`y/output_h` 也可保持
  `h_prev`；预生成 mask 是算术选择，`mask=0` 不能隔离 `0×NaN`。

### 8.6 状态 dtype、可选输入与输出写回分支

| 分支项 | 执行行为 |
| --- | --- |
| `bias_input` 缺省/存在 | 缺省时 input Matmul 不设置 bias；存在时加 `[3H]` 状态 dtype bias |
| `bias_hidden` 缺省/存在 | 缺省时 hidden Matmul 不设置 bias；存在时每个时间步加 `[3H]` bias |
| `init_h` 缺省/存在 | 缺省时以 0 初始化；存在时读取 `[1,B,H]` |
| `gate_order=zrh/rzh` | z/r offset 分别为 0/1 或 1/0；candidate offset 始终为 2 |
| FP16 输出 | 未舍入 `result` 写 `stateFp32`；仅七个外部输出按 FP16 舍入，不反馈舍入结果 |
| FP32 输出 | 七输出及 `stateFp32` 直接写 FP32，不再生成 FP16 状态副本 |

七个输出的完成条件相同：对全部 `t/b/H tile` 写回完毕后 Kernel 返回。正常 Host 路径保证
workspace 非空且 tiling key 属于六个合法值；Kernel 仍对空用户 workspace 做防御性提前返回。

### 8.7 计算图层面的三种接入结果

```text
新 950 图（推荐，功能已融合）：
seq_length[B] ─────────────────────────────> DynamicAUGRU length path

旧图兼容（没有发生节点融合）：
seq_length[B] -> RnnGenMaskV2 -> mask[T,B,H] -> DynamicAUGRU mask path

未来图融合 pass 的目标：
seq_length[B] -> RnnGenMaskV2 -> DynamicAUGRU
        重写为 seq_length[B] -> DynamicAUGRU length path
```

当前仓库实现并验证了前两种 Kernel 接入；第三种图改写尚未实现。即使 FP16 mask 兼容路径运行
成功，也只能证明 mask 消费兼容，不能作为 `RnnGenMaskV2` 节点已消除的证据。

## 9. Host 设计

### 9.1 OpDef 注册

`dynamic_augru_def.cpp` 使用 `OpDef + OP_ADD` 注册输入、输出和属性，只添加 `ascend950`
AICore 配置，并通过：

```cpp
ExtendCfgInfo("opFile.value", "dynamic_augru_apt")
```

绑定 kernel 文件。输入/输出统一为 ND，支持动态 rank/shape 编译入口。

### 9.2 Shape 与 dtype 推导

InferShape 校验以下关系，并把七个输出都设置为 `[T,B,H]`：

- required 输入 rank 必须依次为 3、2、2、2；
- `weight_input=[I,3H]`，`weight_hidden=[H,3H]`；
- `weight_att=[T,B]`；
- bias 为 `[3H]`；
- INT32 长度为 `[B]`，兼容 mask 为 `[T,B,H]`；
- `init_h=[1,B,H]`。

未知 rank/维度在图编译阶段传播为 `-2/-1`；运行时 tiling 必须拿到正的 `T/B/I/H`。

### 9.3 属性校验

950 首版只接受：

```text
direction=UNIDIRECTIONAL
cell_depth=1
keep_prob=1.0
cell_clip=-1.0
num_proj=0
time_major=true
activation=tanh
reset_after=true
gate_order in {zrh,rzh}
```

`is_training` 不改变输出个数，七个输出始终存在。

### 9.4 平台信息

Tiling prepare 从平台读取 AIC/AIV core 数、UB 大小、UB block size 和 vector register size，
并确认 SoC 为 Ascend 950。实现不复用 910 平台常量。

### 9.5 Tiling key

| 状态 dtype | 序列模式 | Key |
| --- | --- | ---: |
| FP16 | 无 | 1000 |
| FP16 | INT32 length | 1001 |
| FP16 | FP16 mask | 1002 |
| FP32 | 无 | 1000 |
| FP32 | INT32 length | 1001 |
| FP32 | FP16 mask | 1002 |

两种状态 dtype 共用上表 key；补偿算法 key 在上表基础上加 10000。kernel 使用 `DTYPE_Y`，避免在 key 重复编码 dtype。
`gate_order` 与可选输入存在性写入 tiling data，不额外扩张 key 数量。

### 9.6 Matmul tiling

Host 生成两份 `TCubeTiling`：

| 投影 | A | B | C | 逻辑 shape |
| --- | --- | --- | --- | --- |
| input projection | FP16 `x` | FP16 `W_input` | FP32 | `[T×B,I] × [I,3H]` |
| hidden projection | FP32 state | 一次转换后的 FP32 `W_hidden` | FP32 | `[B,H] × [H,3H]` |

input bias 若存在则使用状态 dtype；hidden bias 转 FP32 后复用。两份 Matmul 当前
`SetDim(1)` 生成一份每核 tiling，由 Kernel 显式设置各核 GM 行起点和实际 `SetTail`；
input 的最大每核 M 为 `ceil(T*B/C)`，hidden 为 `ceil(B/C)`。FP32 hidden Matmul
显式 `SetHF32(false, 0)`。

### 9.7 Workspace

用户 workspace 依次划分为：

```text
inputProjection : T × B × 3H × sizeof(float)
hiddenProjection: B × 3H × sizeof(float)
stateFp32       : B × H × sizeof(float)
weightHiddenFp32: H × 3H × sizeof(float)
biasHiddenFp32  : 3H × sizeof(float)，仅 bias_hidden 存在时分配
```

前四段起始地址按 512 Byte 对齐，bias 紧接隐藏权重；最终用户 workspace 也按 512 Byte 对齐；框架 workspace 在此
基础上增加 32 MiB 系统区。所有乘法在 Host 侧使用溢出检查。

### 9.8 UB tile

每个 `H` tile 需要 10 份 FP32 临时向量、2 份状态 dtype 向量和 2 份 FP16 向量。Host 使用
UB 的 3/4 预算估算 `tileHidden`，按 FP32 vector 元素数向下对齐，并以对齐后的 `H` 为上限。
尾块通过实际 `count=min(tileHidden,H-h)` 搬运，支持非 32/64/128 对齐的隐藏维。

## 10. Kernel 设计

### 10.1 入口与模板分发

`dynamic_augru_apt.cpp` 注册 `KERNEL_TYPE_MIX_AIC_1_1` 入口，1000/1001/1002 三个 key
只区分序列控制方式，输出类型由 def 的 `DTYPE_Y` 决定。所有 shape 均进入
`DynamicAUGRUBase<DTYPE_Y>`，没有 SIMT 分流。Host 结构和注册仍保留两份 Matmul tiling，
输入投影与循环投影均执行官方 Cube Matmul。

### 10.2 执行顺序

```mermaid
sequenceDiagram
    participant MM as AIC Matmul
    participant V as AIV Vector
    participant WS as GM Workspace
    MM->>WS: 一次性计算 x×W_input [T×B,3H]
    V->>WS: 初始化 stateFp32，隐藏权重/bias 一次转换为 FP32
    loop t = 0..T-1
        MM->>WS: 官方 FP32 Matmul h_prev×W_hidden [B,3H]
        V->>V: z/r/new/update_att
        V->>V: length 或 mask 条件更新
        V->>WS: 写七输出及下一步 FP32 状态
    end
```

`B*H >= 4096 && B >= 4` 时按 batch 分配 AIC/AIV 组：`B >= 128` 最多 28 组，
其他情况最多 4 组，均不超过平台实际可用数；小状态使用单组。大 batch 不再要求长序列
才扩大分核。
对 core `c`、组数 `C`，batch 所有权为 `[floor(B*c/C), floor(B*(c+1)/C))`，输入投影
按展平 `T*B` 行使用同样的划分；不存在跨核的同一样本状态更新。core 0 负责一次性权重/bias
转换，全部组参加 `SyncAll()` 后消费输入投影和状态。循环投影读取预先转换的 FP32 权重。
每核以实际行数设置两个 Matmul 的尾部，
支持 B 不能整除 C。`T` 维仍严格串行，每步阶段同步后才进入下一步。

### 10.3 UB 临时区

10 个 FP32 tile 依次复用为 `gateX、hiddenNew、hPrev、update、updateAttention、reset、
candidate、tmp、result、mask`。状态 buffer 和 half buffer 用于 FP16/FP32 状态搬运与输出转换。

### 10.4 门序

`zrh` 时 z/r/n 的 gate index 为 0/1/2；`rzh` 时为 1/0/2。权重与 bias 的最后一维按照该
顺序切片，不对原 tensor 做重排。

### 10.5 状态精度

- 两种输出 dtype 均把未舍入 `result` 保存到 `stateFp32`，下一步向量计算及 hidden Matmul
  直接消费 FP32 状态；FP16 仅是外部输入/输出的存储格式，不再决定内部每步量化。
- FP16 输出：只在写七输出时舍入。FP32 输出：直接写回。
- 输入投影与循环投影均使用官方 Matmul API。循环投影使用 FP32 状态和预转换的
  FP32 权重，显式调用 `SetHF32(false, 0)`，避免 HF32 截断尾数。
- Matmul C、sigmoid、tanh 和其余向量中间量均为 FP32。
- 门计算调用官方 `Sigmoid`、`Tanh`；候选状态的 `gx + reset * gh` 与
  状态更新的 `candidate + update_att * (previous - candidate)` 使用官方
  `Reg::FusedMulDstAdd`，与当前 toolkit 的 `Fma` 内部使用同一寄存器指令。
- `Tanh` 显式选择官方 `TanhAlgo::SUBSECTION_COMPENSATION`：近零区使用分段多项式，
  避免默认指数公式中 `exp(2x) - 1` 的相消。该配置使用官方 FP32 regbase 实现，
  不引入自定义高低位状态、软件矩阵乘法或 SIMT 分支。
- 输入投影每 K=16、循环投影每 K=8 调用一次官方 Matmul，每段 `End` 后用官方
  Add/Sub/Compare/Select 做标准 Kahan 归并。bias 作为最后一个累加项，在丢弃残差之前加入，
  避免点积先舍入再加 bias 的二次舍入。两个投影共用 `AccumulateProjectionPartial`。
  输入投影按本核 batch 行数切块，复用循环开始前空闲的临时缓冲；每个 core 独占输出行。
  TilingKey、分核规则和 tiling 路径不变，Host 为 sum/correction 增加两个按 512 字节对齐的
  `[B,3H]` FP32 临时缓冲（约 `24*B*H` 字节），与 partial 放在 state workspace 之前。
  Host/Kernel 必须成套更新。更短点积和向量归并增加调用、同步与 GM 读写成本。
- reset 激活前值 `s` 位于 `[-1,1]` 时，候选状态激活前值按
  `(gx + gh/2) + (gh/2)*Tanh(s/2)` 计算，等价于 `gx + Sigmoid(s)*gh`。
  官方分段 Tanh 保留 sigmoid 偏离 1/2 的小量，避免先把 reset 舍入到单份 FP32 后再乘 gh。
  该区间外保留原表达式；重排产生 NaN 时也保留原表达式，维护非有限值传播。
  仍输出官方 Sigmoid 的 reset 值，不维护手写激活近似式。
  `hPrev` 临时参与该计算后，在 DMA 载入真实状态前显式执行 `V_MTE2` 同步。
- 状态更新仅对 `previous - candidate` 使用局部 TwoDiff：以官方 `Add/Sub` 恢复该减法
  的 FP32 残差，再用官方寄存器 FMA 将 `update_att * residual` 加到原结果上。
  残差及 Compare 掩码保存在寄存器中，不占用随后 DMA 载入 sequence mask 的
  `halfBuffer`。补偿结果为 NaN 时，官方 `Select`
  保留原表达式结果，以保持非有限值传播。该处理不保证其他 FP32 运算无舍入误差。
- Kahan 归并、候选激活前值和 TwoDiff 状态更新分别集中在三个 `__simd_vf__` 函数内，
  使用官方 `Reg` API，只在链首加载输入、链尾写出结果，减少中间 UB 读写和独立向量调用。
  Kahan、TwoDiff 的独立加减顺序不重排、不改为 FMA；只有原有 FMA 使用融合指令。
  候选计算从 `hPrev` 临时 tile 读取 `s/2`，以 `abs(s/2) <= 0.5` 判定中心区间，
  与原 `abs(s) <= 1` 边界一致；NaN/Inf 回退逻辑不变。
  `Sigmoid` 与配置为 `SUBSECTION_COMPENSATION` 的 `Tanh` 仍调用官方 LocalTensor API。
- 不维护自定义 tanh 近似式，不保存跨时间步高低两部状态，不恢复旧补偿路由或 SIMT 分支。


这是 2026-09-08 经用户确认的数值语义修正：旧版每步 FP16 状态往返会放大初始舍入差异。
新旧版本不保证逐位一致；尤其 FP16 `output_h` 作为下一次调用的 `init_h` 会在调用边界量化，
拆分调用不保证与一次完整序列逐位等价。输入输出 shape、dtype、属性与精度验收阈值均不变。
Host workspace 字段已由 `stateFp16Offset` 改为 `weightHiddenFp32Offset`，新 Host/Kernel 必须成套部署。

### 10.6 同步与数据一致性

- 当前 arch35 / Ascend 950（3510）的 `PIPE_V` 与 `PIPE_V` 同步由硬件保证，
  连续 LocalTensor 向量 API 之间不额外插入 `PipeBarrier<PIPE_V>()`。
  依据 CANN 9.2.0-beta.2 [核内同步关键特性](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/API/ascendcopapi/docs/zh/api/SIMD-API/basic_api/sync_control/intra_core_sync/key_features.md)
  的“硬件保证的同步”说明；该结论不推广到其他架构。
  当前 AscendFx toolkit 的 `asc/impl/basic_api/kernel_reg.h` 中，3510 的
  `PipeBarrierImpl<PIPE_V>()` 本身为空操作；删除调用属于代码清理，不构成运行时提速。
- 若 Scalar 与 Vector 读写同一存储并存在依赖，应按方向使用 `V_S` / `S_V`
  event（或满足编译器自动同步条件），不能用 `PIPE_V` barrier 代替。
  当前显式标量读取仅访问只读的 attention、sequence length GM 输入，
  不消费 Vector 产生的 UB 结果；向量 API 的标量参数不等同于 Scalar 读写 UB。
- 输入投影、状态初始化、每次隐藏投影和每个时间步末尾使用 `SyncAll()`。
- `MTE2_V` 保证 GM 读完成后向量流水开始消费。
- `V_MTE2` 保证复用 `gateX/gateH` 前，前一次向量消费已经完成。
- `V_MTE3`、`MTE3_V` 和 `MTE3_MTE2` 保证写回、类型转换和下一步读取的先后关系。

该同步约束是递推正确性的组成部分，不能作为普通性能冗余直接删除。

## 11. RnnGenMaskV2 功能融合与整图集成边界

### 11.1 “融合”分为两个层次

| 层次 | 具体工作 | 本仓库状态 |
| --- | --- | --- |
| Kernel 功能融合 | DynamicAUGRU 直接读取 INT32 长度，在状态更新时判断时间步是否有效，省去显式 mask | 已实现 |
| 计算图改写 | 找到旧图中的 mask 生成节点，把 DynamicAUGRU 的输入改接到原始长度，并在满足条件时删除生成节点 | 尚未实现 |

因此，“支持 INT32 长度输入”和“自动消除旧图中的 RnnGenMaskV2 节点”是两项不同能力。
注册 DynamicAUGRU 的 length 输入签名不会自动触发后者。

### 11.2 RnnGenMaskV2 的作用及被融合的计算

在本文讨论的旧长度控制链路中，RnnGenMaskV2 将每条序列的有效长度展开成时间步和隐藏
特征上的有效位。省略生成节点的其他输入后，逻辑关系如下：

```text
输入长度：length[B]，INT32
输出 mask：mask[T,B,H]，FP16

对每个 t、b、h：
    mask[t,b,h] = 1，当 t < length[b]
    mask[t,b,h] = 0，当 t >= length[b]

同一个 (t,b) 的有效位沿 H 轴重复。
```

旧链路先将 mask 写入 GM，再由 DynamicAUGRU 读取并参与状态选择：

```text
result = h_prev + mask[t,b,:] * (h_calc - h_prev)
```

950 length 分支把上述有效位判断直接放进 DynamicAUGRU Kernel：

```text
valid = (t < length[b])
result[b,:] = h_calc[b,:]，当 valid 为 true
result[b,:] = h_prev[b,:]，当 valid 为 false
```

代码对应 `op_kernel/arch35/dynamic_augru_base.h` 中的 `batchValid` 判断和状态选择。
这不是在 DynamicAUGRU 内部再次调用 RnnGenMaskV2，也不是先在内部生成完整 mask。
被融合的是“由长度生成有效位，并据此选择状态”的计算；输入投影、隐藏投影和门计算仍执行，
五个训练中间量仍输出，不能理解为无效时间步的全部计算都被跳过。

### 11.3 三种实际接入关系

```text
关系 A：长度直连，当前已支持

length[B] ----------------------> DynamicAUGRU
                                  sequenceMode=1
                                  Kernel 内执行 t < length[b]

该链路不需要 RnnGenMaskV2，也不分配或读写完整 mask[T,B,H]。


关系 B：旧 mask 链路，当前兼容支持

length[B] -> RnnGenMaskV2 -> mask[T,B,H] -> DynamicAUGRU
                                           sequenceMode=2
                                           读取 mask 做算术状态选择

生成节点仍然存在且执行；DynamicAUGRU 不会自行删除它。


关系 C：把旧图 B 自动变成 A，当前尚未实现

图融合 pass 匹配旧链路
    -> 找回原始 length
    -> 将 DynamicAUGRU 的 seq_length 输入改接为 INT32 length[B]
    -> 检查 mask 是否还有其他消费者
    -> 满足删除条件时移除 RnnGenMaskV2
```

接口中的 `seq_length` 是同一个可选输入位置：传 INT32 `[B]` 时表示长度，传 FP16
`[T,B,H]` 时表示已经生成的 mask。Kernel 根据 Host 下发的 `sequenceMode` 解释该输入，
不会从任意 FP16 mask 反推出原始长度。

### 11.4 收益和语义边界

对于原本单独生成、仅供 DynamicAUGRU 消费的 mask，改成长度直连后，可以省去 mask
生成节点的执行和完整 mask 的 GM 写入、读取。FP16 mask 本身占 `2*T*B*H` 字节；INT32
长度输入占 `4*B` 字节。这是张量逻辑大小，不代表全部 workspace 或实际总访存量。

如果 mask 还有其他消费者，只能省去 DynamicAUGRU 对它的读取；生成节点及其输出存储仍需
保留，不能宣称整图已消除 mask 生成开销。

对于由长度生成的 0/1 mask，在有限值且无中间溢出的数学计算中，两条路径表达相同的状态
选择意图；浮点执行不保证逐位一致。遇到 NaN/Inf 时更不能宣称无条件等价：旧路径中的
`0 * NaN` 仍为 NaN，而 length 分支在无效步直接写回 `h_prev`。因此图改写必须明确采用
950 的长度控制语义，并验证非有限值边界，不能把任意 mask 输入都替换成长度输入。

### 11.5 待实现图融合 pass 的策略

下表是后续实现要求，不是当前已具备的自动改写行为：

| 输入图 | 950 目标处理 |
| --- | --- |
| `length -> DynamicAUGRU` | 保持 INT32 长度直连，不插入 mask 节点 |
| `length -> RnnGenMask(V2) -> DynamicAUGRU` 且 mask 独占 | 校验生成节点语义和形状匹配后恢复长度连接；满足删除条件时删除生成节点 |
| mask 还有其他消费者 | 只改接 DynamicAUGRU 的输入，保留生成节点及其他消费者的连接 |
| 任意外部 mask 或无法确认来源的 mask | 保留 FP16 mask 分支，不推测原始长度 |
| 没有 `seq_length` | 不改变图，继续使用 `sequenceMode=0` |

非 950 平台应沿用原有插入/复用 mask 逻辑。节点删除还需处理数据边、控制依赖和共享关系。
canndev 中基于内部 `PatternFusionBasePass` 的原型属于另一代码树，不能作为本仓库已经交付
图融合的依据，也不能直接放入使用公开 `PatternFusionPass` API 的 `ops-nn-public`。

### 11.6 验证能证明什么

现有 length/mask Kernel 用例可以验证输入分支、状态保持、七输出精度和非有限值行为，
但不会证明上游生成节点已经被自动改写或删除。

后续图融合验收必须同时检查改写后的图结构和执行结果，覆盖长度直连、独占 mask、共享
mask、无法匹配的 mask、非 950 平台、可选 bias/init_h 组合、七输出映射以及 NaN/Inf 边界。
独占场景应确认生成节点被删除；共享场景应确认节点保留且其他消费者连接完整。

## 12. 异常处理

Host tiling 对 null context、非法 rank/shape、不支持 dtype/属性、输出 dtype 不一致、
Matmul tiling 失败、workspace 整数溢出和 tiling buffer 容量不足均返回 `GRAPH_FAILED`。
Kernel 只绑定 tiling 标记为存在的可选输入，避免对空地址建立有效访问路径。

`seq_length` 不做强制截断：值 `<=0` 自然得到全无效序列，值 `>=T` 自然等价全长。这与
`t < seq_length[b]` 语义一致。

Host 不因浮点输入包含 NaN/Inf 而失败。Kernel 不主动清洗非有限值；精度验收要求 NPU 与
Golden 的 NaN 位置、Inf 位置及 Inf 符号完全一致，有限位置继续使用常规 rtol/atol。

## 13. 兼容性与限制

- 对外算子名、输入顺序、属性和七输出顺序保持兼容。
- FP16 `[T,B,H]` mask 分支仅用于旧图兼容；950 新图应传 INT32 `[B]`。
- `output_h` 仍是完整 `[T,B,H]` 序列，不改为最终时刻 `[1,B,H]`。
- 当前单 block 实现以功能正确为目标，大 shape 的性能和 workspace 占用需后续专项优化。
- 当前目标仓库没有图融合 pass；TTK kernel 测试只能验证算子直接接收 length/mask 的行为，
  不能证明整图节点改写，后续实现 pass 时必须增加独立图 UT。

## 14. 文件清单

| 模块 | 文件 |
| --- | --- |
| 构建接入 | `CMakeLists.txt` |
| OpDef | `op_host/dynamic_augru_def.cpp` |
| Shape/dtype 推导 | `op_host/dynamic_augru_infershape.cpp` |
| 公共属性校验、平台解析、注册和入口（预留 910B/910C 迁移） | `op_host/dynamic_augru_tiling.cpp` |
| 公共枚举、属性和 CompileInfo | `op_host/dynamic_augru_tiling.h` |
| 950 tiling 策略 | `op_host/arch35/dynamic_augru_tiling_arch35.cpp` |
| Tiling data | `op_host/arch35/dynamic_augru_tiling_arch35.h` |
| 950 binary 配置 | `op_host/config/ascend950/dynamic_augru_binary.json` |
| Kernel 入口 | `op_kernel/dynamic_augru_apt.cpp` |
| Kernel 主体 | `op_kernel/arch35/dynamic_augru_base.h` |
| 状态模板别名 | `op_kernel/arch35/dynamic_augru_fp16.h`、`dynamic_augru_fp32_output.h` |
| 图融合 | **未包含**；canndev 内部 API 原型保留在 canndev 工作树，需按公开 API 重写 |
| API | `docs/DynamicAUGRU_API.md` |
| Torch FP64 CPU Golden、FP32 GPU 参考、TTK 插件及 CPU 自测 | `tests/golden/cpu_golden.py` |
| 输入定制 | `tests/assets/inputs.py` |
| Host 推导 UT | `tests/ut/op_host/test_dynamic_augru_infershape.cpp` |

## 15. 风险与后续项

| 风险/后续项 | 影响 | 当前措施 |
| --- | --- | --- |
| FP32 单核性能不足 | 大 shape 吞吐受限 | 按独立 batch 使用最多 4 组；小状态保持单组，实测新旧性能 |
| FP16 Matmul 累加顺序差异 | 近零值相对误差被放大 | Golden 用 FP32 中间量；验收联合使用 rtol/atol |
| 目标仓库未实现图融合 pass | 上游已有 mask 节点不会被本目录自动消除 | 按公开 API 重写 pass，并补独占/共享 mask 与可选输入 op_graph UT |
| 大 shape workspace 增长 | 可能影响图级内存规划 | Host 溢出检查；后续考虑 input projection 分段 |
| 旧 mask 路径长期维护 | 增加分支复杂度 | 标记为兼容路径，新图统一 INT32 length |
| mask 算术选择不能屏蔽 NaN | padding 状态可能出现 NaN | 文档明确语义；推荐 INT32 length 分支 |
| 安装器独立加载 opsproto 时 ACL 符号未闭包 | 默认共享库预检报 `aclsysGetVersionNum` 未定义 | 安装进程仅预加载同 Toolkit 的 `libacl_rt.so` 完成真实 RTLD_NOW 校验；未使用 `--force`；后续应在公共构包链修正链接依赖 |

## 16. 专家评审关注点

1. `update_att=(1-attention)×z` 是否与现网 DynamicAUGRU 语义一致。
2. padding 后保持上一状态、但仍输出五个中间量是否满足训练图契约。
3. 所有状态输入缺省时推导 FP16 是否符合既有 dtype 规则。
4. 图融合 pass 是否作为后续独立改动，以及公开 API 下的共享 mask 保留策略是否可接受。
5. 1～4 组 batch 分区的尾部/同步是否通过自验，精度和性能是否分别提供真实结果。
6. 两种输出 dtype 是否都保留 FP32 内部递推、隐藏权重是否只转换一次，以及 FP16 调用边界的舍入影响是否明确。
7. NaN/Inf 透传规则，以及 INT32 length 与 FP16 mask 在非有限输入下的差异是否满足契约。

## 17. 构建、安装与验证边界

- 已在 CANN 9.2.0 `V100R001C12B096` 上完成 Host、四种 Ascend 950 Kernel 和独立 run 包构建；
  run 包为仓库 `build_out/cann-ops-nn-customize_linux-x86_64.run`，SHA-256
  `f53323c6bb9012035a15929c38dc0566d7ca30473e6a6a9a1e09aebf12a2d675`。
- 包已安装至 `/home/huangpeng98/AscendFresh/cann-9.2.0/opp/vendors/customize_nn`。安装器独立
  `dlopen` opsproto 时缺少 ACL runtime 依赖闭包，仅对安装进程预加载同 Toolkit 的
  `libacl_rt.so` 后完成 RTLD_NOW 校验并安装成功；未使用 `--force`。安装 staging 与目标目录
  内容一致，目标目录只多安装器生成的 `scripts/uninstall.sh`。
- 真机测试前清除了 `LD_PRELOAD` 和 `ASCEND_CUSTOM_OPP_PATH`，启动 TTK 前加载该 Toolkit；日志
  确认从上述 `customize_nn` 读取 ops-info。设备为 `Ascend950DT_9574 V120`。
- 迁移后结果：基础 4/4、泛化 200/200、非对齐及 NaN/Inf 专项 48/48 全部 PASS；七输出共
  1764 项均为 100%，内存检查共 2016 项均为 `OK`。pytest 14/14、两批 TTK `--validate`
  200/200 和 48/48 也已复跑通过。这些是历史批次记录，执行产物不随源码交付。
- 这些结果验证了 Kernel 直接接收 INT32 length 与 FP16 mask 兼容路径；目标仓库仍未包含图融合
  pass，因此不能据此声称已验证整图 `RnnGenMaskV2` 节点消除，也未形成性能结论。

## 18. 2026-09-09 高精度补偿候选（验收进行中）

### 18.1 数值问题与参考边界

原五个超大用例的失败涉及长序列舍入误差放大。独立 FP64 诊断发现，NPU 和原 FP32
Golden 都会漂移；同一 CPU 样本仅改变 batch 分组，也可能超原阈值。因此正式参考现在
独立以 FP64 计算全序列，最后转换为约定的输出 dtype。它不读取 NPU 中间状态，
也不模拟 Kernel 的补偿步骤。输入、公式、shape、比较函数和所有容差均不改变。

FP64 是参考计算的精度，不是新增接口 dtype，也不是设备原生 FP64 能力声明。
直接 double 算术在当前 AICore 编译探针上被拒绝，设备候选采用两个 FP32 保存更多有效位。

### 18.2 每个内部数值的表示

```text
WideFloat = { hi: FP32, lo: FP32 }
表示的数值约为 hi + lo
hi：主要有效位
lo：高部舍入后丢失的低位补偿
```

`WideAdd` 用 TwoSum 恢复加法舍入项；`WideMul` 用显式 FMA 恢复高部乘积误差，
再加入高低部交叉项。sigmoid/tanh 内部的 exp 使用 ln(2) 区间缩减及 13 阶多项式，
整个过程保留高低两部，不能先得到单个 FP32 exp 再把它扩展成两部。
这提高的是有效位数，**不等同于完整 IEEE FP64，也没有扩大 FP32 的指数范围**。

| 中间量 | 逻辑 shape | 候选内部存储 |
| --- | --- | --- |
| 输入投影 gx | [T,B,3H] | 每元素两个 FP32 |
| 隐藏投影 gh | [B,3H] | 每元素两个 FP32 |
| 递推状态 | [B,H] | 每元素两个 FP32 |
| z/r/n/update_att | 每步 [B,H] | SIMT 寄存器中的高低两部 |
| 七个外部输出 | [T,B,H] | 原 FP16/FP32，输出转换不反馈到内部递推 |

两个输出 dtype 都只在公开输出处舍入；将 `output_h` 再作为一次新调用的 `init_h`
仍会在调用边界丢失低部，因此 FP16 和 FP32 分段调用都不承诺与整段逐位一致。
length 的条件选择、mask 的算术混合和 `RnnGenMaskV2` 融合边界不变。

### 18.3 候选实现与资源

代码为 `op_kernel/arch35/dynamic_augru_compensated{,_math}.h`。纯补偿历史包按原六个key
分发 `RunCompensated<half/float>`；最新混合版本补偿key改为原key加10000，见18.5。
补偿通路使用SIMT点积，不是第10节的Cube矩阵乘；该分支为AIV_ONLY。
`B*H>=4096 && B>=4` 时采用平台可用 AIV 数量
（本机56），小状态保留单核。所有阶段对核c都固定使用
`[floor(B*c/C), floor(B*(c+1)/C))` 这一batch区间；同一样本的可变状态不跨核传递。

初版按投影/状态线性元素分别分核，在case45的t1读取到了init_h旧状态；
只有写fence时仍失败。当前对跨VF交换的workspace显式volatile读写并保留fence，
结合上述样本所有权和核内流水完成屏障消除此问题。不是只增加全核同步次数。
这些修改不改变数学公式，单例及本轮最新包的336个正向用例均已通过。

前三段 workspace 分别为 `T*B*3H*8`、`B*3H*8`、`B*H*8` 字节，起点按512字节
对齐；当前暂保留旧隐藏权重/bias预留区，末尾对齐后另加32MiB系统区。
SIMT 无动态 UB 需求，Host `SetLocalMemorySize(0)`；不能沿用旧版整块UB申请，
否则会与编译器的共享内存预留一起超过设备上限而启动失败。

### 18.4 当前证据

基础4例和原5失败例在隔离包 `/tmp/dynamic_augru_wide_host.ExeeQd` 上均已通过，
七输出100%、内存通过；该包完整50例为49 PASS/1 FAIL。
case45(T512,B661,I256,H64)已在新包 `/tmp/dynamic_augru_wide_owned.WktW4u` 上单例通过。
新包原286正向+新增50=336正向全量通过，七输出2352项均100%、336内存PASS、0 SKIP；
21个非法属性均验证为Host预期拒绝，未执行Kernel。独立审计日志为
`dynamic_augru_owned_full336_verification_20260909.log` 和
`dynamic_augru_owned_invalid21_verification_20260909.log`。随后性能实测显示六大例耗时
2.411～6.979秒，明显慢于原FP32多核版本，纯补偿方案因此不作为最终交付，见18.5。
历史包结果不能代替本轮最新包的全量结果；不覆盖历史结果、不安装候选。
历史执行产物不随源码交付；当前测试方法见 [测试设计](DynamicAUGRU_Test_Design.md)。

### 18.5 混合精度通路（自hybrid版本沿用的分发策略）

Host在 `op_host/arch35/dynamic_augru_tiling_arch35.cpp` 依据实际运行shape选择计算算法。
以下条件满足任意一项时使用FP32内部状态/Cube快速通路；其余采用双FP32补偿通路：

```text
T <= 4
H <= 128
H <= 256 且 T <= 128
H <= 512 且 T <= 32
H <= 768 且 T <= 16
```

这是保守的经验调度域，不是对任意权重、任意T的误差上界证明。
不读取case名称，不改变数学公式，不按路径放宽阈值；两条路径都对独立FP64参考
执行相同dtype的七输出全元素验收。边界用例是补充，不能替代原大例。

| 项目 | Cube快速通路 | SIMT补偿通路 |
| --- | --- | --- |
| tiling key | 两种 dtype 共用 1000～1002 | 对应快速key加10000 |
| key尾数 | 0:none、1:INT32 length、2:FP16 mask | 相同 |
| gx/gh/状态每元素 | 4字节FP32 | 8字节高低两部 |
| Kernel类型 | MIX_AIC_1_1 | AIV_ONLY |
| 大状态核数 | 最多4组AIC/AIV | 可用AIV，本机56 |
| 动态UB | 原Cube/vector UB | hybrid为0；当前DMA版32KiB，见18.8 |

当前冻结包 `/tmp/dynamic_augru_hybrid.G5KyPu/vendors/customize_nn`，没有安装。
基础4+新增边界26先行通过；随后原336+边界26的362正向全部精度/内存PASS，
2534输出100%、0 FAIL/0 SKIP，21非法属性均验证具体Host预期拒绝、未执行Kernel。
证据 `dynamic_augru_hybrid_full362_verification_20260909.log` 和
`dynamic_augru_hybrid_invalid21_verification_20260909.log`。本地28项PASS。
该包60例性能最终只完成14例后主动停止，剩46未测；后续候选见18.6～18.8。

### 18.6 历史核内状态缓存候选（未采用）

混合版本的H1024超大例实测约20秒，说明SIMT补偿路径性能仍需优化。
后续候选 `cached.sjicIf` 尝试让同一核的线程协作把单个样本状态的hi/lo搬到8KiB UB，
隐藏投影的全部列复用此快照，避免点积每个k反复volatile读取相同GM状态。
每列的k顺序、WideMul/WideAdd和非线性补偿均不变；填充后、下一样本覆盖前分别做线程屏障。

H<=1024使用缓存，H>1024完整回退原GM补偿路径，不截断H；GM状态仍volatile读取，
同batch固定核所有权不变。Host补偿分支动态UB改为8192字节，保留编译器共享内存余量，
不能重新申请整块UB。Cube分支、workspace字节数、精度分发域和阈值不变。

此候选50例设备验证通过，但性能探针出现超时，后续撤去；细节见18.7。
旧hybrid.G5KyPu的383功能通过不能外推到它。

### 18.7 补偿点积累计版本（已验证冻结包）

缓存候选50个基础/边界/非有限用例通过，但case22在性能采集中出现超时/NO_OUTPUT；
同输入关闭性能采集后的3次执行均OK，末次七输出100%。现场还有其他账户同卡任务，
目前不能确定超时归因，也不能保证独占性能对照。缓存暂不并入本候选，原证据保留。

当前包 `dot2_gm.WmxjCK` 使用与hybrid相同的GM volatile读写、固定样本所有权、
VF阶段屏障，补偿分支动态UB仍0；没有18.6的UB缓存或线程屏障。
仅点积改用 `WideDotAccumulator {sum, correction}`：

```text
product = state.hi * weight
product_error = fma(state.hi, weight, -product) + state.lo * weight
next_sum = sum + product
addition_error = TwoSum恢复的加法舍入残差
correction += addition_error + product_error
sum = next_sum
点积结束：把sum和correction归一化为WideFloat，再加bias
```

输入点积两操作数都是FP16，每项乘积在FP32可精确表示，因此product_error为0。
隐藏点积仍保留FMA乘积误差和状态低部；不是普通FP32点积。
不同归一化时机会改变低位结果，不承诺与原补偿版逐位相同；非线性和递推仍使用原
WideAdd/WideMul。独立CPU1200个K1～2048点积最大绝对误差约9.7e-12，不能替代设备验收。
原公式、阈值、输入和独立FP64参考不变。当前包先验50例，再完成382正向精度/内存PASS、
2674输出100%、21非法属性预期Host拒绝，0 SKIP；本地30项PASS。
证据 `dynamic_augru_dot2_gm_full382_verification_20260909.log` 和
`dynamic_augru_dot2_gm_invalid21_verification_20260909.log`。
功能验收后12例性能全部完成，七输出及内存通过；原10例快速路径相对历史Cube基线
耗时比几何均值0.9934，但H1024的FP32/FP16仍分别14.111/20.283秒。
证据 `dynamic_augru_dot2_gm_perf12_verification_20260909.log` 和
`dynamic_augru_dot2_gm_perf_comparison_20260909.log`。共享设备观察值不当作独占性能承诺，
补偿路径性能目标尚未满足。

### 18.8 DMA分块投影（当前源码，功能与性能验证完成）

`dynamic_augru_tiled_projection.h` 使用M16/N128/K32：M为同核batch行数，N为3H投影列，
K为I或H归约轴；并非改变算子T/B/I/H。输入和权重通过二维DataCopyPad搬到UB，
最多16行复用同一权重块。UB预留32KiB，实际源4KiB、权重8KiB、累计16KiB。
GM stride使用字节，UB stride使用32字节块，并扣除有效行字节数向32上取整的长度。
有效m/n/k决定访问范围，尾部padding不参与计算。

跨K块保存未归一化sum/correction，逐k累加顺序及末尾加bias与18.7一致；
非线性、递推、固定batch核所有权、workspace和shape分发策略不变。
MTE2/V事件及VF阶段完成屏障用于搬运/计算衔接；GM输出继续volatile写及fence。
超出DMA参数范围的I/H完整回退原GM路径，不能截断stride。

隔离包 `dot2_dma.pG891W` 已构建，本地32项通过；58例设备批次首例发生超时/NO_OUTPUT后
主动停止，退出130，不代表58例完成。T7/B19/H1023与T17/B897/I33/H513单例重放均通过。
随后pc1重跑58例全部精度/内存PASS。原case23单次诊断约1.794秒。

当前冻结候选 `dma512.dgYxMQ` 保持上述tile尺寸，将128线程改为512线程，
thread%128选择列，thread/128选择起始行，每次行号加4；每个元素仍只有一个线程拥有，
逐k累加顺序不变。原case23精度/内存通过、同参数单次诊断约0.716秒。
本地33项通过；同冻结包完整390正向精度/内存PASS、2730输出100%，21非法属性预期Host拒绝，
共411项功能验证完成、0 SKIP。原五失败及旧状态读取case45均在本包全量通过。
证据 `dynamic_augru_dma512_full390_verification_20260909.log` 与
`dynamic_augru_dma512_invalid21_verification_20260909.log`。
功能完成后60例正式性能也全部精度/内存PASS，420输出100%、0 FAIL/0 SKIP，
采用pc1/run3/warmup=true/task-prof=true；前面的run1诊断不替代此正式结果。

| 同参数性能对照 | 历史补偿版 | 当前DMA512 |
| --- | ---: | ---: |
| case28，FP16，T128/H512（hybrid基线） | 11.741s | 0.600s |
| case23，FP32，T64/H1024（dot2_gm基线） | 14.111s | 0.717s |
| case22，FP16，T64/H1024（dot2_gm基线） | 20.283s | 0.921s |

原10例快速路径相对历史Cube耗时比几何均值1.0024，范围0.9848～1.0406；
其中原6大例变化为-0.2484%～+0.0819%，基本持平。小例最大变化18.350→19.095us，
不隐藏该波动。60例中36例Cube、24例补偿；补偿实测范围138.373～920.994ms。
这些是共享设备上的观察值，不是独占条件下的性能保证，也不证明任意shape/权重的误差上界。
50新增超大例没有完整旧Cube性能基线，不能虚构其相对原Cube的加速比。
最终证据见测试设计21.13；当前结论来自本冻结包自己的完整验证，没有沿用旧包PASS。
