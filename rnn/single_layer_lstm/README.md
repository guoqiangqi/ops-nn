# SingleLayerLstm

## 产品支持情况

| 产品                                                     | 是否支持 |
| :------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                   |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                  |    ×     |
| <term>Atlas 推理系列产品</term>                          |    ×     |
| <term>Atlas 训练系列产品</term>                          |    ×     |

仅注册 `ascend950`。kernel 中的向量运算链依赖 dav_3510 的同管线硬件互锁，在 A2/A3 上需要在每两个链式向量运算之间插入 `PipeBarrier<PIPE_V>`，否则会得到错误数值；`SingleLayerLstmCube::SplitB` 的 L1 到 L0B 分形参数在 2 字节与 4 字节操作数下也不是同一套。因此向后移植是另一份实现，而不是增加一个芯片配置项。

## 功能说明

- 算子功能：单层、单方向 LSTM 前向。整条时间轴的递推在**一次 kernel 下发**内完成：隐层权重 `W_hh^T` 常驻 L1，状态 `h` 与 `c` 常驻 UB，`h_t` 由 L0C 经 UB 反馈回 L1，全程不落 GM。输入投影 `x @ w[0:I]` 不依赖 `h`，因此被提到时间循环之外，对全部时间步一次算完。

- 输入输出 shape：输入 `x` 为 (T, B, I)，八个输出均为 (T, B, H)。

- 计算公式（门序为 `gate_order` = "ifjo"，即 `w` 与 `b` 的列依次为 i、f、j、o）：

  $$
  \begin{bmatrix} \hat{i}_t \\ \hat{f}_t \\ \hat{j}_t \\ \hat{o}_t \end{bmatrix}
  = \begin{bmatrix} x_t & h_{t-1} \end{bmatrix} w + b
  $$

  $$
  i_t = \sigma(\hat{i}_t),\quad f_t = \sigma(\hat{f}_t),\quad j_t = \tanh(\hat{j}_t),\quad o_t = \sigma(\hat{o}_t)
  $$

  $$
  c_t = f_t \odot c_{t-1} + i_t \odot j_t,\quad \mathrm{tanhc}_t = \tanh(c_t),\quad h_t = o_t \odot \mathrm{tanhc}_t
  $$

  其中 $\sigma$ 为 sigmoid，$\odot$ 为逐元素乘。

## 张量契约

- `w` 是**融合权重** `[I+H, 4H]`，前 `I` 行是输入权重，后 `H` 行是**已转置的**隐层权重。后半正是递推侧 cube 需要的操作数，kernel 通过一次指针偏移读取，不做任何拷贝或转置。调用方若持有 PyTorch 形态的 `weight_hh [4H, H]`，需要每层每次前向转置一次；`aclnnLSTM` 的分派分支已代为完成。

- `y` 与 `output_h` 是同一个量。两者都在原型中声明，kernel 从同一份缓冲写出。

- `i`、`j`、`f`、`o`、`tanhc` 是**五个独立张量**，不是一个 `[T, B, 4H]` 打包缓冲。这使门序错排在接口层面不可表达：打包缓冲内的错误置换会得到平滑且看似合理的结果，下游不会报告。

- 五个存档输出**总是被写入**，与是否训练无关。调用方分配输出缓冲，框架不清零，因此 kernel 跳过某个输出等于返回该段内存中的原有内容——这与「返回零」不是一回事。

## 约束

- 数据类型：`float32` / `float16` / `bfloat16` 三种都实现，每种一个二进制（kernel 以 `DTYPE_X` 读取宽度）。**三种的算术全部是 fp32**，调用方的宽度只出现在两处：相 A 的 `x` 与 `w[0:I]` 以该宽度直接进 cube（cube 本就以 fp32 累加，把 fp16 扩成 fp32 是精确变换，只会让 L1 占用翻倍而结果不变），以及相 C 的八个输出以 `CAST_RINT` 窄化写回。两者之间——递推、`c` / `h` 状态、四个 workspace 缓冲——一律 fp32。

  相 B 在 fp16 / bf16 下**同样是 fp32**，这是本设计唯一一处刻意付出的代价。Mmad 的两个操作数必须同宽，若 `W_hh^T` 取窄宽度，`h_{t-1}` 每一步都要经该宽度回写一次，误差沿 T 累积（bf16 只有 8 位尾数）。保持 fp32 使递推状态不被舍入，代价是进入 sweep 前多一趟加宽，以及相 B 的片上预算在任何 dtype 下都按 fp32 字节计。真机实测印证了这一点：T 从 4 增到 128，fp16 的相对误差稳定在 4e-4 附近，没有随步数增长。

- `b` 在三种组合里都是 `DT_FLOAT`。它是唯一不随 `x` 变宽度的输入：它经偏置表进入 cube，而偏置表只接 fp32；`[4H]` 足够小，在 aclnn 层转换一次的代价低于在相 A 的握手里插入一轮跨核加宽。`aclnn_lstm.cpp` 的 `PrepareBias` 之后做这次转换。
- `input_size` 的对齐**随 dtype 变**，`hidden_size` 的**不变**。C0 是 32 **字节**，所以分形宽度在 fp32 下是 8 个元素、在 fp16 / bf16 下是 16 个。`input_size` 是相 A 的 K 轴，也是调用方宽度唯一到达 cube 的地方，因此它在窄类型下必须是 16 的整数倍。`hidden_size` 由相 B 与整个 epilogue 决定，而那两处在任何 dtype 下都是 fp32，所以它始终只要求 8 的整数倍——epilogue 中每一次跨步 UB 搬运都以 32 字节块表述行距，8 个 float 恰为一块，不足一块的行距无法表达，第 0 行正确、其后全错。`batch` 无此约束，由 kernel 内精确处理。
- `hidden_size` **没有上限**。递推 GEMM 的 K 轴与 N 轴都做了 tiling，相 A 的 N 轴同样如此，且三处常驻都在装不下时降级为流式而不是拒绝：四个门装不进 L1 时按 `[kChunk, nChunk]` 从 GM 逐块搬入；`h_{t-1}` 的 `[mBlk, H]` 装不进 L1 时改由 workspace 里的 `hAll` 逐块读取（该缓冲本就为反向而写）。因此没有任何片上缓冲的占用随 `hidden_size` 增长。K 轴的分块**不改变数值**：各 k 块的部分和一直留在同一个 fp32 L0C 累加器里，第 0 块用 `MmadPlain` 播种、其余用 `MmadAccum` 累加，全部 k 块算完后只 drain 一次。

  fp16 / bf16 且权重转为流式时，`W_hh^T` 的 fp32 副本落在 workspace 的 `[H, 4H]` 区域，由全网格的 AIV 协同写出、一次 `SyncAll` 发布——每次 launch 一次栅栏，不是每个时间步一次，这正是持久化设计所依赖的区分。整网格共用一份副本，不按 cluster 复制，否则 workspace 会重新引入一个 `hidden_size` 上限。
- 相 A 在 2 字节操作数下有**两条实测边界**，机理都未查明，`op_host/arch35/single_layer_lstm_budget.h` 的 `capL0C` 与 `capM` 注释里有完整数据表，`tests/ut/op_host/test_single_layer_lstm_budget_tiling.cpp` 有对应断言。其一是 L0C 分块**上限减半**（128 KB，而 fp32 是 256 KB）。这是实测边界，机理未查明：在 Ascend950PR_9599 上，fp16 在 160 KB 的 L0C 分块通过、168 KB 起报 AICORE error 171（"A multi-bit ECC error occurs when fixpipe reads L0C"），而 fp32 在 224 KB 通过。同一分块下只有窄类型出错，因此"照抄 fp32 会选的分块"并不足够——`input_size` 为 16 时两者选中的分块相同，仍只有窄类型出错。代价是 fp16 / bf16 的相 A 每趟 cube 少一半时间步。其二是 M 轴本身上限为 1024（`capM`），且这一条**不是**前一条换个说法：87 KB 的 L0C 分块在 M=1360 时报同一个 AICORE error 171，而 112 KB 与 160 KB 在更小的 M 下通过；同一形状换成 fp32 操作数（L0C 分块逐字节相同）则通过。N 轴 tiling 之前这条边界不可见，因为单个门必须整块装进 L0C，M 自然被压住了。
- `direction` 仅支持 `UNIDIRECTIONAL`，`gate_order` 仅支持 `ifjo`。不支持的取值**被拒绝而非忽略**：被静默忽略的非默认值会训练出一个似是而非的错模型，而拒绝只需一条错误信息。
- 递推按 batch 行切分，`rowsPerBlock` 必须整除 `batch`。这是唯一没有跨 cluster 依赖的轴。
- cluster 数上限为 16，低于 ascend950 的 36 个 AIC。32 cluster 的 MIX 配置在真机上被观测到间歇性挂死，两个互不相关的 kernel 均复现，原因未诊断；挂死后需要 device reset。该上限应与那次挂死的诊断结论一并调整，而不是因为芯片核数更多就调高。

## 接口

**本算子不新增任何对外接口。** 它是一个 L0 算子，由既有的 `aclnnLSTM` 在内部按 SoC 与能力分派：

```
aclnnLSTM
  ├─ ascend950 且 fp32/fp16/bf16 且 单向 且 batchSizes 为空  ->  l0op::SingleLayerLstm  (本算子)
  └─ 其余                                          ->  l0op::DynamicRNN       (现状，一字不改)
```

因此本目录没有 `op_api/aclnn*.h`、没有 `docs/acl*.md`、没有 `op_graph/`、没有 `framework/`——与 `rnn/single_layer_lstm_grad` 的形态一致。`op_api/single_layer_lstm.{h,cpp}` 只是 `aclnnLSTM` 调用本算子用的 L0 包装。

多层、双向与不定长序列（PackedSequence）不在本算子原型内，而在 aclnn 层按 (层, 方向) 逐节点组合——`aclnnLSTM` 驱动 `DynamicRNN` 也是这样做的。把它们放进原型意味着在一个「设计前提是不存在跨 cluster 依赖」的 kernel 里加一层循环。

**反向不新增。** `rnn/single_layer_lstm_grad` 的 `SingleLayerLstmGrad` 已注册 `ascend950` 并已有 arch35 kernel；本算子的八个输出正是它的输入，不需要任何 reshape。

## 验证状态

### 主机侧 UT（CANN 9.1.0，x86 主机）

```sh
bash build.sh -u --ophost --ops=single_layer_lstm --soc=ascend950
```

**`--soc=ascend950` 不能省。** 不带它时 CMake 传 `-UASCEND_COMPUTE_UNIT`，本目录
`CMakeLists.txt` 里 `SUPPORT_COMPUTE_UNIT "ascend950"` 匹配不上，于是
`op_host/arch35/single_layer_lstm_tiling.cpp` 根本不参与编译，`IMPL_OP_OPTILING` 没有注册，
`ExecuteTiling` 拿到一个空函数指针后段错误。那不是算子的缺陷，是编译配置没选中 arch35。

| 项 | 结果 |
| :-- | :-- |
| 主机侧 tiling：2 个接受形状 + 6 个拒绝形状 | 通过，8 个用例 |
| 主机侧 tiling：fp16 / bf16 接受，各一条 | 通过，2 个用例 |
| 主机侧 tiling：`input_size` 对齐随 dtype 变、`hidden_size` 不变 | 通过，2 个用例 |
| 主机侧 tiling：窄 `b`、输入 dtype 不一致，各一条拒绝 | 通过，2 个用例 |
| 主机侧 InferShape：输出形状 + 秩拒绝 | 通过，2 个用例 |
| 片上预算与拒绝，4 字节与 2 字节两种宽度各跑一遍（`tests/ut/op_host/test_single_layer_lstm_budget_tiling.cpp`） | 通过，3 个用例 |
| kernel 相 A（输入投影）对双精度参考，H=64 与 H=8 两个形状 | 通过，最差 8.7e-08 |

合计 **19/19** 主机侧 + **2/2** kernel（需要 `--soc=ascend950`，见本节开头）。

### `hidden_size` 覆盖（真机，`Ascend950PR_9599`）

H 轴 tiling 之后按「走到哪条调度」分组取形状，逐个对 CPU 上 float64 的 `torch._VF.lstm` 比对
（相对误差 = `max|y - ref| / max|ref|`，输入先按目标 dtype 量化再算参考值）：

| 调度 | 形状 | fp32 | fp16 | bf16 |
| :-- | :-- | :-- | :-- | :-- |
| 全常驻，单列块 | T=8 B=8 I=32 H=64 | 3.2e-07 | 3.8e-04 | 2.8e-03 |
| K/N 分块，权重仍常驻 | T=8 B=8 I=32 H=176 | 4.8e-07 | 3.7e-04 | 2.9e-03 |
| 权重流式（L1 放不下四个门） | T=8 B=8 I=32 H=512 | 7.3e-07 | 4.2e-04 | 2.8e-03 |
| 权重流式 | T=8 B=8 I=32 H=1024 | 1.4e-06 | 3.1e-04 | 2.5e-03 |
| 每步多轮跨核（大 batch 收窄 nChunk） | T=4 B=256 I=32 H=256 | 4.3e-07 | — | 3.2e-03 |
| `h_{t-1}` 也转流式 | T=2 B=1024 I=32 H=2048 | 1.8e-06 | 3.9e-04 | 3.1e-03 |

窄类型的误差不随 `hidden_size` 增长（H 从 176 到 2048，fp16 停在 3e-04 量级、bf16 停在 3e-03），
与它不随 T 增长是同一件事：中间量全是 fp32，只有输入与输出各量化一次。合计 43 个形状全部通过，
其中包含 8 / 16 / 24 / 40 等不是 16 倍数的 `hidden_size`——那些形状的最后一个列块只有 8 列，
走的是窄类型逐行搬运的那条分支。

### 三方（TTK，NPU / CPU float64 golden / GPU torch）

`ttk e2e`，20 个形状覆盖上表全部四种调度，判据由 TTK 按 dtype 选：fp32 走 `cross_check`（三方
比对，GPU 腿是 `gpu-20101` 上的 xpu_server），fp16 / bf16 走 `mix_tolerance`（两方）。

| 项 | 结果 |
| :-- | :-- |
| 20 个形状 × 8 个输出 | 通过，20/20 |
| 其中 fp32 七条走三方 `cross_check` | 通过，mare 0.001 ~ 0.003 ulp |

把 `--compare cross_check` 强加到窄类型上时，bf16 的 mare 为 6.3 ~ 19.3 ulp、越过该判据 5.0 的
门限，fp16 也不达标，而同一判据下 GPU 腿通过；mere 与 rmse 两项在两种窄类型下都远在门限内
（约 0.6 ~ 1.0 与 0.03 ~ 0.04），且 mare 不随 `hidden_size` 增长。这一项**不是** H 轴 tiling
带来的：H=64 那一档的 kernel 路径与改动前逐条指令相同（单列块、三处全常驻），mare 同样是 9.7。
它是「相 A 与输出走窄宽度、相 B 走 fp32」这一取舍在逐元素最大相对误差上的表现，此前没有用
`cross_check` 量过窄类型，所以没有记录在案。

真机三类型前向精度（`tests/st` 的直接下发通路，对 CPU 上 float64 的 `torch._VF.lstm`）：

| 形状 | fp32 | fp16 | bf16 |
| :-- | :-- | :-- | :-- |
| T=8 B=16 I=32 H=64 | 2.3e-07 | 3.6e-04 | 3.1e-03 |
| T=32 B=64 I=128 H=128 | 3.8e-07 | 5.1e-04 | 3.9e-03 |
| T=4 B=8 I=16 H=32 | 1.6e-07 | 4.5e-04 | 3.2e-03 |

窄类型的误差停在输入量化的量级（fp16 一个 ulp 约 4.9e-04，bf16 约 3.9e-03）而不随 T 增长——T=4 / 32 / 128 三档误差持平。这正是相 B 保持 fp32 要证明的事。`hidden_size` 取 8 / 24 / 40 / 56（是 8 的倍数但不是 16 的倍数）在两种窄类型下均通过，印证 `hidden_size` 的对齐规则确实没有随 dtype 变。

### 真机（`Ascend950PR_9579`，28 AICORE，CANN 9.1.0）

全部经由 `aclnnLSTM` 调用，即本算子实际被使用的那条路径。

| 项 | 结果 |
| :-- | :-- |
| 分派：`T=64 B=32 I=64 H=64` | 走 `SingleLayerLstm`（msprof `op_statistic`，MIX_AIC 1 次 362.410 us） |
| 回落：`H=256`（当时超出 L0B 上界） | 静默回落 `DynamicRNN`，**不是报错**。此行是 H 轴 tiling 之前的观测：H=256 现在由本算子承接，回落条件因此变了，但「回落是静默的」这一点没变 |
| 精度：8 个形状，`I` 16--1024、`H` 32--256、`T` 2--32 | 0.4x--1.2x（对主机顺序 fp32 累加），跨分派边界无台阶 |
| `train=0` 与 `train=1` | 结果逐位相同，都走 `SingleLayerLstm` |
| 多层 `L` = 1 / 2 / 3 | `SingleLayerLstm` 分别被下发 1 / 2 / 3 次（`op_statistic` 的 `Count` 逐一对上），精度 0.7x--1.1x |
| `batchFirst = true`，`L` = 1 / 2 | 同样每层一次，精度 0.6x--1.2x |

### 性能对照

两侧都经由 `aclnnLSTM`，只换装的包：一个把分派强制关掉（一律走 `DynamicRNN`），一个是本
算子。**因此两侧的辅助算子完全相同**（同一份 `PrepareWeightTrans` / `PrepareBias` / `Slice`），
比值是 kernel 对 kernel 的。每轮 = `GetWorkspaceSize` + 执行 + 同步，预热后 20 轮均值。

| 形状 | `DynamicRNN` | `SingleLayerLstm` | 比值 |
| :-- | --: | --: | --: |
| `T`=16 (B=32 I=64 H=64) | 128.8 us | 90.3 us | 1.43x |
| `T`=64 | 419.6 us | 296.1 us | 1.42x |
| `T`=128 | 807.5 us | 580.1 us | 1.39x |
| `T`=256 | 1575.9 us | 1109.1 us | 1.42x |
| `H`=32 (T=64 B=32 I=64) | 356.8 us | 260.8 us | 1.37x |
| `H`=64 | 420.2 us | 296.1 us | 1.42x |
| `H`=128 | 550.4 us | 462.6 us | 1.19x |
| `L`=2 (T=64 B=32 I=64 H=64) | 849.9 us | 603.1 us | 1.41x |

比值对 `T` 不敏感（1.39--1.43x），对 `H` 敏感：`H=128` 已贴着 L0B 上界，收窄到 1.19x。
优势最大的区间恰好也是支持的区间。多层按层线性叠加，比值不变。

未执行：

- **CPU 仿真器上的 kernel 相 B 与相 C 用例。** 仿真器在执行分段 tanh 的 `Compares` / `Select` 对时，在其自身的谓词寄存器模型（`AscendC::PregCompute` → `PemRvecTop::SimdPvStep`）内发生段错误。两个接口都没有报告契约违规，且该对是承载数值正确性的（devkit 默认 tanh 在近零区有约 1.67e7 ULP 的抵消误差），因此不会为迁就工具而改写 kernel。对应用例以 `DISABLED_` 保留在 `tests/ut/op_kernel/test_single_layer_lstm.cpp` 中。相 B / 相 C 的数值正确性目前由上面那组真机精度结果承担，而不是由仿真器承担。
- **变长序列（PackedSequence）与 `dropout`。** 这两条不在本算子的分派窗口内，`aclnnLSTM` 会把它们交给 `DynamicRNN`；本 MR 未改变它们的行为，也未回归验证。
- **`Ascend950DT`。** 只在 `Ascend950PR_9579` 上验过，DT 属族级声明。

### op_api 层用例的缺口

仓内的 `OP_API_UT` 只能调用形如「全部张量参数在前、全部属性参数在后、最后是 workspaceSize 与 executor」的接口——`InvokeGetWorkspaceSizeFunc` 就是按这个顺序展开两个 tuple 的。`aclnnLSTM` 的参数列表里属性夹在张量之间，因此无法用该框架调用。本算子不新增对外接口，op_api 层用例归 `aclnnLSTM` 自己。

同一目录下的 `aclnnGru`、`aclnnLSTM`、`aclnnLstmBackward` 都有相同的参数顺序，因此也都没有可编译的 op_api 用例（`rnn/gru/tests/ut/op_api/CMakeLists.txt` 把 `add_modules_ut_sources` 的参数名写成了 `UT_NAME` 而非 `HOSTNAME`，其用例从未被收集编译，这掩盖了同一情况）。

参数校验逻辑全部落在 tiling 层，由 `tests/ut/op_host/` 的拒绝用例覆盖（`direction`、`gate_order`、dtype、形状）。本目录不再有 `docs/`——对外的返回码表属于 `aclnnLSTM`。

移植过程中由上述用例查出并修正的三处缺陷，都只在小 `hidden_size` 下出现，因此参考实现的实测形状（H ≥ 32）从未暴露它们：

1. 相 A 从 `b[4H]` 读取偏置时，用了按偏置表突发粒度（64 字节）对齐后的元素数作为**源**长度。H < 16 时每个门都越界，第 3 个门越过张量末尾。
2. uint8 掩码平面的字节长度必须是 32 的整数倍；H=8、每 AIV 一行时它只有 8 字节，`LocalTensor` 无法构造。
3. `Compares` 的契约要求 `count * sizeof(T)` 能被 256 整除。该检查在设备上被编译掉，因此违反它的调用在真机上照常运行，只在 `ASCENDC_CPU_DEBUG` 下失败。
