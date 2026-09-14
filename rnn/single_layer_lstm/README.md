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

  相 B 在 fp16 / bf16 下**同样是 fp32**，这是本设计唯一一处刻意付出的代价。Mmad 的两个操作数必须同宽，若 `W_hh^T` 取窄宽度，`h_{t-1}` 每一步都要经该宽度回写一次，误差沿 T 累积（bf16 只有 8 位尾数）。保持 fp32 使递推状态不被舍入，代价是进入 sweep 前多一趟加宽，以及 `hidden_size` 的 L0B 上限停在 128 而不是升到 176。真机实测印证了这一点：T 从 4 增到 128，fp16 的相对误差稳定在 4e-4 附近，没有随步数增长。

- `b` 在三种组合里都是 `DT_FLOAT`。它是唯一不随 `x` 变宽度的输入：它经偏置表进入 cube，而偏置表只接 fp32；`[4H]` 足够小，在 aclnn 层转换一次的代价低于在相 A 的握手里插入一轮跨核加宽。`aclnn_lstm.cpp` 的 `PrepareBias` 之后做这次转换。
- `input_size` 的对齐**随 dtype 变**，`hidden_size` 的**不变**。C0 是 32 **字节**，所以分形宽度在 fp32 下是 8 个元素、在 fp16 / bf16 下是 16 个。`input_size` 是相 A 的 K 轴，也是调用方宽度唯一到达 cube 的地方，因此它在窄类型下必须是 16 的整数倍。`hidden_size` 由相 B 与整个 epilogue 决定，而那两处在任何 dtype 下都是 fp32，所以它始终只要求 8 的整数倍——epilogue 中每一次跨步 UB 搬运都以 32 字节块表述行距，8 个 float 恰为一块，不足一块的行距无法表达，第 0 行正确、其后全错。`batch` 无此约束，由 kernel 内精确处理。
- **`hidden_size` 在 T>1 上的上限现在是 epilogue 的 UB, 一路让开了三道旧的墙。** 依次是: L0B 一次吃下整块 `[H, H]` fp32 (128) -> 相 B 的 K 轴分块 (`SingleLayerLstmFwd::PickKChunk`) 把它变成切片; 四个门的 `[H, H]` 整体常驻 L1 (176) -> `Layout::stream` 在装不下时改为每个时间步按 k 块从 GM 重读, 常驻是回退而不是策略, 装得下的形状一个字节都不变; 偏置表 / L0B 切片 / 四片 L0C 都卡在 1024 -> `nCube` 把**cube 的 N 轴**分块 (下一条)。剩下的是 `c` 与 `h` 整条 sweep 常驻 UB 的那十五个**全宽**平面: 一 AIV 一行时 fp32 3648、窄类型 3904 —— 与 T=1 快路同一个数, 因为是同一段 epilogue。主机侧扫描 `PickRowStripe` (T=2 B=2 I=16): fp32 到 3648 为止逐个合法值全部接受, 3656 起拒绝 (UB 251712 -> 256128, 上限 253952); 窄类型到 3904。
- **`nCube` 是 cube 的 N 分块, 与 epilogue 的 `nWide` 是两个轴, 不能合并。** `nWide` 切的是 epilogue, 持久路径用不了它 —— `c` 与 `h` 要在 UB 里跨时间步活着, 平面必须是全宽。`nCube` 切的只有 cube: 相 A 的偏置表与 `[kChunk, N]` L0B, 相 B 的 L0B 切片与四片 `[m, N]` L0C。这四道闸在 `H = 1032` 上全部超标 (4160/4096、66048/65536、66560/65536、266240/262144), 而且**与行条宽度无关** —— 把 `B = 4097` 那行 4096 个合法 stripe 全扫一遍, L0B 与 L0C 的字节数一个都不动 —— 所以退让行数救不了, 一个 N 分块四道齐开。UB 在那里只用掉 29.6%, 这正是这条路走得通的原因。
  **握手粒度不动**: 一个时间步仍然只有一对 `CubeWaitVec` / `CubeSignalVec`, 该步的 `recChunks` 个列块全部在这一轮里算完、分别 drain 进各自门的 drain 区, 向量侧再 gather 成全宽门平面。`FeedbackToL1` 依旧严格排在这一轮之外, 所以 cube 读的 A 分块在整个时间步内是常数 —— 「SplitA 重读 L1 时, 向量侧已经把 `h_t` 的一部分列写了回去」这个窗口在结构上不存在。分块宽度取**均分**而不是「能多宽就多宽」: `H = 1032` 取 528 + 504 而不是 1024 + 8, 因为每个列块的 drain 区按满宽分配, 后者要为 1032 列的数据分配 2048 列。
- **相 A 的 K 分块不再要求整除 `input_size`。** 要求整除本身就是一条拒绝: `I = 1032` 里 8 的倍数且整除它的只有 8、24、344、1032, 于是装不下 `1032` 列 L0A 的形状一路掉到 8 —— 129 个 k 块 —— 而隔壁的 `I = 1040` 一块跑完; 更糟的是它**在 `I` 上不单调**, `I = 1024` 接受而 `I = 1032` 拒绝。改成「`c0` 的倍数、末块可短」之后, `I = 1032 / 4104` 配 `H = 8` 这两条由拒绝变为可下发, 另有约 31 行的 k 块数下降 (最大的一档从 95 块压到 2 块)。末块短是**内核形状强制**的: `kBlocks` 用 `CeilDiv`, 且三处把 `kChunk` 当 Mmad 的 `k` 传下去的地方都改成 `min(kChunk, inSize - k0)` —— 只在主机侧放开会静默丢掉末块那几列的贡献。
- **T=1 走一条独立的快路, 那里没有常驻可言。** 一个时间步不是递推: `h_1` 只依赖给定的 `h_0`, 整个算子退化成 `concat(x[0], h_0) [B, I+H] @ w [I+H, 4H] + b` 一次 GEMM 加逐元素后处理。`w` 本来就是融合后的 `[I+H, 4H]`, 所以 B 操作数一个字节都不用改地址; `h_0` 的列进同一块 L1 A 分块, 起点在列块 `I/c0` -- 这正是 `input_size % c0 == 0` 的第二个作用。相 B 不跑, 176 的上界随之消失, 剩下的是相 A 自己的 N 轴 (一块 `[m, H]` L0C、一块 `[kChunk, H]` L0B)、epilogue 的 UB 平面 (一 AIV 一行时 fp32 3648 / 窄类型 3904), 以及下一条的偏置表。这条路上 K 轴的分块**不必整除任何东西** (I+H 的因子是两个无关输入的巧合), 只需是 `c0` 的倍数, 末块可以短 -- Mmad 的 `k` 精确生效, pad lane 不参与。主机侧全表普查: 500 行里 11 行由拒绝变为可下发, 没有一行反向。实现在 `op_kernel/arch35/single_layer_lstm_fused_impl.h`, 判据在 `SingleLayerLstmBudget::PickFusedTiling`。
- **偏置表是 4 KB, 装的是一个门的一行, 所以 `hidden_size <= 1024` -- 对所有 dtype 成立。** **两条路今天都够得着。** 快路把常驻拿掉之后, 窄类型的其它预算能放到 2048, 于是偏置表先满; 持久路径以前够不着 (那边 176 就封顶了), 但常驻改成回退之后它也走到了 1024 —— 这正是两条路都要 N 轴分块的原因。实测: `H = 1024` 干净跑完, 而下一个合法值 `H = 1032` (它的 `BtElems(H) * 4 = 4160` 首次越过 4096) 报 507015, 异常落在 AIV 上; 同时 `H = 640` 下每 AIV 一次搬 5120 字节照样干净, 所以满的是**表**, 不是某次搬运太长。要抬高它得把 GEMM 的 N 轴分块 —— 快路上是 `nWide`, 持久路径上是 `nCube`, 两条都已经做了。判据是 `SingleLayerLstmCube::BtFits`, `tests/ut/op_host/test_single_layer_lstm_budget_tiling.cpp` 两侧都断言了这个边界。
- 相 A 的 L0C 分块在 2 字节操作数下**上限减半**（128 KB，而 fp32 是 256 KB）。这是实测边界，机理未查明：在 Ascend950PR_9599 上，fp16 在 160 KB 的 L0C 分块通过、168 KB 起报 AICORE error 171（"A multi-bit ECC error occurs when fixpipe reads L0C"），而 fp32 在 224 KB 通过。同一分块下只有窄类型出错，因此"照抄 fp32 会选的分块"并不足够——`input_size` 为 16 时两者选中的分块相同，仍只有窄类型出错。代价是 fp16 / bf16 的相 A 每趟 cube 少一半时间步。取值与实测数据在 `op_host/arch35/single_layer_lstm_budget.h` 的 `capL0C` 注释里，`tests/ut/op_host/test_single_layer_lstm_budget_tiling.cpp` 有对应断言。
- `direction` 仅支持 `UNIDIRECTIONAL`，`gate_order` 仅支持 `ifjo`。不支持的取值**被拒绝而非忽略**：被静默忽略的非默认值会训练出一个似是而非的错模型，而拒绝只需一条错误信息。
- 递推按 batch 行切分，这是唯一没有跨 cluster 依赖的轴。`rowsPerBlock` 是**上界**而非因子：`ceil(B / clusters)`，最后一个 cluster 可以拿到更少的行，它用 `SingleLayerLstmFwd::RowsOfBlock` 算出**自己的**行数并据此构造每一个片上范围，因此各 cluster 自洽、互不读写对方的行。原先要求整除：`B = 4097 = 17 * 241` 在 `[2, 16]` 内没有因子，整批压在一个 cluster 上，这条形状因此被一个与容量无关的归属决定拒掉。
- **"一个 cluster 管哪些行"与"它一次在片上放几行"是两个数。** 前者是 `rowsPerBlock`，后者是 `rowsPerStripe`，只需装得下。两者曾经是同一个数：`rowsPerBlock` 当初只能取 `batch` 的因子，`batch` 在 `[2, 16]` 内没有因子时（163、635、799、914、1009，以及任何素数）它只能退回 `batch` 本身，一个 cluster 拿走整批——若片上足迹跟着这个归属走，`hidden_size` 的上界会随 `batch` 崩塌（B=799 与 B=1009 上没有任何合法的 `H`，而 B=164 全程 128）。归属改成上取整之后 `rowsPerBlock` 不再退化，但两个数仍然分开：一个 cluster 拿到的行数依然可以多于它一次放得下的行数。所以 cluster 把自己的行分成若干趟跑完：`W_hh^T` 常驻 L1 与行无关，`igates` 在 GM workspace 里，`h`/`c` 每趟从 `init_h`/`init_c` 重新播种，不重算任何东西也不新增握手。最后一趟可以不满，此时 cube 照样算满 `rowsPerStripe` 行——Mmad 的 L0A 几何由传给它的 `m` 决定，缩短 `m` 而不改 `SplitA` 的布局会静默算错——多出的行读到的是上一趟的 `h`，其结果从不落盘。`SingleLayerLstmBudget::PickRowStripe` 是唯一决定这个数的地方，相 A 与相 B 共用它。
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

合计 **19/19**（需要 `--soc=ascend950`，见本节开头）。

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
| 回落：`H=256`（超出 L0B 上界） | 静默回落 `DynamicRNN`，**不是报错** |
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
