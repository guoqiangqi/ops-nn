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

仅注册 `ascend950`。kernel 中的向量运算链依赖 dav_3510 的同管线硬件互锁，在 A2/A3 上需要在每两个链式向量运算之间插入 `PipeBarrier<PIPE_V>`，否则会得到错误数值；`ch::SplitB` 的 L1 到 L0B 分形参数在 2 字节与 4 字节操作数下也不是同一套。因此向后移植是另一份实现，而不是增加一个芯片配置项。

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

- 数据类型：仅 `float32`。
- `input_size` 与 `hidden_size` 必须是 8 的整数倍。这是硬件约束：epilogue 中每一次跨步 UB 搬运都以 32 字节块表述行距，8 个 float 恰为一块，不足一块的行距无法表达——第 0 行正确、其后全错。`batch` 无此约束，由 kernel 内精确处理。
- `hidden_size` 上限来自 L0B：单个门的 `[H, H]` fp32 分块必须装进 64 KB，因此上界在 128 附近。超出的形状由 tiling 在主机侧拒绝。
- `direction` 仅支持 `UNIDIRECTIONAL`，`gate_order` 仅支持 `ifjo`。不支持的取值**被拒绝而非忽略**：被静默忽略的非默认值会训练出一个似是而非的错模型，而拒绝只需一条错误信息。
- 递推按 batch 行切分，`rowsPerBlock` 必须整除 `batch`。这是唯一没有跨 cluster 依赖的轴。
- cluster 数上限为 16，低于 ascend950 的 36 个 AIC。32 cluster 的 MIX 配置在真机上被观测到间歇性挂死，两个互不相关的 kernel 均复现，原因未诊断；挂死后需要 device reset。该上限应与那次挂死的诊断结论一并调整，而不是因为芯片核数更多就调高。

## 接口

**本算子不新增任何对外接口。** 它是一个 L0 算子，由既有的 `aclnnLSTM` 在内部按 SoC 与能力分派：

```
aclnnLSTM
  ├─ ascend950 且 fp32 且 单向 且 batchSizes 为空  ->  l0op::SingleLayerLstm  (本算子)
  └─ 其余                                          ->  l0op::DynamicRNN       (现状，一字不改)
```

因此本目录没有 `op_api/aclnn*.h`、没有 `docs/acl*.md`、没有 `op_graph/`、没有 `framework/`——与 `rnn/single_layer_lstm_grad` 的形态一致。`op_api/single_layer_lstm.{h,cpp}` 只是 `aclnnLSTM` 调用本算子用的 L0 包装。

多层、双向与不定长序列（PackedSequence）不在本算子原型内，而在 aclnn 层按 (层, 方向) 逐节点组合——`aclnnLSTM` 驱动 `DynamicRNN` 也是这样做的。把它们放进原型意味着在一个「设计前提是不存在跨 cluster 依赖」的 kernel 里加一层循环。

**反向不新增。** `rnn/single_layer_lstm_grad` 的 `SingleLayerLstmGrad` 已注册 `ascend950` 并已有 arch35 kernel；本算子的八个输出正是它的输入，不需要任何 reshape。

## 验证状态

已执行（CANN 9.1.0-beta.3，x86 主机，无 NPU）：

| 项 | 结果 |
| :-- | :-- |
| 主机侧 tiling：1 个接受形状 + 1 个可选输入形状 + 6 个拒绝形状 | 通过 |
| 主机侧 InferShape：输出形状 + 秩拒绝 | 通过 |
| 片上预算与拒绝（`tests/ut/op_host/test_single_layer_lstm_budget_tiling.cpp`，覆盖本算子与 `lstm_grad`） | 通过，483 项断言 |
| kernel 相 A（输入投影）对双精度参考，H=64 与 H=8 两个形状 | 通过，最差 8.7e-08 |

未执行：

- **kernel 相 B 与相 C（持久递推与散射）的数值验证。** CPU 仿真器在执行分段 tanh 的 `Compares` / `Select` 对时，在其自身的谓词寄存器模型（`AscendC::PregCompute` → `PemRvecTop::SimdPvStep`）内发生段错误。两个接口都没有报告契约违规，且该对是承载数值正确性的（devkit 默认 tanh 在近零区有约 1.67e7 ULP 的抵消误差），因此不会为迁就工具而改写 kernel。对应用例以 `DISABLED_` 保留在 `tests/ut/op_kernel/test_single_layer_lstm.cpp` 中，并写明了在真机上启用的两步操作。ops-nn 自身的 MIX cube 算子 UT（`conv/conv2d_v2`）同样只运行 kernel 而不断言任何输出值。
- **真机（Ascend 950PR）数值与性能验证。** 本目录内无任何来自真机的实测数字。kernel 的算术骨架移植自一份在真机上验证过的实现，但**这次移植本身没有在真机上跑过**。

### op_api 层用例的缺口

仓内的 `OP_API_UT` 只能调用形如「全部张量参数在前、全部属性参数在后、最后是 workspaceSize 与 executor」的接口——`InvokeGetWorkspaceSizeFunc` 就是按这个顺序展开两个 tuple 的。`aclnnLSTM` 的参数列表里属性夹在张量之间，因此无法用该框架调用。本算子不新增对外接口，op_api 层用例归 `aclnnLSTM` 自己。

同一目录下的 `aclnnGru`、`aclnnLSTM`、`aclnnLstmBackward` 都有相同的参数顺序，因此也都没有可编译的 op_api 用例（`rnn/gru/tests/ut/op_api/CMakeLists.txt` 把 `add_modules_ut_sources` 的参数名写成了 `UT_NAME` 而非 `HOSTNAME`，其用例从未被收集编译，这掩盖了同一情况）。

参数校验逻辑全部落在 tiling 层，由 `tests/ut/op_host/` 的拒绝用例覆盖（`direction`、`gate_order`、dtype、形状）。本目录不再有 `docs/`——对外的返回码表属于 `aclnnLSTM`。

移植过程中由上述用例查出并修正的三处缺陷，都只在小 `hidden_size` 下出现，因此参考实现的实测形状（H ≥ 32）从未暴露它们：

1. 相 A 从 `b[4H]` 读取偏置时，用了按偏置表突发粒度（64 字节）对齐后的元素数作为**源**长度。H < 16 时每个门都越界，第 3 个门越过张量末尾。
2. uint8 掩码平面的字节长度必须是 32 的整数倍；H=8、每 AIV 一行时它只有 8 字节，`LocalTensor` 无法构造。
3. `Compares` 的契约要求 `count * sizeof(T)` 能被 256 整除。该检查在设备上被编译掉，因此违反它的调用在真机上照常运行，只在 `ASCENDC_CPU_DEBUG` 下失败。
