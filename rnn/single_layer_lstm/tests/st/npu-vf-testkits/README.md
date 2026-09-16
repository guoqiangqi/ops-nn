# npu-vf-testkits

目录为 `rnn/single_layer_lstm/tests/st/npu-vf-testkits/`；Python 包名为
`npu_vf_testkits`。外层不再保留多余的 `src/`；内部 `csrc/` 存放 C++ 源码。

`torch.ops.npu_vf_testkits.lstm` -- a handle on `SingleLayerLstm` that takes and returns exactly what
aten's `lstm.input` does, so a precision case can be run three ways and compared slot for slot.

| 腿 | 是什么 | 跑在哪 |
|:--|:--|:--|
| 被测 | `torch.ops.npu_vf_testkits.lstm` | Ascend 950 |
| golden | `torch._VF.lstm`, float64 | CPU |
| 三方 | `torch._VF.lstm`, float32 | 先 CPU, 以后 GPU |

签名照抄 `native_functions.yaml` 的 `lstm.input`:

```
lstm(Tensor input, Tensor[] hx, Tensor[] params, bool has_biases, int num_layers,
     float dropout, bool train, bool bidirectional, bool batch_first)
     -> (Tensor, Tensor, Tensor)
```

`lstm.data` (PackedSequence) 不做 —— packed 输入本来就在算子窗口之外。

## 为什么不直接测 `aclnnLSTM`

三条:

1. **签名不同**, 三条腿对不上, 中间要加一层转接, 而转接本身会成为嫌疑。
2. **没有梯度**, 反向得另起一套 (人造 `dy`/`dh`/`dc` + 随机填七个存档平面)。
   走 `_VF.lstm` 的话反传一次就有梯度, 是真实的。
3. **多层到不了本算子**: op-plugin 的 `ShouldFallbackToAclOp`
   (`LSTMKernelNpuOpApi.cpp:199-212`) 要求 `params.size() == 4`, 多层一进去就回落
   `acl_op` -> `DynamicRNN`。

我们自己 dispatch, 三条都不成立: 多层就是 `lstm_plugin.cpp` 按层调用 kernel,
正是 aten 的 `apply_layer_stack` 拿 `FullLayer` 做的事。

## 两组用例, 对应 PyTorch 自己的两层结构

| 组 | 对应 aten | `num_layers` | 一条用例调几次 kernel |
|:--|:--|:--:|:--:|
| A | `FullLayer` (`RNN.cpp:849`) 一层一方向, 整条时间轴 | 1 | 1 |
| B | `apply_layer_stack` (`:1113`) 层叠 | 2, 3 | L |

`FullLayer` 就是本算子。它在 CPU 上还把输入投影提到步循环外
(`params.linear_ih(inputs)` 之后 `pre_compute_input = true`), 与本算子的相 A / 相 B
拆分是同一个做法。

## 目录

```
csrc/ops/lstm/
├── op_kernel/lstm_launch.{h,cpp}   bisheng: <<<>>> 包装。kernel 本身不在这里
├── op_host/lstm_tiling.{h,cpp}     g++: 填 SingleLayerLstmTilingData, 无 gert
└── op_plugin/lstm_plugin.cpp       g++: schema + 按层 dispatch
```

**kernel 不拷贝。** `CMakeLists.txt` 直接编 `${SLL_ROOT}/op_kernel/arch35/single_layer_lstm.cpp`,
`SLL_ROOT` 由顶层 `CMakeLists.txt` 从本目录往上三级算出，并检查 kernel 文件存在。拷一份会漂移, 那就是拿旧代码报绿。

**host 侧不重写 tiling。** `lstm_tiling.cpp` 复用算子自己的
`single_layer_lstm_budget.h` (`PickProjTiling` / `RecurrenceFits`) 与
`single_layer_lstm_layout.h` (`PickRowsPerBlock`) —— 这两个头只 include `<cstdint>`,
所以整个 host 侧不需要任何 CANN ops 头文件, 只有 kernel 那边要
`kernel_operator.h` 和 `platform/platform_ascendc.h`。差别只在管道:
`SingleLayerLstmTilingFunc` 从 `gert::TilingContext` 读形状、经 `OP_LOGE` 报错,
这里从函数参数读、返回一条 `why`。

窗口外的形状**拒绝, 不回落**。一个悄悄换条路算对了的 testkit, 会为它根本没跑过的算子报绿。

## 构建

```sh
bash build.sh --soc=ascend950 --install
```

需要 bisheng、torch、torch_npu 都在同一个环境里。**镜像和算子包必须同一套工具链** ——
宿主机 Ubuntu 24.04 编出来的东西要 `GLIBCXX_3.4.32`, Debian 12 镜像只有 3.4.30,
`dlopen` 会失败。查:

```sh
objdump -p <so> | grep -oE 'GLIBCXX_3\.4\.[0-9]+' | sort -V | tail -1
```

## 现在有什么, 没有什么

**有**: fp32 / fp16 / bf16 前向, 单层与多层, `batch_first` 两种, 形状拒绝路径。

三种 dtype 各编一个直接下发的 launcher (`csrc/ops/lstm/op_kernel/lstm_launch_{fp32,fp16,bf16}.cpp`,
共用 `lstm_launch.inc`), 与算子打包时按 binary 配置逐条编译是同一个机制 —— kernel 从 `DTYPE_X` 读
元素宽度。`b` 三种组合下都是 fp32, 由 `FuseBias` 在送入前转换。

对齐规则按 dtype 分开: `input_size` 在窄类型下补到 16 的倍数, `hidden_size` 始终补到 8 的倍数。
多层堆叠时 `hidden_size` 的补齐宽度会变成下一层的 `input_size`, 所以层数大于 1 时它按两者中较大
的那个补 —— 单层保持 8, 这样 `H` = 8 / 24 / 40 这些值在窄类型下才真的送进 kernel, 而不是被补掉。

**没有**:

- **反向。** `SingleLayerLstmGrad` 的 kernel 在 `rnn/single_layer_lstm_grad/op_kernel/arch35/`,
  要照同样的办法再挂一个 launch + binding, 并给 `lstm` 注册 autograd。反向的 arch35 窗口比
  前向窄得多 (fp32 下 `H <= 32` 且 `T*B <= 63`), 用例要按那个窗口另选形状。
- **窄类型的反向。** 前向三种 dtype 都在, 反向只有 fp32。`SingleLayerLstmGrad` 的 def 只声明
  `{DT_FLOAT, DT_FLOAT16}`, 没有 bf16, 而本目录的 path S launcher 只编了一种宽度。所以
  `CheckTestkitScope` 在需要反向的入口上把窄类型拒掉, 并在消息里指出用
  `torch.inference_mode()` 可以跑前向 —— 不是退回 fp32 再转换: 那会拿一个窄前向去比对没有任何
  窄算子产生过的梯度, 给一条并不存在的训练通路报绿。
- **`seq_length` 掩码。** `PlanLstmTiling` 收这个参数, 但 schema 里没有对应入参 ——
  `_VF.lstm` 也没有, 所以对齐签名就意味着传不进去。要测掩码得另开一个入口。
- **上板验证。** 本目录**从未编译过**。写它的机器上没有 bisheng 也没有 torch_npu。
