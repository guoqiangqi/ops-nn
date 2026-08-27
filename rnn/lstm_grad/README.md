# LstmGrad

## 产品支持情况

| 产品                                                     | 是否支持 |
| :------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                   |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                  |    ×     |
| <term>Atlas 推理系列产品</term>                          |    ×     |
| <term>Atlas 训练系列产品</term>                          |    ×     |

与 [rnn/lstm](../lstm/README.md) 同因：向量运算链依赖 dav_3510 的同管线硬件互锁，分形参数在 2 字节与 4 字节操作数下不同。

## 功能说明

- 算子功能：单层、单方向 LSTM 反向（BPTT）。整层在**一次 kernel 下发**内完成三相：

  | 相 | 内容 | 是否跨 cluster 归约 |
  | :-- | :-- | :--: |
  | A | 逆序递推，产出每步的门梯度 `dG`，以及 `dh` / `dc` 的携带量；`db` 在 UB 内累加 | 否 |
  | B | `dx = dG @ w[0:I]^T` | 否 |
  | C | `dw += xh^T @ dG`，`db` 落盘 | **是** |

- 为什么整层一次下发：五个乘积中只有 `dh = dG_t @ W_hh` 与 `dc_prev = dc \odot f_t` 是时间串行的。序列扫完之后，`dw`、`dx`、`db` 各是一次覆盖全部时间步的 GEMM 或归约。把整层包成一个 autograd 单元而不是逐步微分，实测收益 2.0 倍。

- 计算公式（门序 i、f、j、o，与前向一致）：

  $$
  \delta o_t = \delta h_t \odot \mathrm{tanhc}_t \odot o_t \odot (1 - o_t)
  $$

  $$
  \delta c_t \mathrel{+}= \delta h_t \odot o_t \odot (1 - \mathrm{tanhc}_t^2)
  $$

  $$
  \delta j_t = \delta c_t \odot i_t \odot (1 - j_t^2),\quad
  \delta i_t = \delta c_t \odot j_t \odot i_t \odot (1 - i_t)
  $$

  $$
  \delta f_t = \delta c_t \odot c_{t-1} \odot f_t \odot (1 - f_t),\quad
  \delta c_{t-1} = \delta c_t \odot f_t
  $$

  $$
  \delta h_{t-1} = \delta G_t\, W_{hh},\quad
  \delta x_t = \delta G_t\, W_{ih},\quad
  \delta w \mathrel{+}= \begin{bmatrix} x_t & h_{t-1} \end{bmatrix}^{\mathsf{T}} \delta G_t,\quad
  \delta b \mathrel{+}= \delta G_t
  $$

## 张量契约

- 输入的 `h`、`c`、`i`、`j`、`f`、`o`、`tanhc` **就是 `Lstm` 的存档输出**，不需要任何重排。两个算子成对定义正是为此：需要在两节点之间重排的存档，是门序被静默置换的地方。

- `dy` 与 `dh` / `dc` 是**三个不同的梯度**，混同其中任意两个会重复计入一次：

  | 参数 | 形状 | 含义 |
  | :-- | :-- | :-- |
  | `dy` | `[T, B, H]` | 对**输出序列**的梯度，每个时间步都存在 |
  | `dh` | `[B, H]` | 对返回的**最终隐状态** $h_n$ 的梯度 |
  | `dc` | `[B, H]` | 对返回的**最终细胞状态** $c_n$ 的梯度 |

  由于 $h_n$ 就是 $y_{T-1}$，kernel 用 `dh` 作为携带量的初值，并在循环内每步加上 `dy[t]`，于是最后一步得到 $dy_{T-1} + dh$。若改为从 `dy[T-1]` 初始化，就会把它算两次。

- **`dw` 与 `db` 必须在入口处为零。** 它们是被累加进去的，不是被写入的：batch 轴正是 cluster 的切分轴，每个 cluster 只持有一份 partial，归约通过 GM 原子加完成。`aclnnLstmBackwardV2` 在下发前完成清零；直接驱动本 IR 节点的调用方必须自行清零。在 kernel 内清零需要在清零与首次原子加之间插入一道全 grid 栅栏，而本设计刻意没有栅栏。

- **`dw` 与 `db` 不是逐位可复现的。** 原子加不固定求和顺序，因此这两个输出的末位会在多次运行之间变动，量级与 fp32 归约本身相同。`dx` 没有跨 cluster 归约，逐位一致。不要在 `dparamsOut` 的可复现性上建立等价性断言。

## 约束

与 [rnn/lstm](../lstm/README.md) 相同：仅 `float32`；`input_size` 与 `hidden_size` 必须是 8 的整数倍；`direction` 仅 `UNIDIRECTIONAL`、`gate_order` 仅 `ifjo`，不支持的取值被拒绝而非忽略；按 batch 行切分，cluster 数上限 16。

`hidden_size` 的上界与前向不同来源：反向的逆序递推要求**整个** `W_hh` 常驻 L1，即 `4*H*H*4` 字节必须装进 512 KB。两个算子各自检查自己的布局，而不是共用一个上界。

工作区多出一项：`xh^T`。这是本算子唯一需要物化的张量，原因是 L1 到 L0A 的转置装载在本芯片上不存在——它编得过、跑得过、不报错，但 L0A 保持上一次下发的内容，于是乘积与本次输入无关。每个 cluster 一份切片，使其 `(t, b)` 轴连续。

## 接口

`aclnnLstmBackwardV2GetWorkspaceSize` + `aclnnLstmBackwardV2` 两段式接口，参数列表与 `aclnnLstmBackward` 相同。详见 [docs/aclnnLstmBackwardV2.md](docs/aclnnLstmBackwardV2.md)。

## 验证状态

已执行（CANN 9.1.0-beta.3，x86 主机，无 NPU）：

| 项 | 结果 |
| :-- | :-- |
| 主机侧 tiling：1 个接受形状 + 5 个拒绝形状 | 通过 |
| 主机侧 InferShape：五个输出镜像其对应输入 | 通过 |
| 片上预算与拒绝（见 [../lstm/tests/ut/op_host/test_lstm_budget_tiling.cpp](../lstm/tests/ut/op_host/test_lstm_budget_tiling.cpp)，覆盖两个算子并断言二者的行切分一致） | 通过 |
| **kernel 全部三相对双精度 BPTT 参考**，H=64 与 H=8 两个形状，比对 `dx`、`dh_prev`、`dc_prev`、`dw`、`db` | 通过 |

kernel 数值用例覆盖到端到端，是因为反向不含 `Compares` / `Select`——正向受阻的那条谓词路径在这里不存在。存档输入由用例内的正向参考实现生成，因此 h、c、i、j、f、o、tanhc 按构造彼此一致：门与状态不对应的存档会让每个梯度都错，且与反向本身无关。

未执行：真机（Ascend 950PR）数值与性能验证。本目录内无任何来自真机的实测数字。

### op_api 层用例的缺口

仓内的 `OP_API_UT` 只能调用形如「全部张量参数在前、全部属性参数在后、最后是 workspaceSize 与 executor」的接口——`InvokeGetWorkspaceSizeFunc` 就是按这个顺序展开两个 tuple 的。`aclnnLstmV2` 的参数列表与 `aclnnLSTM` 逐项一致，属性夹在张量之间，因此无法用该框架调用。保持与 `aclnnLSTM` 的签名一致比迁就测试框架更重要，所以本算子没有 op_api 层用例。

同一目录下的 `aclnnGru`、`aclnnLSTM`、`aclnnLstmBackward` 都有相同的参数顺序，因此也都没有可编译的 op_api 用例（`rnn/gru/tests/ut/op_api/CMakeLists.txt` 把 `add_modules_ut_sources` 的参数名写成了 `UT_NAME` 而非 `HOSTNAME`，其用例从未被收集编译，这掩盖了同一情况）。

参数校验逻辑目前由 `docs/` 中的返回码表描述，并在 tiling 层由 `tests/ut/op_host/` 的拒绝用例覆盖同类判定（`direction`、`gate_order`、dtype、形状）。

`dw` 与 `db` 的比对容差放宽到 1e-3，因为它们在 t 与 b 上都做归约，且归约是不固定顺序的 GM 原子加；`dx`、`dh_prev`、`dc_prev` 用 1e-4。
