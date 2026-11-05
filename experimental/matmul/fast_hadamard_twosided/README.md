# FastHadamardTwosided 算子

## 概述

本算子在 **cube（矩阵）单元** 上实现快速哈达玛变换（Fast Hadamard Transform, FHT），形式为两次矩阵乘（radix-√N）：对输入张量最后一维（长度 `n` 为 2 的幂）按行计算 `y = H_n · x`，其余维度折叠为 `batch` 并行处理。提供非原地与原地两种形式：非原地把结果写入独立的输出张量 `out`，原地直接覆盖 `x`。

与 vector 实现 [`fast_hadamard`](../fast_hadamard/README.md)（UB 内 `log2(n)` 级蝶形）相比，本算子把全部运算放在 cube 上；与 [`fast_hadamard_onesided`](../fast_hadamard_onesided/README.md)（单次右乘）相比，它把每样本的 MAC 从 `n·n` 降到 `n·(R+C) ≈ 2n√n`，因此是 `n >= 512` 的首选，并且是唯一支持 `n = 32768` 的实现。

本算子以「生态最简算子」方式交付：单一 `.cpp` 内含 device kernel、`<<<>>>` 启动与 `TORCH_LIBRARY` 注册，编译进 `ascend_ops_nn` PyTorch 扩展后，通过 `torch.ops.ascend_ops_nn.fast_hadamard_twosided` 直接调用。

device kernel 用 pto ISA 编写，host 侧负责构造两个因子的操作数缓冲区并按 shape 计算 `blockDim`；Kronecker 拆分表、tile 表与 device dispatch **共用 `.cpp` 中的同一个 case 表**，不存在两侧漂移的可能。pto ISA 头文件随 CANN 软件包发布于 `${ASCEND_TOOLKIT_HOME}/include/pto`，无需额外引入第三方依赖。

## 算法

取 `n = R · C`（Sylvester / natural order），有 `H_n = H_R ⊗ H_C`。把一个样本按行主序读成 `R × C` 矩阵 `X`，则 `Y = H_R · X · H_C` 再按行主序读回，就是 natural order 下的长度 `n` 变换。

一块 tile 是 `S` 个连续样本，在 GM 中是一块连续的 `(S·R × C)` 矩阵。两次乘法互不混合对方的轴，所以无论 `S` 取多少，两条 `TMATMUL` 就能变换整块 tile。两次乘法之间，各样本的块要从「竖向堆叠」转成「横向拼接」：`C == 16` 时这是免费的（一个 NZ block-column，字节完全相同），否则是 `S` 次 `TEXTRACT` 拼成一块 `(R × S·C)` 的 L1 tile 再按样本逐个搬出。

两条 GM 通路可以走 NZ 视图（`TileLayout::kNzGm`），把 ND→NZ 的 gather 换成一次连续 burst。这在 `C == 16`（NZ 映像就是行主序字节）和 `S == 1`（ND 与 NZ 只差字节索引 **位域** 的一个置换，而 `H[i][j] = (-1)^popcount(i & j)` 在该置换下不变，于是一次 NZ load 与一次 NZ store 相互抵消）两种情形下成立；`C > 16` 且 `S > 1` 时保留 gather —— 实测在那里买下 burst 的代价比 gather 本身更贵。

`n = 32768` 是唯一连 `H_C` 都放不进 L0B 的尺寸，它走分块路径：把一个因子写成 `H_f = H_acc ⊗ H_M`（`M = 64`），matmul 退化为 `M` 尺寸、块间和在 L0C 累加器中求和。MAC 数不变，但每次 matmul 的 slot 更小、速度更慢，所以仅在没有稠密形式时才使用。

## 支持的 AI 处理器

| 产品 | 是否支持 |
| ---- | :----: |
| Atlas A2系列产品 | √ |
| Atlas A3系列产品 | √ |

> 说明：A2（`ascend910b`）与 A3（`ascend910_93`）共享 `dav-2201` 架构与 pto `npu/a2a3` 后端，同一二进制适用于两者；当前在 A2（910B2）上完成验证。kernel 内片上缓冲布局按 A2/A3 的 L1 512KB、L0A/L0B 64KB、L0C 128KB 规划，并以 `static_assert` 校验；`blockDim` 由 host 按 shape 计算，上限取运行时查询到的 cube 核数（`aclrtGetDeviceInfo` + `ACL_DEV_ATTR_CUBE_CORE_NUM`，查询失败时回退 24），`blockDim` 只影响 batch 的切分方式、不影响计算结果。

## 算子规格

- 数学表达式（每一行，未归一化）：

  $$ y = H_n \cdot x,\quad H_n = \begin{bmatrix} H_{n/2} & H_{n/2} \\ H_{n/2} & -H_{n/2} \end{bmatrix},\ H_1 = [1] $$

- `torch.ops` 接口（一个操作数构造入口 + 两个变换入口，后两者计算完全相同）：
  - 操作数：`torch.ops.ascend_ops_nn.fast_hadamard_twosided_operand(like: Tensor) -> (Tensor, Tensor)`
  - 非原地：`torch.ops.ascend_ops_nn.fast_hadamard_twosided(x: Tensor, h_left: Tensor, h_right: Tensor, out: Tensor) -> int`
  - 原地：`torch.ops.ascend_ops_nn.fast_hadamard_twosided_(x: Tensor, h_left: Tensor, h_right: Tensor) -> None`
  - 输入 `x`：`float16`，`ND`，shape `[..., n]`，`n` 为 2 的幂，`256 <= n <= 32768`。
  - 操作数 `h_left` / `h_right`：左右两个因子各自的 Hadamard 操作数，由调用方持有 —— 与 [`rotate_quant`](../../../matmul/rotate_quant/README.md) 的 `rotation` 同一模式。它们只取决于 `n`，所以每个 shape 构造一次、之后所有下发复用同一对；`fast_hadamard_twosided_operand(like)` 只读 `like` 的末维与 device，不读其数据。它的布局是 kernel 的内部约定（两个因子各自的 NZ 像，分块时为 `±H_64` 对），请不要自行构造：算子只校验 dtype、连续性、device 与元素数，内容错误无法在 host 侧发现。
  - 两个因子落到同一种形态时（`R == C` 且都不分块，或两者都分块到 `64`），`fast_hadamard_twosided_operand` 两个返回值是同一块 buffer；`n = 256`、`4096`、`16384`、`32768` 都是这种情况。
  - 输出 `out`：`float16`，`ND`，shape 与 `x` 相同；由调用方预分配，结果写入其中（返回值为状态码 0）。`out` 与 `x` 不得有任何内存重叠（按 storage 区间判断，不是比较指针）；要原地变换请调用 `fast_hadamard_twosided_`。
  - 原地形式 `fast_hadamard_twosided_(x)` 与非原地形式逐位相同。kernel 的每块 tile 都先把自己那段 GM 读进 L1 再写回，各核取互不相交且按 tile 对齐的样本区间，流水也只向前预取，因此原地不需要 kernel 侧做任何改动，也不带来额外开销；它把激活的峰值显存减半。
  - `batch`（即 `x.numel() / n`）无对齐要求：不足一块 tile 的尾部由一块掩码 tile 承担。

> `n` 的下界 256 是硬约束：cube 需要 `n = R · C` 且两个因子都 16 对齐。`n < 256` 请改用 `fast_hadamard_onesided`。每个 `n` 的 `(R, C)` 拆分见 `.cpp` 中的 `FAST_HADAMARD_TWOSIDED_CASES`：均衡拆分 MAC 最少（代价为每样本 `n·(R+C)`），但 `C == 16` 能让两条 GM 通路在任意 `S` 下都免转换，二者在 `n = 512`/`1024` 处冲突，取哪个由实测决定。

## 目录结构

```bash
fast_hadamard_twosided/
├── CMakeLists.txt                          // add_sources()，将算子编入 ascend_ops_nn 扩展
├── README.md
├── fast_hadamard_twosided.cpp              // device kernel（pto ISA）+ <<<>>> 启动 + torch 注册
└── tests
    └── test_fast_hadamard_twosided.py      // torch.ops 正确性测试（对照 float64 精确变换）
```

性能测试脚本是整个 fast hadamard 系列共用的一份，位于
[`../fast_hadamard/examples/benchmark.py`](../fast_hadamard/examples/benchmark.py)：同一次运行、同一批
buffer 上同时测 vector 与两个 cube 实现，便于横向对比。

cube 片上缓冲常量、tile 视图、流水原语，以及 host 侧 Hadamard 操作数构造与核数查询位于
`experimental/matmul/common/fast_hadamard/`（`cube_tile_common.hpp`、`hadamard_operands.hpp`），与 `fast_hadamard_onesided` 共用。

## 编译与安装

`--experimental` 会触发 PyTorch 扩展构建：所有 `add_sources()` 算子被打包进 `ascend_ops_nn` 扩展（`_C.abi3.so`）。

```bash
cd ${git_clone_path}
bash build.sh --pkg --experimental --soc=ascend910b \
    --ops=fast_hadamard,fast_hadamard_onesided,fast_hadamard_twosided
# 安装生成的 wheel（注意 --no-deps，避免升级容器内已固定的 torch/TorchNPU）
pip install --no-deps --force-reinstall build_out/ascend_ops_nn-*.whl
```

> `--soc` 支持 `ascend910b`（A2）与 `ascend910_93`（A3），均映射到 `dav-2201`。

## 调用示例

```python
import torch
import torch_npu          # 注册 npu 后端
import ascend_ops_nn      # 注册 torch.ops.ascend_ops_nn.*

x = torch.randn(8, 4096, dtype=torch.float16).npu()
out = torch.empty_like(x)

# 每个 shape 一次；持有它们，所有下发复用
h_left, h_right = torch.ops.ascend_ops_nn.fast_hadamard_twosided_operand(x)

torch.ops.ascend_ops_nn.fast_hadamard_twosided(x, h_left, h_right, out)
```

## 正确性测试

```bash
ASCEND_RT_VISIBLE_DEVICES=<free-id> python3 tests/test_fast_hadamard_twosided.py
```

测试对照 host 侧 float64 精确变换（NPU 无 float64，会静默退化为 float32，故参考实现只能在 host 跑），按输出 RMS 归一化后校验相对 RMS 与最差单元素误差；覆盖全部 8 个 `n`、tile 边界、掩码尾块、三档 tile 档位切换、核间划分边界、rank>2 输入、输入不被修改，以及越界、非 2 的幂、输入或输出 dtype 错误、输入或输出非连续、输出 shape 不匹配、输出与输入同址、输出与输入部分重叠，以及操作数按另一个 `n` 构造、左右任一长度不足、dtype 错误、非连续（多卡环境下还有输出或操作数在另一张卡上）必须被拒绝；并逐位校验原地形式与非原地形式结果一致。

## 性能

```bash
ASCEND_RT_VISIBLE_DEVICES=<free-id> python3 ../fast_hadamard/examples/benchmark.py
```

910B2（24 cube 核 / 48 vector 核）实测，取 6 次独立运行的中位数。`copy_us` 为同等字节数的 device-to-device 拷贝，即该次运行中这颗芯片自身的访存下限：

| N | batch | copy_us | cube_us | cube/copy |
|---:|------:|--------:|--------:|----------:|
| 256 | 65536 | 57.34 | 55.42 | 0.97x |
| 512 | 32768 | 57.47 | 55.95 | 0.97x |
| 1024 | 16384 | 57.41 | 54.97 | 0.96x |
| 2048 | 8192 | 57.19 | 56.24 | 0.98x |
| 4096 | 4096 | 57.17 | 56.02 | 0.98x |
| 8192 | 2048 | 57.27 | 55.88 | 0.98x |
| 16384 | 1024 | 57.22 | 58.93 | 1.03x |
| 32768 | 512 | 57.13 | 72.20 | 1.26x |

即 **`n <= 16384` 时变换完全被访存掩盖**：`cube/copy` 落在 0.96 - 1.03。操作数由调用方持有，每次下发的 host 侧工作只有参数校验与一次 `<<<>>>`。

`n = 32768` 的 1.26x 是真实算力开销而非 host 开销：此时两个因子（`128 × 256`）都要分块到 `64`，环最深、每样本 MAC 最多，是本实现的上界。

小 batch（如 `batch = 64`）每次下发约 11 - 12 µs，这是下发本身的开销、与 `n` 无关，与同区间的 vector 实现（约 9 - 13 µs）相当；cube 的优势从 batch 足以填满 24 个核起显现。
