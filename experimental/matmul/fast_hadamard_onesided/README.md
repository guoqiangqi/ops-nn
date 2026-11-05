# FastHadamardOnesided 算子

## 概述

本算子在 **cube（矩阵）单元** 上实现快速哈达玛变换（Fast Hadamard Transform, FHT），形式为一次右乘：对输入张量最后一维（长度 `n` 为 2 的幂）按行计算 `y = H_n · x`，其余维度折叠为 `batch` 并行处理。提供非原地与原地两种形式：非原地把结果写入独立的输出张量 `out`，原地直接覆盖 `x`。

与 vector 实现 [`fast_hadamard`](../fast_hadamard/README.md)（UB 内 `log2(n)` 级蝶形）相比，本算子把全部运算放在 cube 上，因此在 `64 <= n <= 512` 区间显著更快；`n` 更大时请使用 [`fast_hadamard_twosided`](../fast_hadamard_twosided/README.md)。

本算子以「生态最简算子」方式交付：单一 `.cpp` 内含 device kernel、`<<<>>>` 启动与 `TORCH_LIBRARY` 注册，编译进 `ascend_ops_nn` PyTorch 扩展后，通过 `torch.ops.ascend_ops_nn.fast_hadamard_onesided` 直接调用。

device kernel 用 pto ISA 编写，host 侧负责构造 `±H_M` 操作数缓冲区并按 shape 计算 `blockDim`；pto ISA 头文件随 CANN 软件包发布于 `${ASCEND_TOOLKIT_HOME}/include/pto`，无需额外引入第三方依赖。

## 算法

`H_n` 可分解：取 `n = B · M`（Sylvester / natural order），有 `H_n = H_B ⊗ H_M`，而 `H_B[i][j] = (-1)^popcount(i & j)` 只是一个 **符号**、不是矩阵。于是一块 tile 的乘积等于若干个 `M × M` 矩阵乘的和（在 L0C 累加器中求和），cube 看到的操作数永远只有 `+H_M` 和 `-H_M` 两个；`H_n` 本身能整块放进 L0B 的尺寸（`n <= 128`）则跳过分块、只乘一次。

一块 tile 是 `S` 个连续样本，在 GM 中是一块连续的 `(S × n)` 区域。tile 主体对每条流水只触碰一次 —— `GM -MTE2-> L1 -MTE1-> L0A -M-> L0C -FIX-> GM` —— 这正是 tile 能在环形流水中重叠的前提，也是 kernel 内事件（credit）结构所编码的全部依赖关系。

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
  - 操作数：`torch.ops.ascend_ops_nn.fast_hadamard_onesided_operand(like: Tensor) -> Tensor`
  - 非原地：`torch.ops.ascend_ops_nn.fast_hadamard_onesided(x: Tensor, h: Tensor, out: Tensor) -> int`
  - 原地：`torch.ops.ascend_ops_nn.fast_hadamard_onesided_(x: Tensor, h: Tensor) -> None`
  - 输入 `x`：`float16`，`ND`，shape `[..., n]`，`n` 为 2 的幂，`64 <= n <= 512`。
  - 操作数 `h`：kernel 实际乘的那个 Hadamard 操作数，由调用方持有 —— 与 [`rotate_quant`](../../../matmul/rotate_quant/README.md) 的 `rotation` 同一模式。它只取决于 `n`，所以每个 shape 构造一次、之后所有下发复用同一块；`fast_hadamard_onesided_operand(like)` 只读 `like` 的末维与 device，不读其数据。它的布局是 kernel 的内部约定（`n <= 128` 为稠密 `H_n`，更大时为 `±H_64` 对），请不要自行构造：算子只校验 dtype、连续性、device 与元素数，内容错误无法在 host 侧发现。
  - 输出 `out`：`float16`，`ND`，shape 与 `x` 相同；由调用方预分配，结果写入其中（返回值为状态码 0）。`out` 与 `x` 不得有任何内存重叠（按 storage 区间判断，不是比较指针）；要原地变换请调用 `fast_hadamard_onesided_`。
  - 原地形式 `fast_hadamard_onesided_(x)` 与非原地形式逐位相同。kernel 的每块 tile 都先把自己那段 GM 读进 L1 再写回，各核取互不相交且按 tile 对齐的样本区间，流水也只向前预取，因此原地不需要 kernel 侧做任何改动，也不带来额外开销；它把激活的峰值显存减半。
  - `batch`（即 `x.numel() / n`）无对齐要求：不足一块 tile 的尾部由一块掩码 tile 承担。

> `n` 的上界 512 是 **算力拐点**、不是容量限制：一次右乘无论如何分解 `H_n`，每个样本都要 `n · n` 次 MAC，`n` 每翻倍 MAC 变 4 倍而字节只变 2 倍。512 以上请改用 `fast_hadamard_twosided`，它每样本只需 `n · (R + C) ≈ 2n√n` 次 MAC。

## 目录结构

```bash
fast_hadamard_onesided/
├── CMakeLists.txt                          // add_sources()，将算子编入 ascend_ops_nn 扩展
├── README.md
├── fast_hadamard_onesided.cpp              // device kernel（pto ISA）+ <<<>>> 启动 + torch 注册
└── tests
    └── test_fast_hadamard_onesided.py      // torch.ops 正确性测试（对照 float64 精确变换）
```

性能测试脚本是整个 fast hadamard 系列共用的一份，位于
[`../fast_hadamard/examples/benchmark.py`](../fast_hadamard/examples/benchmark.py)：同一次运行、同一批
buffer 上同时测 vector 与两个 cube 实现，便于横向对比。

cube 片上缓冲常量、tile 视图、流水原语，以及 host 侧 Hadamard 操作数构造与核数查询位于
`experimental/matmul/common/fast_hadamard/`（`cube_tile_common.hpp`、`hadamard_operands.hpp`），与 `fast_hadamard_twosided` 共用。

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

x = torch.randn(8, 256, dtype=torch.float16).npu()
out = torch.empty_like(x)

# 每个 shape 一次；持有它，所有下发复用
h = torch.ops.ascend_ops_nn.fast_hadamard_onesided_operand(x)

torch.ops.ascend_ops_nn.fast_hadamard_onesided(x, h, out)
```

## 正确性测试

```bash
ASCEND_RT_VISIBLE_DEVICES=<free-id> python3 tests/test_fast_hadamard_onesided.py
```

测试对照 host 侧 float64 精确变换（NPU 无 float64，会静默退化为 float32，故参考实现只能在 host 跑），按输出 RMS 归一化后校验相对 RMS 与最差单元素误差；覆盖 tile 边界、掩码尾块、tile 档位切换、核间划分边界、rank>2 输入、输入不被修改，以及越界、非 2 的幂、输入或输出 dtype 错误、输入或输出非连续、输出 shape 不匹配、输出与输入同址、输出与输入部分重叠，以及操作数按另一个 `n` 构造、长度不足、dtype 错误、非连续（多卡环境下还有输出或操作数在另一张卡上）必须被拒绝；并逐位校验原地形式与非原地形式结果一致。

## 性能

```bash
ASCEND_RT_VISIBLE_DEVICES=<free-id> python3 ../fast_hadamard/examples/benchmark.py
```

910B2（24 cube 核 / 48 vector 核）实测，取 6 次独立运行的中位数。`copy_us` 为同等字节数的 device-to-device 拷贝，即该次运行中这颗芯片自身的访存下限：

| N | batch | copy_us | cube_us | cube/copy |
|---:|------:|--------:|--------:|----------:|
| 64 | 262144 | 57.73 | 55.18 | 0.96x |
| 128 | 131072 | 57.20 | 56.09 | 0.98x |
| 256 | 65536 | 57.34 | 56.12 | 0.98x |
| 512 | 32768 | 57.47 | 58.28 | 1.01x |

即 **大 batch 下变换完全被访存掩盖**：`cube_us ≈ copy_us`，整段区间 `cube/copy` 落在 0.96 - 1.01。操作数由调用方持有，每次下发的 host 侧工作只有参数校验与一次 `<<<>>>`。

小 batch（如 `batch = 64`）每次下发约 11 - 12 µs，这是下发本身的开销、与 `n` 无关，与同区间的 vector 实现（约 9 - 13 µs）相当；cube 的优势从 batch 足以填满 24 个核起显现。
