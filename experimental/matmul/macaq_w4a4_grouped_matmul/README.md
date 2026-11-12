# MacaqW4a4GroupedMatmul 算子

## 概述

本算子在 [`MacaqW4a4Matmul`](../macaq_w4a4_matmul/README.md) 的基础上做**分组（grouped）**矩阵乘：
`y[r] = ((x[r] · D[e]) @ H) @ W[e]`，其中 `e` 为第 `r` 行所属的专家。每个专家自带一套
MXFP4 权重 `W[e]` 与对角阵 `D[e]`，kernel 按 M tile 从逐行的专家映射中取 `B` 与 `D`，
因此一个 MoE block 的一次路由只需**一次下发**，而不是每个专家一次。

MACAQ 把每个专家的 `gate_up_proj` 与 `down_proj` 量化为两个完全独立的稠密线性层，专家之间
不共享任何东西，这正是稠密 kernel 已经在算的东西；分组只改变「某个 tile 读哪一份权重」。

本算子与稠密算子共用同一份 kernel 源码，仅以模板参数 `kGrouped = true` 实例化；它不是稠密
算子的超集：逐 tile 的专家查表与 D 重载即使只有一个专家也要付出代价，用一个二进制同时
服务两者会让每一个稠密层都为 MoE 买单。

## 与官方 MACaQ 的关系

本算子实现 MACaQ W4A4 的推理计算部分，离线标定由
[官方标定器](https://github.com/huawei-csl/MACaQ/blob/ec949c229578193f1074943c0ac6a824774ee48b/quantize/macaq_mxfp4.py) 完成。
对于原始线性层权重 `W0`，标定器对 `(W0 / D) @ H` 进行基于 Hessian 的
指数选择和量化码精修；算子输入必须使用同一层最终的 `pre_scale`、
`W_packed` 和 `W_scales`，不能直接传入原始权重的普通 MXFP4 量化结果。
使用 `had_block=32`；缺省 `pre_scale` 时传入全 1 的 D。
将有填充的 scales 裁剪为 `(N,K/32)`，以 uint8 读取 E8M0 字节并转为连续张量；
分组版本按 expert 堆叠。低 nibble 对应偶数 K，高 nibble 对应奇数 K，
E8M0 的偏置为 127。无需额外输出缩放，bias 由调用方另外相加。

与[官方 Triton 路径](https://github.com/huawei-csl/MACaQ/blob/ec949c229578193f1074943c0ac6a824774ee48b/quantize/macaq_vllm_mxfp4_dense.py) 的数学变换相同，
但不保证逐位一致：本实现先将归一化折叠进 D，每级蝶形运算舍入到 BF16，
FP4 使用 ties-to-even；官方融合 GPU 路径先乘原始 D，BF16 Hadamard 矩阵乘
以 FP32 累加，再转 BF16，FP4 中点的幅值向上舍入。
官方量化器还将块最大幅值下限设为 `1e-20`，本实现则限制 BF16 指数。
因此极小值、中点和量化边界附近的结果可能不同。测试参考实现遵循本算子的
Ascend 数值约定；完整模型精度需要使用匹配的标定 checkpoint 验证。

`out` 不得与任何输入共享 storage，包括具有不同起始偏移的 view；host 在下发前拒绝此类调用。

## 支持的 AI 处理器

| 产品 | 是否支持 |
| ---- | :----: |
| Ascend 950PR / Ascend 950DT（Atlas A5 推理系列） | √ |

> 说明：本算子仅支持 `DAV_3510`（`ascend950`，A5）架构，使用 pto `npu/a5` 后端。kernel 由
> CMakeLists.txt 根据 `PE_COMPILE_ARGS` 下发的 `MACAQ_W4A4_A5` 宏整体开关；在其他架构上编译时
> 算子仍会注册，但调用时直接报错，而不是静默给出错误结果。本次在 Ascend950DT_9592 上完成设备精度验证。

## 算子规格

- 计算式：

  $$ y[r] = ((x[r] \cdot D[e_r]) \times H) \times W[e_r] $$

- `torch.ops` 接口：

  ```python
  torch.ops.ascend_ops_nn.macaq_w4a4_grouped_matmul(
      x: Tensor, d: Tensor, b_nibbles: Tensor, b_scales: Tensor,
      expert_of_row: Tensor, out: Tensor) -> int

  torch.ops.ascend_ops_nn.macaq_w4a4_grouped_align(k: int) -> int
  ```

  - 输入 `x`：`bfloat16`，`ND`，shape `[M, K]`，须连续，且**按专家排序**。
  - 输入 `d`：`bfloat16`，`ND`，shape `[E, K]`，每个专家一条对角阵。归一化、tile 复制与
    pre-deinterleave 在融合 kernel 的 UB 中完成，无需额外的准备 kernel。
  - 输入 `b_nibbles`：`uint8`，`ND`，shape `[E, N, K/2]`。
  - 输入 `b_scales`：`uint8`，`ND`，shape `[E, N, K/32]`。
  - 输入 `expert_of_row`：`int32`，`ND`，shape `[M]`，逐行的专家编号，在一个专家的行段内取值相同，必须满足 `0 <= expert_of_row[r] < E`。
    内核在形成 D、权重和尺度的地址之前检查每个 tile 使用的专家编号；负数或 `>= E` 的编号统一回退到专家 0，避免设备越界访问。
    该保护不代表输入路由有效，调用者仍需保证编号范围以及专家行段对齐。此检查不增加 kernel launch 或主机同步。
  - 输出 `out`：`bfloat16`，`ND`，shape `[M, N]`；由调用方预分配。
  - 返回值：状态码 `int`，固定为 0。

- **行对齐（调用方的义务）**：每个专家的行段必须补齐到
  `macaq_w4a4_grouped_align(K)` 行。该值是 cube 的 M tile 与量化 tile 的**最小公倍数**，
  两种 tile 都在同一批行上行走，且都不允许跨越两个专家。

  > 只按 cube tile 补齐看起来是对的，其实是错的：量化 tile 溢出部分的行会静默拿到邻居的对角阵，
  > 结果「看起来合理」而不是明显出错。实测该错误给出 0.29 的相对误差，正确对齐时为 0.032。

  host 侧只能校验 `M` 是该对齐的整数倍——这是必要条件而非充分条件，行段的边界在哪里只有调用方知道。

- 支持的 `(K, N)`：与稠密算子相同的 24 组，见
  `experimental/matmul/common/macaq/macaq_shapes.hpp`。未列出的 `(K, N)` 直接报错。

所有输入与输出张量须位于同一 NPU；不满足 dtype、shape 或连续性约束的输入会在 host 侧报错。

## 目录结构

```bash
macaq_w4a4_grouped_matmul/
├── CMakeLists.txt                                      // add_sources() + A5 开关
├── README.md
├── macaq_w4a4_grouped_matmul.cpp                       // host 侧校验/分派 + torch 注册
├── kernel
│   └── arch35
│       └── macaq_w4a4_grouped_matmul_kernel.hpp        // 绑定 Entry<kGrouped = true>
└── tests
    └── test_macaq_w4a4_grouped_matmul.py               // torch.ops 正确性测试（对照 CPU 参考）
```

kernel 本体位于 `experimental/matmul/common/macaq/`，与稠密算子共用，详见稠密算子的 README。

## 编译与安装

```bash
cd ${git_clone_path}
bash build.sh --pkg --experimental --soc=ascend950 --ops=macaq_w4a4_grouped_matmul
pip install --no-deps --force-reinstall build_out/ascend_ops_nn-*.whl
```

> `--soc` 仅支持 `ascend950`。

## 调用示例

```python
import torch, torch_npu, ascend_ops_nn

E, K, N = 4, 2048, 4096
align = torch.ops.ascend_ops_nn.macaq_w4a4_grouped_align(K)   # 每个专家行段的对齐
rows = align                                                  # 每个专家分到的行数
M = E * rows

x = torch.randn(M, K, dtype=torch.bfloat16).npu()             # 已按专家排序
d = torch.ones(E, K, dtype=torch.bfloat16).npu()
b_nibbles = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8).npu()
b_scales = torch.full((E, N, K // 32), 127, dtype=torch.uint8).npu()
expert_of_row = torch.arange(E, dtype=torch.int32).repeat_interleave(rows).npu()
out = torch.empty(M, N, dtype=torch.bfloat16).npu()

torch.ops.ascend_ops_nn.macaq_w4a4_grouped_matmul(
    x, d, b_nibbles, b_scales, expert_of_row, out)
```

## 正确性测试

```bash
ASCEND_RT_VISIBLE_DEVICES=<free-id> python3 tests/test_macaq_w4a4_grouped_matmul.py
```

CPU reference 单元测试可从仓库根目录执行（无需 `torch_npu` 或 NPU）：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m unittest discover -s experimental/matmul/common/macaq/tests -p test_macaq_reference.py -v
```

设备测试使用逐级 BF16 舍入和 ties-to-even MXFP4 golden，并断言 BF16 混合容差（matched ratio ≥ 0.99）及最大绝对误差限制。

两个算子同时安装后，可从仓库根目录执行双 NPU 设备上下文回归测试（需可独占使用 NPU 0 和 1）：

```bash
python3 experimental/matmul/common/macaq/tests/test_macaq_device_context.py
```

该测试验证输入位于一个 NPU、调用方当前设备为另一个 NPU 时的结果与设备上下文恢复。

## Performance

[Current-source benchmark against native CANN](../common/macaq/benchmark/README.md) covers all 24 model shapes in dense and grouped modes, with complete tables, plots and repeated elapsed API samples. Grouped workloads win 11/24 median comparisons with geometric mean vendor/MACAQ ratio 1.001x; individual losses remain in the report. Both arms process the same alignment padding.

[Held-out accuracy](../common/macaq/benchmark/accuracy.md) evaluates nine real dense model projections and includes 24 exact grouped arithmetic checks on three of those projections with replicated expert banks. MACAQ lowers NMSE against both native scaling presets. The separate CPU model pilot reduces perplexity from 33.4286 to 25.4962; it does not establish MoE-model accuracy or end-to-end NPU throughput.
