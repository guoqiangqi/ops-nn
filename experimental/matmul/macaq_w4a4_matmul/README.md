# MacaqW4a4Matmul 算子

## 概述

本算子实现融合的 MACAQ W4A4 矩阵乘：`y = ((x · D) @ H) @ W`。其中 `D` 为按输入通道标定的对角阵，`H` 为 block-32 Sylvester 哈达玛矩阵，`W` 为 MXFP4 权重。单次下发内，vector 核对一个行 slab 依次完成 `x·D`、哈达玛旋转与 MXFP4 量化，cube 核在其后对同一 slab 做 MXFP4 矩阵乘，量化后的激活和共享 scale 暂存在设备侧 GM workspace，由 cube 核加载，激活处理与矩阵乘之间无需额外 kernel 下发。

本算子以「生态最简算子」方式交付，通过 `torch.ops.ascend_ops_nn.macaq_w4a4_matmul` 调用。kernel 计算逻辑取自经过硅上验证的 pto-ISA 参考实现；`K`、`N` 为编译期常量（L1 slab 宽度、fp4 列切分与 scale 布局均由其推导），故按支持的 (K, N) 逐一实例化并在运行时分派。pto ISA 头文件随 CANN 软件包发布。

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

> 说明：本算子仅支持 `DAV_3510`（`ascend950`，A5）架构，使用 pto `npu/a5` 后端。kernel 由 CMakeLists.txt 根据 `PE_COMPILE_ARGS` 下发的 `MACAQ_W4A4_A5` 宏整体开关（`add_sources()` 把同一个 TU 编译三遍，其中只有两个 device pass 定义 `__NPU_ARCH__`，而 torch 入口在 host pass 上，故不能在源码里用它判断）；在其他架构上编译时算子仍会注册，但调用时直接报错，而不是静默给出错误结果。本次在 Ascend950DT_9592 上完成设备精度验证。

## 算子规格

- 计算式：

  $$ y = ((x \cdot D) \times H) \times W $$

  `D` 按输入通道缩放，`H` 为 block-32 哈达玛旋转（其 `1/sqrt(32)` 归一化因子在融合 kernel 的 Vector preamble 中以 fp32 折叠进 `D` 后再转 bf16），`W` 以 MXFP4（每 32 个元素共享一个 E8M0 scale 字节）存储。
- `torch.ops` 接口：

  ```python
  torch.ops.ascend_ops_nn.macaq_w4a4_matmul(
      x: Tensor, d: Tensor, b_nibbles: Tensor, b_scales: Tensor, out: Tensor) -> int
  ```

  - 输入 `x`：`bfloat16`，`ND`，shape `[M, K]`，须连续。`M` 须为 M tile 的整数倍且 `M <= 65536`；`M = 1` 的单步 decode 无法在此运行（补齐到一个 tile 会做十余倍的无用功），请将 prefill / chunked prefill 路由至本算子。
  - 输入 `d`：`bfloat16`，`ND`，shape `[K]`，按输入通道标定的对角阵。归一化、tile 复制与 pre-deinterleave 在同一次融合 kernel 的 UB 中完成，无需额外的准备 kernel，调用方传入原始一维张量即可。
  - 输入 `b_nibbles`：`uint8`，`ND`，shape `[N, K/2]`，MXFP4 nibble，每字节 2 个。
  - 输入 `b_scales`：`uint8`，`ND`，shape `[N, K/32]`，E8M0 共享指数。
  - 输出 `out`：`bfloat16`，`ND`，shape `[M, N]`；由调用方预分配。
  - 返回值：状态码 `int`，固定为 0。
- 支持的 `(K, N)`（共 24 组，覆盖参考表中 16 个模型的 FFN 两个投影）：

  ```text
  512,2048 | 768,2560 | 1280,4096 | 1536,2048 | 2048,1024 | 2048,3072 | 2048,4096 | 2048,6144 | 2048,7168 | 2048,8192 | 2048,12288 | 2560,1280 | 3072,7168 | 4096,2560 | 4096,4096 | 4096,24576 | 5120,34816 | 6144,2048 | 6144,4096 | 7168,4096 | 7168,6144 | 8192,4096 | 12288,4096 | 17408,5120
  ```

  未列出的 `(K, N)` 不会被静默处理：host 侧直接报错，而不是返回未写入的输出缓冲区。完整列表见 `experimental/matmul/common/macaq/macaq_shapes.hpp`。

所有输入与输出张量须位于同一 NPU；不满足 dtype、shape 或连续性约束的输入会在 host 侧报错。

## 目录结构

```bash
macaq_w4a4_matmul/
├── CMakeLists.txt                              // add_sources() + A5 开关
├── README.md
├── macaq_w4a4_matmul.cpp                       // host 侧校验/分派 + torch 注册
├── kernel
│   └── arch35
│       └── macaq_w4a4_matmul_kernel.hpp        // 绑定 Entry<kGrouped = false>
└── tests
    └── test_macaq_w4a4_matmul.py               // torch.ops 正确性测试（对照 CPU 参考）
```

kernel 本体与稠密/分组两个算子共用，位于 `experimental/matmul/common/macaq/`：

```bash
common/macaq/
├── macaq_hadamard_mxfp4.hpp        // vector 侧：x·D、哈达玛、MXFP4 量化
├── macaq_w4a4_kernel_impl.hpp      // cube 侧 + slab 编排 + <<<>>> 启动（pto ISA）
├── macaq_w4a4_entry.hpp            // MacaqW4a4Entry<kGrouped>：host 侧入口与查询
├── macaq_shapes.hpp                // 支持的 (K, N) 表
└── macaq_op_includes.hpp
```

> 公共头中不含任何具有外部链接的符号：两个算子编译进同一个 `ascend_ops_nn` 扩展，
> 若 `__global__` kernel 随宏改变函数体，链接器会静默合并成一份而不报错。因此
> 「是否分组」是模板参数 `kGrouped`，不是编译宏。

## 编译与安装

```bash
cd ${git_clone_path}
bash build.sh --pkg --experimental --soc=ascend950 --ops=macaq_w4a4_matmul
pip install --no-deps --force-reinstall build_out/ascend_ops_nn-*.whl
```

> `--soc` 仅支持 `ascend950`。

## 调用示例

```python
import torch, torch_npu, ascend_ops_nn

M, K, N = 4096, 2048, 4096
x = torch.randn(M, K, dtype=torch.bfloat16).npu()
d = torch.ones(K, dtype=torch.bfloat16).npu()
b_nibbles = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8).npu()
b_scales = torch.full((N, K // 32), 127, dtype=torch.uint8).npu()
out = torch.empty(M, N, dtype=torch.bfloat16).npu()
torch.ops.ascend_ops_nn.macaq_w4a4_matmul(x, d, b_nibbles, b_scales, out)
```

## 正确性测试

```bash
ASCEND_RT_VISIBLE_DEVICES=<free-id> python3 tests/test_macaq_w4a4_matmul.py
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

[Current-source benchmark against native CANN](../common/macaq/benchmark/README.md) covers all 24 model shapes in dense and grouped modes, with complete tables, plots and repeated elapsed API samples. The fused implementation wins 57/96 median comparisons; the equal-case geometric mean vendor/MACAQ ratio is 1.154x. An equal-call mixture has total vendor/MACAQ time ratio 0.930x, so these results do not establish an overall time saving or an all-shape speedup.

[Held-out accuracy](../common/macaq/benchmark/accuracy.md) improves over both native FP4 scaling presets on nine fixed model projections. The separate CPU perplexity pilot is not an end-to-end NPU speed-and-accuracy result.

On the Qwen3-0.6B CPU-reference WikiText-2 pilot, MACAQ reduces perplexity by **23.7%**, from **33.4286** for ordinary W4A4 (algorithm 0) to **25.4962**, with BF16 at **21.3111**. All 196 decoder linears are quantized; embeddings and the LM head stay BF16. This uses 16,384 held-out tokens and is separate from the kernel latency study. The online transform is fused into the measured kernel; small-batch latency gains coexist with the large-case losses above.

![CPU-reference perplexity pilot](../common/macaq/benchmark/accuracy-perplexity.png)
