# FastHadamardQuant 算子

## 概述

本算子实现融合的快速哈达玛变换 + int4 量化（fp16 -> packed int4）。对输入张量最后一维（长度 `n` 为 2 的幂）按行做哈达玛变换，随后按 `scale`/`q_offset`（或分组的 `group_scales`/`group_offsets`）量化为 int4，并以 int8 字节打包存储（每字节 2 个 int4）。

kernel 计算逻辑取自经过验证的 pto-ISA 参考实现（`pto-kernels/fuse_int4_quant/fast_hadamard_quant.cpp` 与 `int4_cvt.hpp`），仅替换 kernel 入口为 cann-ops-nn ABI 并增加 `MEMORY_BASE` 宏；pto ISA 头文件随 CANN 软件包发布。

## 支持的 AI 处理器

| 产品 | 是否支持 |
| ---- | :----: |
| Atlas A2 训练系列产品/Atlas 800I A2 推理产品 | √ |

## 算子规格

- 输入 `x`：`float16`，`ND`，shape `[..., n]`，`n` 为 2 的幂，`2 <= n <= 16384`。
- 输入 `group_scales`（可选）：`float16`，`ND`，分组量化 scale，shape `[groups]` 或 `[batch, groups]`。
- 输入 `group_offsets`（可选）：`float16`，`ND`，分组量化 offset，shape 同上。
- 输出 `y`：`int8`，`ND`，shape `[..., n/2]`，每字节打包 2 个 int4。
- 属性：`scale`（float，默认 1.0）、`group_size`（int，默认 0 表示整行）、`q_offset`（float，默认 0.0）。
- 核函数名：`fast_hadamard_quant`。

## 编译

```bash
cd ${git_clone_path}
bash build.sh --pkg --experimental --soc=ascend910b --ops=fast_hadamard_quant
./build_out/cann-ops-nn-${vendor_name}-${arch}_linux.run
```

> 性能与精度验证由 `fast_hadamard` 目录下的合并示例统一驱动（同时调用 standard / int4 / int4-dynamic 三个算子）。
