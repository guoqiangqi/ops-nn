# FastHadamardDynamicQuant 算子

## 概述

本算子实现融合的快速哈达玛变换 + 动态 int4 量化（fp16 -> packed int4 + 每行 fp32 scale）。对输入张量最后一维按 `hadamard_n` 子块做哈达玛变换，按行（row-wise）计算动态量化 scale，再量化为 int4 并以 int8 字节打包（每字节 2 个 int4）。

kernel 计算逻辑取自经过验证的 pto-ISA 参考实现（`pto-kernels/fuse_int4_dynamic_quant/fast_hadamard_dynamic_quant.cpp` 与 `int4_cvt.hpp`），仅替换 kernel 入口为 cann-ops-nn ABI 并增加 `MEMORY_BASE` 宏；pto ISA 头文件随 CANN 软件包发布。

## 支持的 AI 处理器

| 产品 | 是否支持 |
| ---- | :----: |
| Atlas A2 训练系列产品/Atlas 800I A2 推理产品 | √ |

## 算子规格

- 输入 `x`：`float16`，`ND`，shape `[..., fullN]`，`fullN` 为偶数且为 `hadamard_n` 的整数倍。
- 输出 `y`：`int8`，`ND`，shape `[..., fullN/2]`，每字节打包 2 个 int4。
- 输出 `row_scales`：`float32`，`ND`，shape `[batch]`（`batch = numel(x)/fullN`），每行一个动态 scale。
- 属性：`hadamard_n`（int，默认 0 表示整行；非 0 时须为 2 的幂且整除 `fullN`，`2 <= hadamard_n <= 16384`）。
- 核函数名：`fast_hadamard_dynamic_quant`。

## 编译

```bash
cd ${git_clone_path}
bash build.sh --pkg --experimental --soc=ascend910b --ops=fast_hadamard_dynamic_quant
./build_out/cann-ops-nn-${vendor_name}-${arch}_linux.run
```

> 性能与精度验证由 `fast_hadamard` 目录下的合并示例统一驱动（同时调用 standard / int4 / int4-dynamic 三个算子）。
