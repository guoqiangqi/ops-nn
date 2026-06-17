# FastHadamard 算子

## 概述

本算子实现快速哈达玛变换（Fast Hadamard Transform, FHT），对输入张量最后一维（长度 `n` 必须为 2 的幂）按行做长度为 `n` 的哈达玛变换，其余维度折叠为 `batch` 并行处理。变换为非原地操作：结果写入独立输出张量 `y`。

算子的 kernel 计算逻辑改编自经过验证的 pto-ISA 参考实现（`pto-kernels/examples/jit_cpp/fast_hadamard/standard/fast_hadamard.cpp`），pto ISA 头文件随 CANN 软件包发布于 `${ASCEND_TOOLKIT_HOME}/include/pto`，无需额外引入第三方依赖。

## 支持的 AI 处理器

| 产品 | 是否支持 |
| ---- | :----: |
| Atlas A2 训练系列产品/Atlas 800I A2 推理产品 | √ |

## 算子规格

- 数学表达式（每一行，未归一化）：

  $$ y = H_n \cdot x,\quad H_n = \begin{bmatrix} H_{n/2} & H_{n/2} \\ H_{n/2} & -H_{n/2} \end{bmatrix},\ H_1 = [1] $$

- 输入 `x`：`float16`，`ND`，shape `[..., n]`，`n` 为 2 的幂，`2 <= n <= 16384`。
- 输出 `y`：`float16`，`ND`，shape 与 `x` 相同。
- 核函数名：`fast_hadamard`。

## 目录结构

```bash
fast_hadamard/
├── CMakeLists.txt
├── README.md
├── examples
│   └── test_aclnn_fast_hadamard.cpp     // aclnn 单算子调用样例
├── op_host
│   ├── CMakeLists.txt
│   ├── fast_hadamard_def.cpp            // 算子信息库定义
│   ├── fast_hadamard_infershape.cpp     // 输出 shape 推导（与输入一致）
│   └── fast_hadamard_tiling.cpp         // tiling：由 shape 推出 batch/n/logN，按核切分 batch
└── op_kernel
    ├── fast_hadamard.cpp                // kernel 入口 + FHT 计算体（基于 pto ISA）
    └── fast_hadamard_tiling_data.h      // tiling data 结构
```

## 编译运行

```bash
# 编译实验算子 run 包
cd ${git_clone_path}
bash build.sh --pkg --experimental --soc=ascend910b --ops=fast_hadamard
# 安装自定义算子包
./build_out/cann-ops-nn-${vendor_name}-${arch}_linux.run
```
