# TurboquantCompress 测试指南

## 构建

在已配置 CANN 和仓库依赖的 Linux 环境中，从仓库根目录执行：

```bash
bash build.sh --pkg --soc=ascend910b --ops=turboquant_compress
bash build.sh --pkg --soc=ascend910_93 --ops=turboquant_compress
```

新算子位于 `quant`，构建时无需 `--experimental`。检查生成包包含
`aclnn_turboquant_compress.h`、`aclnnTurboquantCompressGetWorkspaceSize`、
`aclnnTurboquantCompress`、`TurboquantCompress` 原型及对应 Kernel 二进制。

## Host 与 Kernel UT

```bash
bash build.sh -u --ophost --ops=turboquant_compress --soc=ascend910b
bash build.sh -u --opkernel --ops=turboquant_compress --soc=ascend910b
```

- Host UT：默认模式、两种输出宽度、动态维度、token 分核和分批、空 Tensor，以及非法 rank、headDim、码本元素数和输出模式。
- Kernel UT：两种模式下的单核、多核、尾核、batch 尾块、最大 batch、空 Tensor、均匀/正态分布、码本索引及 NaN/Inf。
- 有限输入的 packed nibble 和 FP16 scale 按位比较；模式 0 的 padding 必须全零。CPU 仿真器对非有限值的 FP16 转换可能饱和，兼容处理见 `compare_data.py`。

参考数据脚本位于 [turboquant_compress_data](ut/op_kernel/turboquant_compress_data)。
UT 使用新算子的目录、tiling 注册和 Kernel 入口，不依赖 experimental 构建。

## 真机验证

安装与设备型号匹配的算子包并配置环境后执行 ACLNN 样例：

```bash
bash build.sh --run_example turboquant_compress eager --soc=ascend910b
```

样例的 `outputMode` 可取 0 或 1，应分别验证 320B 和 258B slot。A3 使用
`--soc=ascend910_93` 及匹配的算子包。

PyTorch 扩展打包会自动收集 `quant/turboquant_compress/torch_extension`。
安装后，通过 `torch.ops.cann_ops_nn.turboquant_compress(latent, centroids, output_mode)`
调用新算子，并与 NumPy golden 比较。建议覆盖 token 数
`0, 1, 7, 12, 24, 33, 128, 4097, 65536`、两种模式及非连续输入。
对 NaN/Inf，真机应比较 IEEE 类别，不使用 CPU 仿真器的饱和例外。

性能测试应分别记录两种模式的设备型号、CANN 版本、输入 shape、warmup 次数和
profiler Kernel 耗时，不能直接复用原 experimental 算子的历史测量作为新接口结果。
