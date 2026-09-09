# TurboquantCompress测试指南

## 构建

在已配置CANN和仓库依赖的Linux环境中，从仓库根目录执行：

```bash
bash build.sh --pkg --soc=ascend910b --ops=turboquant_compress
bash build.sh --pkg --soc=ascend910_93 --ops=turboquant_compress
```

新算子位于 `quant`，构建时无需 `--experimental`。检查生成包包含
`aclnn_turboquant_compress.h`、`aclnnTurboquantCompressGetWorkspaceSize`、
`aclnnTurboquantCompress`、`TurboquantCompress` 原型及对应Kernel二进制。

## Host与Kernel UT

```bash
bash build.sh -u --ophost --ops=turboquant_compress --soc=ascend910b
bash build.sh -u --opkernel --ops=turboquant_compress --soc=ascend910b
```

- Host UT：默认模式、两种输出宽度、动态维度、token分核和分批、空Tensor，以及非法rank、headDim、码本元素数和输出模式。
- Kernel UT：两种模式下的单核、多核、尾核、batch尾块、最大batch、空Tensor、均匀/正态分布、码本索引及NaN/Inf。
- 有限输入的packed nibble和FP16 scale按位比较；模式0的padding必须全零。CPU仿真器对非有限值的FP16转换可能饱和，兼容处理见 `compare_data.py`。

参考数据脚本位于 [turboquant_compress_data](ut/op_kernel/turboquant_compress_data)。
UT使用新算子的目录、tiling注册和Kernel入口，不依赖experimental构建。

## 真机验证

安装与设备型号匹配的算子包并配置环境后执行ACLNN样例：

```bash
bash build.sh --run_example turboquant_compress eager cust --vendor_name=customize
```

源码样例中的`OUTPUT_MODE`和`SLOT_SIZE`应成对设置为`0/320`或`1/258`；ACLNN文档中的内联样例已按模式自动选择宽度。A3使用匹配的算子包。自定义vendor名称需与构建安装时一致。

PyTorch扩展打包会自动收集 `quant/turboquant_compress/torch_extension`。
安装后，通过 `torch.ops.cann_ops_nn.turboquant_compress(latent, centroids, output_mode)`
调用新算子，并与NumPy golden比较。建议覆盖token数
`0, 1, 7, 12, 24, 33, 128, 4097, 65536`、两种模式及非连续输入。
对NaN/Inf，真机应比较IEEE类别，不使用CPU仿真器的饱和例外。

性能测试应分别记录两种模式的设备型号、CANN版本、输入shape、warmup次数和
profiler Kernel耗时，不能直接复用原experimental算子的历史测量作为新接口结果。

## 当前验证结果

以下结果对应实现提交`531ea1d530e35247425333e3ff1d89d737f80554`，硬件为Ascend910B4-1，软件为CANN 9.1.0、PyTorch 2.10.0和TorchNPU 2.10.0.post4。后续文档调整未修改算法。

| 验证项 | 结果与范围 |
| --- | --- |
| A2算子包构建 | 通过，生成新接口头文件及Kernel二进制。 |
| Host UT | 22/22通过，其中Tiling和InferShape各11项。 |
| NumPy参考脚本回归 | 54组通过，仅验证参考脚本等价性。 |
| PyTorch扩展 | wheel和C++绑定构建、导入、schema及Meta输出shape检查通过。 |
| ACLNN文档调用示例 | 模式0和模式1均在A2编译、运行通过。 |
| PyTorch文档单算子示例 | 两种模式返回预期shape，测试使用隔离安装的同版本扩展映射为`cann_ops_nn`。 |
| ACLNN参数异常 | 直接调用验证空指针、dtype、rank、headDim、码本数量及模式异常，返回码与接口文档一致。 |
| ATK真机精度 | 21项中18项符合预期，3项有限scale按位比较失败。 |
| A3构建及真机、Kernel ICPU UT、TorchAir图模式、性能 | 尚未验证，不引用实验算子的历史结果作为通过依据。 |

A2安装时，共用opsproto库的独立dlopen校验依赖`aclsysGetVersionNum`。验证环境在解包后的安装脚本中以`RTLD_GLOBAL`预加载真实CANN `libascendcl.so`后完成安装，仍使用`RTLD_NOW`校验目标库；算子包二进制未修改。此结果不代表原始安装包无需适配即可安装通过。

### ATK用例与判据

使用[ops-team/turboquant-atk](https://gitcode.com/ops-team/turboquant-atk)的`compress_latent`用例，版本为`c85da6b49ed907e9a1ad36ab7421b894c835510c`。覆盖两种模式、空Tensor、`numTokens`取1、32、128、512、1024、4096、16384，以及非法模式、非法码本元素数和NaN/正负无穷。

- 将API/import名称映射到新算子，保持用例输入和有限scale按位一致判据。
- 当前ATK会展平比较器输入，适配时须按用例恢复`[numTokens, slotSize]`，并以remote CPU为参考值、main NPU为实际值；否则NaN payload可能被错误比较为padding。
- 全部21项进入PyTorch接口，其中19项返回结果（含2项空输入），2项非法输入按预期报错。已核对CPU/NPU输入哈希、输出哈希、实际加载的opapi及安装Kernel与构建产物的一致性。
- 判定应读取报告中的精度详情；执行状态为SUCCESS或ATK退出码为0，不表示精度通过。

### 剩余精度问题

| 用例ID | numTokens | output_mode | 不一致位置（行号从0开始） | NPU scale | CPU scale |
| --- | --- | --- | --- | --- | --- |
| 12 | 4096 | 0 | 1786 | 65.0 | 64.9375 |
| 14 | 16384 | 0 | 14232 | 65.6875 | 65.75 |
| 15 | 16384 | 1 | 11758 | 44.8125 | 44.84375 |
| 15 | 16384 | 1 | 12201 | 3732 | 3730 |

以上4个scale均相差1个FLOAT16 ULP；全部packed nibble按位一致，模式0的padding全0。NaN和正负无穷通过原IEEE类别判据。

独立诊断Kernel导出的中间值表明，NPU与NumPy的latent平方和相差1个FLOAT32 ULP，模式1的码本平方和也有1ULP差异。将NPU平方和代入CPU后续开方、除法及FLOAT16转换，4行每一步均与NPU按位一致，确认差异来自归约路径，并在FLOAT16舍入中点附近表现为不同结果。每行独立运行5次稳定复现。

当前严格按位精度验收仍未通过。若要求匹配NumPy FLOAT32 golden，需要统一归约顺序；若采用高精度误差判据，需先明确验收标准，不可直接放宽比较器后宣称原用例通过。
