# WeightQuantBatchMatmulV2 MXFP4 N 尾块精度问题分析报告

## 1. 报告摘要

本问题表面表现为 `WeightQuantBatchMatmulV2` 输出精度异常：第一行结果正常，从第二行开始，每行前 8 个值被置为 0。经过 shape 推导、CPU golden、`torch_npu` 单算子复现、kernel 代码检查以及修复前后全量对比，最终确认：

> 这不是反量化精度或 FP32 cube 累加误差，而是 NZ 场景下 N 维对齐后的 8 个 padding 列被 main block 当作有效列写回，越过当前行的逻辑边界，覆盖了下一行前 8 个输出。

修复在 main block 的 AIV 反量化路径和 AIC 计算/写回路径中统一使用真实 N 裁剪 `tileN`。修复后，问题 shape 的全部 `178,255,176` 个输出元素均通过 `rtol=0.002, atol=0.002` 的精度校验，原有行首覆写特征完全消失。

## 2. 问题范围

### 2.1 算子与输入

| 项目 | 配置 |
|---|---|
| 算子 | `WeightQuantBatchMatmulV2` |
| 调用入口 | `torch_npu.npu_weight_quant_batchmatmul` |
| 执行模式 | eager / 单算子 |
| A | `float16`, `[33207, 224]` |
| Weight | `FLOAT4_E2M1`, 逻辑 shape `[224, 5368]` |
| Weight 格式 | `FRACTAL_NZ`，运行时格式码 52 |
| Antiquant scale | `FLOAT8_E8M0`, `[7, 5368]` |
| Group size | 32 |
| 输出 | `float16`, `[33207, 5368]` |
| Transpose | `transA=false`, `transB=false` |
| 设备 | `Ascend950PR_9589` |
| 核数 | 28 AIC / 56 AIV，运行时回读确认 |

### 2.2 现象

- 输出第 1 行基本正常。
- 从第 2 行开始，大量行的第 0 至第 7 列被写成 0。
- 第 8 列及之后的主体区域在允许精度范围内与 golden 一致。
- 该问题对核数敏感，28 AICore 能稳定复现，其他切核方式不一定进入相同路径。

## 3. Golden 数值契约

为排除“参考实现自身不一致”，golden 明确固定了每个精度边界：

1. 将 `FLOAT4_E2M1` weight 和 `FLOAT8_E8M0` scale 解码为 FP32。
2. 在 FP32 中完成反量化乘法。
3. 反量化阶段结束后，立即将反量化 weight cast 为 FP16。
4. 将 A 和反量化后的 FP16 weight cast 为 FP32。
5. cube/matmul 按 FP32 输入和 FP32 累加执行。
6. matmul 结束后将输出 cast 为 FP16。

对应关系为：

```text
weight_fp32 = decode_fp4(weight)
scale_fp32 = decode_e8m0(scale)
dequant_weight_fp16 = fp16(weight_fp32 * scale_fp32)
cube_output_fp32 = fp32(A_fp16) @ fp32(dequant_weight_fp16)
golden_fp16 = fp16(cube_output_fp32)
```

golden 使用固定 seed `20260728` 生成输入，并通过独立的小范围标量 K 归约校验自身正确性。输入、输出、shape、数值顺序和 SHA256 均可落盘，避免 NPU 结果反向影响 golden 定义。

## 4. 问题根源

### 4.1 直接根因：main block 未按真实 N 裁剪

原 kernel 的 main-block 路径直接使用固定宽度：

```cpp
auto tileN = blockScheduler.n0Tile;
```

该值描述的是内部 tile 宽度，不保证最后一个 tile 全部属于逻辑有效区。tail block 已有边界裁剪，但 main block 原先没有等价保护。

当 scheduler 因对齐和切核结果将最后一个含 padding 的 tile 判定为 main block 时，AIV 会按完整 tile 反量化，AIC 也会按完整 tile 计算并写回 C。最终 `GetTile(tensorC, ..., MakeShape(tileM, tileN))` 获得了超出逻辑 N 的范围。

### 4.2 Shape 推导

真实 N 为：

```text
N = 5368
```

NZ 内部按 16 对齐：

```text
alignedN = CeilAlign(5368, 16) = 5376
paddingN = 5376 - 5368 = 8
```

最后一个 256 列 tile：

```text
coordN = 5120
内部 tileN = 256
真实有效 tileN = 5368 - 5120 = 248
```

原实现写出 256 个元素，其中最后 8 个不属于当前逻辑行：

```text
有效的 248 个 -> rowX, col5120..5367
多写的 8 个   -> rowX+1, col0..7
```

padding weight/scale 通常是补零数据，因此越界写入值表现为 0。这解释了为什么第一行本身正常，而从下一行开始前 8 个元素被上一行尾部覆写。

### 4.3 为什么 28 核更容易触发

28 AICore 下，典型切分为：

```text
cubeNumBlocksM = 4
cubeNumBlocksN = 7
```

NZ 场景先将 N 转为 n1 粒度：

```text
nSize = CeilDiv(5368, 16) = 336
mainL1SizeDefault = 256 / 16 = 16
mainBlockCountDefault = 336 / 16 = 21
```

28 核对应的 N 分块满足：

```text
336 % (16 * 7) == 0
```

tiling 因此可能判定不存在 tail block，将最后一个包含 8 列 padding 的 tile 归入 main block。该判断对内部对齐空间是成立的，但 kernel 随后错误地把内部完整 tile 当成了逻辑有效输出。

32 核的典型 N 切分为 8，此时：

```text
336 % (16 * 8) = 80
```

更可能进入已有的 tail clamp 路径，所以相同逻辑 shape 不一定复现。

### 4.4 问题性质

该问题应归类为：

```text
逻辑 shape 与物理对齐 shape 混用
    -> main/tail 分类掩盖逻辑尾块
    -> tileN 未裁剪
    -> C 写回跨越逻辑行边界
    -> 表现为结构化精度异常
```

因此，调整 FP16/FP32 计算顺序、放宽误差阈值或修改量化 scale 都不能解决根因。

## 5. 解决方法

### 5.1 Kernel 修复

提交：

```text
8298db5980ce026c3c55d5cec264b9ac197484c6
```

修改文件：

```text
matmul/common/cmct/kernel/kernel_matmul_a_prefetch_b_antiquant.h
```

在 AIV prologue 和 AIC matmul/write-C 的 main-block 循环中增加相同的逻辑 N 保护：

```cpp
auto nSize = Get<1>(params.problemShape);

if (coordN >= nSize) {
    break;
}

auto tileN = Min(nSize - coordN, blockScheduler.n0Tile);
```

对问题 tile：

```text
tileN = Min(5368 - 5120, 256) = 248
```

修复效果：

- AIV 只读取并反量化真实有效的 248 列。
- AIC 只生成真实有效范围的 C tile。
- 写回 GM 时不会再写出 8 个 padding 元素。
- AIV 和 AIC 使用同一个有效 `tileN`，避免两条流水对边界理解不一致。

内部继续按 16 对齐组织 NZ 数据没有问题；必须保证对外可见的加载、计算和写回范围受逻辑 shape 约束。

### 5.2 编译与安装

使用以下命令构建 Ascend950 custom 包：

```bash
bash build.sh --pkg --soc=ascend950 --ops=weight_quant_batch_matmul_v2
```

构建产物：

```text
build_out/cann-ops-nn-custom_linux-x86_64.run
SHA256: 22ed4778c094db948b6c7da4d596a282536884234e273b7dfb41201cdb76e52c
```

安装位置：

```text
/usr/local/Ascend/cann-9.1.0-beta.3/opp/vendors/custom_nn
```

package staging 与最终安装的目标 kernel object SHA256 一致，vendor `load_priority=custom_nn`，排除了“编译了新代码但运行时仍加载旧 kernel”的干扰。

### 5.3 修复验证

测试在全新 Python 进程中完成，并同时设置：

```text
ACL_AICORE_NUM = 28
set_device_limit(cube_num=28, vector_num=56)
ACL_OP_COMPILER_CACHE_MODE = disable
```

运行时回读结果确认实际限制为 28 AIC / 56 AIV。

全量对比结果：

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| 比较元素数 | 178,255,176 | 178,255,176 |
| 容差外元素数 | 265,175 | 0 |
| 容差外比例 | 0.148761% | 0 |
| 第 0..7 列容差外元素数 | 265,175 | 0 |
| 第 8 列以后容差外元素数 | 0 | 0 |
| 存在容差外元素的行数 | 33,151 | 0 |
| 最大绝对误差 | 97.125 | 0.03125 |
| 前 8 列最大绝对误差 | 97.125 | 0.00390625 |
| 问题特征 | 存在 | 消失 |

修复后仍有 `11,421` 个 FP16 bit-level 非完全相等元素，但全部位于允许容差内，属于正常的实现级舍入差异，不再具有固定行首、固定列或清零模式。

## 6. 后续如何避免

### 6.1 明确区分逻辑范围与物理对齐范围

在 tiling data、scheduler 和 kernel 中分别保留：

```text
logicalN: 用户可见的真实 N
alignedN: NZ/硬件搬运需要的对齐 N
validTileN: 当前 tile 与 logicalN 相交后的有效宽度
```

禁止使用同一个 `nSize` 同时表达逻辑范围和对齐范围。变量名和结构体字段应显式体现语义。

### 6.2 每条路径都必须执行边界裁剪

不能认为“main block 一定完整、只有 tail block 才需要 clamp”。对于每个 tile，至少满足：

```text
coordN < logicalN
validTileN = min(configuredTileN, logicalN - coordN)
coordN + validTileN <= logicalN
```

该约束必须覆盖：

- GM -> L1/UB 搬入；
- weight/scale/offset 反量化；
- cube 输入和输出 tile；
- bias tile；
- C 的 GM 写回；
- main、tail、split-K、不同核型等所有分支。

### 6.3 Tiling 判定不能替代 kernel 防御

tiling 可以基于对齐后的空间优化 main/tail 分类，但 kernel 写回边界必须以原始 problem shape 为最终约束。即使 host tiling 将含 padding 的 tile 归为 main block，也不应造成越过逻辑输出的访问。

建议增加 tiling invariant 日志或断言：

```text
logicalN <= alignedN
lastCoordN < logicalN
lastCoordN + validTileN == logicalN
```

### 6.4 建立系统化尾块回归矩阵

新增回归不应只覆盖一个问题 shape，至少包含：

1. `N % 16 = 0..15` 的全部余数。
2. `N` 位于 256 tile 边界的 `-15..+15`。
3. 对齐 N 在 `tileN * cubeNumBlocksN` 下恰好整除，但真实 N 不整除的 case。
4. 28 核、32 核以及至少一个更小核数。
5. ND 和 NZ weight。
6. FP4、INT4、INT8 等共享 kernel 模板的 dtype。
7. `M=1`、`M=2`、M 尾块以及当前大 M case。
8. group size 边界和 K 非 group-size 整除 case。

其中 `M>=2` 很重要，因为跨行覆写在单行输出上可能被隐藏。

### 6.5 Golden 必须显式表达精度边界

golden 中禁止依赖隐式 dtype promotion。每一个精度阶段都应显式 cast 并断言 dtype：

```text
decode/dequant: FP32
dequant output boundary: FP16
cube input/accumulation/output: FP32
operator output: FP16
```

同时保留一个与矩阵库独立的小范围标量参考，避免 golden 与被测实现共享同一种错误。

### 6.6 全量比较并分析错误空间分布

抽样比较无法可靠发现行首覆写。CI 或问题复现至少输出：

- 全量容差外元素数；
- 最大绝对/相对误差；
- 按行、按列的 mismatch 分布；
- aligned 区域与 tail 区域分别统计；
- 全零行、固定前缀清零、重复行、行偏移等结构化特征；
- NaN/Inf 数量。

如果错误只集中在固定列数，并且列数等于 `alignedN - logicalN`，应优先检查写回边界而不是放宽精度阈值。

### 6.7 核数相关问题必须验证实际生效值

仅设置环境变量不足以证明核数已经生效。复现记录必须同时包含：

- 编译/tiling 选项；
- device limit 设置；
- device limit 回读；
- device 型号及 AIC:AIV 比例；
- compiler cache 是否关闭；
- 是否使用全新进程。

### 6.8 验证运行时确实加载了待测包

每次修复验证都应记录：

- source commit；
- `.run` 包 SHA256；
- 安装 vendor 路径及 load priority；
- package 中 kernel object 的 SHA256；
- 安装目录中对应 kernel object 的 SHA256；
- 测试进程使用的 CANN 环境。

只有 package 与安装文件一致，且新进程关闭缓存后运行，才能把结果归因到本次代码修改。

### 6.9 建议的合入门禁

修复类提交至少满足：

1. 问题 shape 在原环境下可以稳定复现。
2. golden 有独立自检并记录明确精度顺序。
3. 修复前错误签名与 shape 推导一致。
4. 修复后问题 shape 全量通过容差。
5. 对齐 N、非对齐 N、不同核数均无回归。
6. package 与安装 kernel hash 一致。
7. 测试结果包含可复现命令和 metadata，而不是只保留截图或少量输出值。

## 7. 遗留风险

- 当前已在 Ascend950、28 AIC / 56 AIV 和目标 shape 上完成实机验证。
- 修改位于共享 CMCT kernel 模板，需要继续覆盖使用相同模板的其他 dtype、layout 和 scheduler 分支。
- 当前问题路径为 `transA=false, transB=false, weight NZ, MXFP4`，其他 transpose/layout 组合仍需要独立回归。
- 容差内的 FP16 舍入差异是正常现象，但后续若改变反量化或 cube 精度边界，必须同步更新数值契约和测试，不能直接沿用本报告阈值。

## 8. 结论

问题根源是 main block 使用对齐后的固定 `tileN` 写回，没有受真实逻辑 N 限制。在特定 shape 和 28 核切分下，8 个 padding 列被误认为有效列并覆盖下一行开头，形成稳定的结构化“精度异常”。

通过在 AIV 和 AIC main-block 路径统一按 `problemShape.N` 裁剪 `tileN`，写回范围恢复到真实输出边界。修复后原问题特征消失，全量输出满足既定精度标准。

长期防护的重点不是扩大误差阈值，而是将逻辑 shape、物理对齐 shape 和有效 tile 范围明确分离，并把非对齐 shape、多核切分、全量误差空间分析和安装包身份校验纳入常规回归流程。

## 9. 相关文件

- `wqbmmv2_mxfp4_n_tail_issue_summary.md`
- `matmul/common/cmct/kernel/kernel_matmul_a_prefetch_b_antiquant.h`
- `matmul/weight_quant_batch_matmul_v2/tests/assets/wqbmm_a16w4_mxfp4_golden.py`
- `matmul/weight_quant_batch_matmul_v2/tests/assets/wqbmm_a16w4_torch_npu_repro.py`
- `/tmp/wqbmm_a16w4_28/npu_repro_metadata.json`
- `/tmp/wqbmm_a16w4_28_after_fix/npu_repro_metadata.json`
