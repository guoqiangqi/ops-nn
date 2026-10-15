# GroupedMatmulSituQuant A5 基线对齐、tiling 复核与业务 shape 验证

> 日期：2026-10-15  
> 目标平台：Ascend 950 / arch35 / dav-3510  
> 结论优先级：本文取代本目录中早期关于 `baseM=64`、`INT8 y + FP32 row scale`
> 的阶段性结论。

> **构建边界补充：** 本文最初所说的“直接实例化单算子实现”曾通过跨算子私有
> `op_kernel` include 完成，源码树内可解析，但算子独立打包后不可解析。现已将相同
> RegBase 实现完整本地化到融合算子目录；算法仍与 A5 基线逐行一致。详见
> [compile_fix_vector_localization.md](./compile_fix_vector_localization.md)。

## 1. 结论

1. 需要调整 tiling，不是因为“融合算子必须自己发明一套切块”，而是
   ops-tensor 组件只消费 host 给出的 tiling DTO，并不代替算子生成这些参数。
   原融合算子传入的 `baseM` 和 N 块划分与 A5 GMM 基线不同，即使底层使用
   同一个 scheduler，实际工作量分配也会不同。
2. A5 MX GMM 基线是固定 `baseM=256`，并对 N 方向按 AIC 数做 128–256 之间的
   均匀重切分。先前为了隔离 `mx_m_tail_baseM` 问题而改成的 M64 是实验性策略，
   不是 A5 基线策略，本轮已撤回。
3. 更根本的偏差在后处理语义：A5 `situ_mx_quant` 输出是
   `E4M3 [M,H] + E8M0 [M,ceil(H/64),2]`，早期融合版却是逐行
   `INT8 [M,H] + FP32 [M]`。两者不只是数据类型不同，分组、scale 算法、核间分工和精度标准都不同。
4. 本轮不再继续修补旧的 Situ/absmax/INT8 kernel，而是在融合 kernel 中实例化
   本地化的 arch35 `SituMxQuantAxisLast<BF16,E4M3,RINT>`。本地文件的函数体与
   `quant/situ_mx_quant` A5 基线逐行一致，使 `empty_experts`、`M tail`、
   `linear_beta=0` 都走相同设备端计算逻辑，同时满足算子独立打包要求。
5. Stage 1 的 MX GMM 仍然复用 ops-tensor 现有组件，没有自研 MMAD、weight prologue
   或 scheduler。融合仓只保留一层与官方 GMM adapter 同构的参数适配。

## 2. 基线与证据范围

### 2.1 GMM 单算子

审核路径：

- `/Users/sukie/Library/CloudStorage/OneDrive-个人/GIT/ops-transformer/gmm/grouped_matmul/op_kernel/arch35`
- `/Users/sukie/Library/CloudStorage/OneDrive-个人/GIT/ops-transformer/gmm/grouped_matmul/op_host/op_tiling/arch35/grouped_weight_quant_batch_matmul_tiling.cpp`
- `/Users/sukie/Library/CloudStorage/OneDrive-个人/GIT/ops-transformer/gmm/grouped_matmul/op_host/op_tiling/arch35/grouped_weight_quant_batch_matmul_tiling.h`

可直接从 host tiling 代码确认：

- `BASIC_BLOCK_BASE_M=256`；
- `BASIC_BLOCK_BASE_N=256`；
- `BASIC_BLOCK_BASE_N_MIN=128`；
- MX 分支的 `SetMatMulTiling()` 固定写入 M256/N256/K64 的 MMAD 基本几何；
- `CalcResplitTiling()` 根据 N、AIC 数、expert 数和 NZ C0 对 N 尾块重切分；
- `SetBaseTiling()` 再将最终的总主块数、尾块数和尾块宽度传给设备端 scheduler。

### 2.2 SituMxQuant 单算子

审核路径：

- `quant/situ_mx_quant/op_host/arch35/situ_mx_quant_tiling_arch35.cpp`
- `quant/situ_mx_quant/op_kernel/arch35/situ_mx_quant_axis_last.h`
- `quant/situ_mx_quant/op_kernel/arch35/situ_mx_quant_common.h`
- `quant/situ_mx_quant/examples/arch35/test_aclnn_situ_mx_quant.cpp`

单算子的 axis-last FP8 路径是：

1. 输入 `BF16 [M,2H]`，以 `1×256` 为基本 UB 块；
2. 在 AIV 上做 Situ，中间结果保存为 BF16；
3. 每 32 个值提取最大 BF16 exponent，按 OCP MX 规则生成 E8M0 scale；
4. 乘以 scale 的倒数，用 RINT cast 得到 E4M3；
5. host tiling 先根据 UB 算每批可容纳的 M/N 块数，再在所有 AIV 上构建 M×N 核网格。

### 2.3 ops-tensor 组件

当前 adapter `op_kernel/arch35/gmsq_gmm_mx.h` 使用：

- `GroupedMatmulWithWeightQuantMx` dispatch policy；
- `BlockMmad` + `ScaleANDLayoutPtn` + `ScaleBDNLayoutPtn`；
- `BlockSchedulerWqgmmNResplit`；
- `GroupedWeightPrologueMx`；
- `GmmWeightQuantMxKernel`。

与新版 ops 仓的
`gmm/grouped_matmul/op_kernel/arch35/quant_adaptive_sliding_window_templates/gmm_weight_quant_tensor_api_mx_kernel.h`
逐项对比后，类型、layout、scheduler、prologue、MMAD 及参数顺序一致。

要区分两层“沿用”：

| 层次 | 是否由 ops-tensor 沿用 | 谁负责 |
| --- | --- | --- |
| AIV FP4→FP8/scaleB prologue | 是 | `GroupedWeightPrologueMx` |
| AIC MMAD、L1/UB 双缓冲、ready/free 同步 | 是 | `GmmWeightQuantMxKernel` / `BlockMmad` |
| tile 在 expert/M/N 方向的设备端遍历 | 是 | `BlockSchedulerWqgmmNResplit` |
| `baseM`、N 主/尾块宽度和数量 | 否 | 算子 host tiling 计算并填 DTO |
| 平台 AIC/AIV/UB 容量获取 | 否 | 算子 host tiling |
| SituMxQuant 切块 | 否（它不属于 GMM 组件） | 复用 `situ_mx_quant` 单算子规则 |

因此，“GMM 使用的 Tensor 组件是否沿用了组件 tiling”的准确回答是：
沿用了组件的 **device scheduler 和 tiling DTO 契约**，但 host 侧的具体数值并不由组件自动生成。

## 3. A5 业务 shape 拆解

用户给定的整链路为：

```text
GMM:
  x              [1539,3584]                      E4M3 ND
  weight storage [28,112,384,16,32]              E2M1 FRACTAL_NZ
  scaleB         [28,6144,56,2]                  E8M0 NCHW
  groupList      [28]                            INT64
  scaleA         [1539,56,2]                     E8M0 NCL/ND logical
  gmmOut         [1539,6144]                     BF16 ND

SituMxQuant:
  input          [1539,6144]                     BF16 ND
  y              [1539,3072]                     E4M3 ND
  yScale         [1539,48,2]                     E8M0 ND
```

维度对应：

- `112=3584/32`，是 FP4 weight ZN 的 K-block 数；
- `384=6144/16`，是 N-block 数；
- `56×2=112=3584/32`，scaleA/scaleB 每 32 个 K 值一个 E8M0 scale；
- `3072=6144/2`，Situ 将 gate/up 两半合成一半宽度；
- `48×2=96=3072/32`，yScale 每 32 个输出一个 scale。

本轮在 ST 中新增 `a5_business_m1539_e28`，group length 为 27 个 55 加 1 个 54，
总和为 1539；同时在 host tiling UT 中新增同 shape。

## 4. tiling 逐项比较

### 4.1 修改前的 nn 融合实现

| 项目 | 早期融合实现 | 问题 |
| --- | --- | --- |
| GMM `baseM` | 按 M 选 16/64/256 | 与 A5 MX GMM 固定 M256 不同；M64 只是为了排查 M-tail |
| GMM N 分块 | 简单分解 256/128/64，不充分结合核数 | N=6144 时为 24 个 N256，不能一轮铺满 32 AIC |
| Stage 2 分核 | 仅按 M 行分核 | 小 M 时大量 AIV 空闲，不会用 N 方向补并行度 |
| Stage 2 量化 | 全行 absmax/127，INT8 + FP32 scale | 与 A5 每 32 值的 MX 共享指数语义不同 |
| 精度边界 | 自定义归约/尾行/无 linear-beta 分支 | 与单算子不是同一实现，反复修补仍可以发生分支漂移 |

为什么当时会调整 M 切块：当时已经排除 FP4 解包，错误只在 M-tail 场景稳定出现，
所以将 `baseM` 改成 64 是一个有效的“控制变量”实验：它会改变尾块起点、scheduler 任务数和
prologue/MMAD 的 credit 序列。但在拿到明确 A5 基线后，这个实验性规则不能当成产品结论。

### 4.2 当前对齐实现

GMM host tiling 现在直接移植 A5 `CalcResplitTiling()` 的三段判断：

1. `N % (AIC*256) == 0`：每核同数量的 N256 主块；
2. `N > AIC*128`：保证铺满 AIC，将尾部均匀分成 128–256 的 C0 对齐块；
3. `N <= AIC*128`：优先保证单块不过小，如 expert×N-block 已足以铺核则按主块数分，
   否则可以减少 N 任务数。

SituMxQuant host tiling 与单算子的计算顺序一致：

1. `dimNBlockNum=ceil(H/256)`；
2. 按输入、输出、scale、Situ 中间量和指数 scratch 计算一个 `1×256` 单元的 UB 字节数；
3. 计算 UB 一批可容纳的 N-block 数和 M 行数；
4. `mCore=min(M,AIV)`，如 M 不足以用满 AIV，再用 `nCore=min(AIV/mCore,dimNBlockNum)` 扩展 N 并行度。

### 4.3 A5 shape 的具体 tiling 结果

以 32 AIC / 64 AIV / 245760 B UB 为例：

#### GMM

- `baseM=256`；
- `N=6144 > 32*128`，进入满核尾块重切分；
- 无 N256 主块；
- `6144/32=192`，得到 32 个 N192 尾块；
- 每个 expert 只有 54/55 行，每个 expert 只需一个 M tile；
- 总 tile 数 `28*32=896`。

注意：`baseM=256` 表示组件的上限基本几何，不表示会读写 256 行有效数据；
scheduler 依据 groupList 对最后/唯一个 M tile 做真实 54/55 行的 tail 控制。

#### SituMxQuant

- `H=3072`，`dimNBlockNum=3072/256=12`；
- 一个 `1×256` FP8 单元占 3120 B UB；
- 可用 UB 为 `245760-160=245600 B`，可容纳 78 个基本单元；
- 一批放入 12 个 N-block 和 6 行；
- `M>AIV`，因此 `mCore=64`、`nCore=1`、`usedCore=64`；
- 1539 行分给 64 核：3 个核处理 25 行，61 个核处理 24 行。

#### workspace

Stage 1 与 Stage 2 之间仍有完整 BF16 中间量：

```text
1539 * 6144 * sizeof(BF16) = 18,911,232 bytes
```

它已经 512 B 对齐。除此外 runtime 还会在 workspace 计数中加 16 MiB system area。

## 5. 代码修改

### 5.1 kernel 与 tiling data

- 删除旧 `op_kernel/arch35/gmsq_dsq_kernel.h`；
- `grouped_matmul_situ_quant.cpp` 在 GMM 后保留 `SyncAll()`，AIV 上直接复用
  `SituMxQuantAxisLast<bfloat16_t, fp8_e4m3fn_t, hasLinearBeta, CAST_RINT>`；
- 用 runtime `hasLinearBeta` 选择编译期 bool 模板，避免 `linear_beta=0` 时求倒数；
- arch3510 上在 Stage 2 前后保存/恢复 overflow mode，与 standalone kernel 行为一致；
- tiling data 直接嵌入 `SituMxQuantTilingData`，避免两份 DTO 各自演化。

### 5.2 host tiling

- 删除 16/64/256 `SelectMxBaseM()`，恢复 A5 固定 M256；
- 移植 core-aware N-resplit；
- 移植 SituMxQuant 的 UB 容量和 M×N 核网格计算；
- scaleB 强制 `[E,N,K/64,2]`，scaleA 强制 `[M,K/64,2]`；
- `beta<=0` 按 standalone 契约拒绝；
- workspace 仅保留 BF16 GMM 输出，删除旧 Stage 2 的自定义 workspace 参数。

### 5.3 接口

从 OpDef、InferShape、Graph Proto、aclnn、l0op 到 Torch wrapper 全部改为：

```text
y       E4M3 [M,N/2]
y_scale E8M0 [M,ceil((N/2)/64),2]
```

Torch 层的 `uint8` 只是 raw-code carrier，C++ wrapper 创建 ACL tensor 时会明确标注
`ACL_FLOAT8_E4M3FN`、`ACL_FLOAT4_E2M1`、`ACL_FLOAT8_E8M0`，不发生额外热路转换。

### 5.4 验证

- host tiling UT 检查 A5 shape 的 `baseM=256`、32×192 N-resplit、Situ 输出维度和 workspace；
- ST 增加 A5 shape，保留 `empty_experts`、`mx_m_tail_baseM`、`linear_beta_off`等回归场景；
- `--suite all-business` 一键覆盖 A5 shape 与原有 M=1/128/512/1024/21504/25600/516096/512000；
- 精度门限改为与 standalone SituMxQuant example 一致：E4M3 在 1 ULP（0.112 相对误差）
  以内，E8M0 code 差不超过 1。CPU 和 AIV 使用不同的 tanh/sigmoid 实现，要求 raw code
  全等会制造假失败。

## 6. 精度问题为什么先前反复修不好

先前的修改是在一个不同的 Stage 2 契约上修补局部症状：

- 修归约步骤不能将“全行 INT8 scale”变成“每 32 值的 E8M0 共享指数”；
- 修 M-tail 不能解决 standalone SituMxQuant 实际使用 M×N 核网格的事实；
- `linear_beta=0` 不只是一个 if，standalone 通过模板 bool 完全剪掉求倒数和该分支；
- empty expert 会改变 GMM scheduler 的 expert 起点和尾块，但 SituMxQuant 应只看已经连续的
  `[M,2H]` BF16；如后段仍携带与 expert 相关的假设，就容易受影响。

所以本轮的解法是“收窄自定义逻辑，共享单一源实现”，而不是再加一层 case-specific 补丁。

## 7. 流水、性能与当前局限

### 已有的流水

Stage 1 内部，AIV weight prologue 和 AIC MMAD 是生产者/消费者流水：多个 UB slot 提前取数，
L1 ping-pong 缓冲当前/下一个 weight tile，ready/free flag 防止 AIC 读到未准备好的 tile
或 AIV 覆盖未消费的 tile。这是 profiler 中 Cube 和 Vector engine 时间可以部分重叠的原因。

### 还没有的流水

GMM 与 SituMxQuant 之间仍有 `AscendC::SyncAll()`。Stage 2 必须在完整 BF16 中间量全部可见后开始，
所以目前没有“某个 GMM tile 一写完就立即做 SituMxQuant”的跨阶段流水。

### 与两个单算子基线仍不同的地方

1. 单算子是两次 launch，融合版是一次 mixed launch + 核内屏障；
2. 融合版必须自己保留 BF16 workspace 作为两段交界；
3. 同一次 launch 的 blockDim 以 AIC 数为单位，Stage 2 使用 1:2 mixed task 中的所有 AIV index；
4. host tiling 在 nn 仓中重建了两个单算子需要的子 DTO，因为不能在一次 op tiling 中
   直接调用两个独立算子的完整 host 注册流程。

### 风险和后续优化

- 本机无 Ascend 950 板端时，只能做静态检查和 host UT 构建尝试；精度“已解决”必须以
  `--suite regression` 板端结果为准；
- 性能需重新测量；早期 140 us 数据对应的是旧 INT8 Stage 2，不能直接当成
  新 E4M3/E8M0 接口的结果；
- 如果 profiler 证明 BF16 GM 写回+读取+屏障成为主瓶颈，下一阶段才值得在 ops-tensor
  中新增 SituMxQuant epilogue/tile consumer；这是组件级改造，应在当前基线正确性通过后再做；
- 目前 Torch 输出是 `uint8` carrier，上层业务如要使用 native MX dtype，需要与其 torch_npu
  版本的 dtype 暴露方式对齐；
- 当前只实现 `MXFP8(E4M3) × MXFP4(E2M1)`，无 bias，K/N 需 64 对齐，没有保留 INT8 入参分支。

## 8. 建议的板端验证顺序

```bash
# 1. 构建
bash build.sh -R matmul/grouped_matmul_situ_quant -cu ascend950

# 2. 先跑三个历史问题和其他边界
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --suite regression

# 3. 单跑 A5 shape 精度
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --only a5_business_m1539_e28

# 4. 小业务集
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --suite business

# 5. 最后才跑大内存业务集
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --suite all-business

# 6. 将 A5 shape 与 M=1024 分别做性能采样
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --only a5_business_m1539_e28 --benchmark --warmup 20 --repeats 100
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --only business_m1024 --benchmark --warmup 20 --repeats 100
```

建议 profiler 同时记录：总 kernel 时间、Cube busy、Vector busy、`SyncAll` 前后时间、BF16 workspace
读写带宽、AIC/AIV occupancy。只有这些数据才能判断下一步是继续优化 host tiling，
还是需要把 SituMxQuant 下沉到 ops-tensor epilogue。

## 9. 本机已完成与未完成的验证

已完成：

- 两个 Python 文件通过 `py_compile`；
- 对 `N=64..65536` 的 1024 个 64 对齐值和 `E∈{1,2,14,28,64}` 做了公式级交叉检查，
  共 5120 个组合，当前 `BuildA5MxNResplit()` 与基线三段逻辑输出一致；
- A5 shape 的公式结果为 `cubeNumBlocksN=32`、`mainBlockCount=0`、
  `firstTailBlockSize=192`、`firstTailBlockCount=32`；
- 本次修改范围的 `git diff --check` 通过。

未完成：

- macOS 系统只有 GNU bash 3.2，执行
  `bash build.sh -R matmul/grouped_matmul_situ_quant -cu ascend950` 在 `build.sh:15`
  遇到 `declare -A: invalid option`，是构建入口要求 bash 4+ 而非当前算子源码报错；
- 本机没有 Ascend 950，未执行 host UT 二进制、kernel 编译、NPU 精度、profiler 和性能实测。
