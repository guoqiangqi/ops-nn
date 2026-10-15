# 2026-10-15 17:21:32 CST — GroupedMatmulSituQuant：精度复盘、小 shape 优化解释与 FP4/FP8 路线

> **2026-10-15 17:21:32 CST Phase B/C/D 实现：** 按最新约束，未改动
> `quant/situ_mx_quant` 和其他 ops-nn 算子，也未删除 fusion-local SiTU 快照。ops-tensor 的作用、
> prologue/epilogue 定义、L0C/UB 资源冲突定位、Phase B/C/D 代码和验证记录见
> [ops_tensor_phase_bcd_implementation.md](./ops_tensor_phase_bcd_implementation.md)。

> **2026-10-15 15:17:11 CST 组件化审核：** 当前实现是否需要在 ops-tensor
> 新建文件、现有 MX/SwiGLU 组件与 SiTU A8W4 路径的差异、推荐文件边界和分阶段迁移方案见
> [ops_tensor_componentization_audit.md](./ops_tensor_componentization_audit.md)。结论是：仓内去重不要求
> 修改 ops-tensor；要消除 BF16 workspace 和 `SyncAll()`，则需要新增正式 SiTU epilogue 与
> A8W4 fused kernel，不能把当前本地快照原样搬过去。

> **2026-10-15 调用链修复：** 安装包编译通过后出现的
> `MX scaleA must be [M,K/64,2]` 是 Torch→ACL 描述符 storage shape 被压平导致，
> 修复、example 和漏检复盘见
> [runtime_scalea_descriptor_fix.md](./runtime_scalea_descriptor_fix.md)。

> **2026-10-15 构建修复：** 跨算子 include 导致的
> `situ_mx_quant_tiling_data.h not found` 原因、完整 Vector 本地化方案和修改验证见
> [compile_fix_vector_localization.md](./compile_fix_vector_localization.md)。

> **2026-10-15 第四轮更正：** A5 单算子基线已明确为 MXFP8×MXFP4 GMM
> 加 SituMxQuant，当前接口、M256/N-resplit tiling、E4M3+E8M0 输出和
> `1539×3584` 业务 shape 以
> [a5_baseline_alignment.md](./a5_baseline_alignment.md) 为准。本文其余内容保留为方案演进和失败定位记录。

> **2026-10-14 第三轮更新：** 最新的纯 MX 收口、M-tail 修复、140 us 流水分析和
> 全业务 shape 验证入口见 [mx_only_pipeline_precision_cleanup.md](./mx_only_pipeline_precision_cleanup.md)。
> 本文前面的 INT8/INT4 方案仅保留为历史定位记录，已不是当前算子接口。

> **阅读说明（2026-10-14 第二轮更新）：** 1--11 节保留了前两次修改和被上板
> 结果否定的推理过程；其中“恢复第二次 `WholeReduceMax`”已被新的仓内证据否定。
> 当前结论和代码以第 12 节为准，前文与第 12 节冲突的内容只作失败过程记录。

## 1. 先给结论

1. 上一版把三个精度失败归因于末 expert 单 tile 的 tail split，这个结论已被
   上板结果否定。该局部调度器 workaround 已撤销。
2. packed INT4 和 pre-expanded INT8 在相同三个 case 上失败，所以 Stage-0 INT4 解包不是根因；
   故障一定在两条路径共用的 Stage-1 GMM 或 Stage-2 SituQuant。
3. 第二轮查到同仓小 shape 修复提交 `90360d838`：维护版明确删除额外
   `WholeReduceMax`，并使用专用 `Sigmoid` + 原地 `Tanh`。当前融合代码已改为这一
   计算序；“恢复第二次归约”是已撤回的失败假设，详见第 12 节。
4. 小 shape 从约 2000 us 降到 400 us 量级的主要原因，不是 GMM 数学变快，而是把
   301056 个过小的权重解包任务合并成大批次。32 是首轮保守批量，不是核数、线程数或
   硬件强制数；后续已改为 56。
5. 当前算子的矩阵输入契约仍是 `A=INT8`，`B=packed INT4` 或“预展开但数值仍只在
   INT4 范围”的 `INT8 NZ`。它现在不接受 FP8/FP4 矩阵输入。
6. 如果允许改变上游输入，950 上最值得做的新路径是 `A=MXFP8 E4M3, B=MXFP4 E2M1`。
   ops-tensor 已有专用 grouped weight-prologue 组件，vllm-ascend 也已有 `W4A8_MXFP`
   checkpoint/runtime 链路。但它不是把 INT4 dtype 字段改名为 FP4，而是一套新量化格式、新 scale
   和新 kernel dispatch。
7. 不能在没有 950 实测时承诺 FP4/FP8 新路径一定不劣于 A3 279 us。已实测能做到
   这个目标的是当前 pre-expanded INT8 路径：242.979 us，代价是权重常驻约 294 MiB。

## 2. 三个精度问题：为什么上一版没有修好

> 本节是第一轮假设的历史记录。其中对额外 `WholeReduceMax` 的结论已被第 12 节
> 中的维护版代码和修复提交否定，当前实现不使用该额外归约。

### 2.1 新实测提供的关键排除证据

三个失败用例是：

| case | E/M/K/N | group length | 已观测错误比例 |
| --- | --- | --- | ---: |
| `empty_experts` | 4/16/256/64 | `[0,8,0,8]` | 6.2% |
| `m_tail_baseM` | 2/300/512/256 | `[256,44]` | 1% |
| `linear_beta_off` | 2/32/256/64 | `[16,16]` | 6.2% |

两种权重路径的区别只在 Stage-0：

```text
packed INT4:       INT4 C0=64 --Stage-0--> INT8 C0=32 --Stage-1/2--> y
pre-expanded INT8:                 INT8 C0=32 --Stage-1/2--> y
```

两条路径在同三个 case 上同样错，因此可以排除：

- INT4 nibble 解包正负号错误；
- 32/56 批次的 K-block 排序错误；
- C0=64 拆成两个 C0=32 的 DMA 错误；
- 空 expert 的 Stage-0 跳过逻辑。

上一版调度器修改后错误不变，所以“末 expert 单 tile 二次切分”也被排除。代码现已
恢复 `Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit`，不保留没有实测支持的分支。

### 2.2 基线计算链路和融合移植差异

这里的“K3 基线”指计算逻辑参考，不是说 vllm-ascend 的独立
`dequant_situ_quant` 可以直接在 arch35 上运行。该 situ 算子没有 arch35 注册；
融合算子是把它的 K3 数学和量化顺序移植到 950，并针对 dav_3510 做了
out-of-place Tanh 等必要适配。因此本次不是在 950 上调用一个不支持的基线算子。

K3 BF16 dynamic 基线每行做：

```text
BF16 GMM output
  -> FP32
  -> gate = beta*tanh(gate/beta)*sigmoid(gate)
  -> up   = linearBeta*tanh(up/linearBeta)  (linearBeta<=0 时跳过)
  -> situ = gate*up
  -> abs(situ)
  -> ComputeReduceMax
  -> WholeReduceMax(..., mask=64)           # 基线保留的第二级归约
  -> scale = max/127, max<=0 时 scale=1
  -> situ/scale
  -> FP32 --RINT--> INT32 --deq=1--> FP16 --TRUNC--> INT8
```

融合端为了适配 dav_3510，将 in-place `Tanh(gate, gate)` 改成了 out-of-place Tanh，并增大了 UB
临时区。这个改动保持数学次序，是必要的平台适配。但同时曾将基线在 `ComputeReduceMax`
之后的第二次 `WholeReduceMax` 删掉，理由是“前一个函数已经得到了 max”。

这个简化不可靠：AscendC 向量归约产生的 UB 中间布局是设备原语契约，不能只看 C++ 函数名就当成
`temp[0]` 已经是最终标量。一旦取到的 absmax 不是全行最大值，后面的 scale 和该行所有
量化值都会受影响，这与“两条 weight 路径同错”相符。

### 2.3 本次代码修改

- `gmsq_gmm_blaze.h`：删除未能解决问题的 `GmsqBlockScheduler`，恢复 ops-tensor 原生调度器。
- `gmsq_dsq_kernel.h`：在 `ComputeReduceMax(temp)` 后恢复与 K3 源码参数完全一致的第二次
  `WholeReduceMax`，并保留 V pipe barrier。
- out-of-place Tanh 不回退，因为 dav_3510 不允许该 Tanh 源/目重叠。

这次修改的性能风险很小：只是每行多一次 64 元素向量归约，不会恢复 30 万个 Stage-0
小任务，也不改变 GMM tile。但是还不能写成“精度已修复”，因为当前机器无 950 环境。

### 2.4 上板闭环方法

```bash
bash build.sh -R matmul/grouped_matmul_situ_quant -cu ascend950

python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --only empty_experts --weight-path both
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --only m_tail_baseM --weight-path both
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --only linear_beta_off --weight-path both
```

闭环标准：`y` 满足 `rtol=0, atol=1`，`y_scale` 满足 `rtol=5e-3, atol=1e-5`，且 packed/
expanded 都通过。如果还失败，不再同时猜 Stage-1 和 Stage-2，而是加一个 debug 输出或拆分
测试，对比融合 Stage-1 的 BF16 `gmmOut` 与独立 GMM 输出：

- `gmmOut` 已经不同：继续查 FixPipe scale 编码、per-token epilogue 和块覆盖；
- `gmmOut` 一致而最终输出不同：只查 Situ/absmax/cast 链路。

这是比继续改调度器更可证伪的下一步。

## 3. 用人话解释：为什么当时是 32

### 3.1 先澄清“32”是什么

32 不是 32 个核、不是 32 个线程，也不是每次只算 32 个数。它表示：

> 一个 AIV 工人进一次临时仓库 UB，一口气搬运并解包 32 块连续的 `K16 x N64` 权重。

一块 `16 x 64` INT4 只有 512 B。旧代码每处理 512 B 就要完整做一遍：

1. 算地址；
2. GM 搬到 UB；
3. queue 申请、入队、出队、释放；
4. INT4 -> FP16 -> INT8 两次 cast；
5. 再分成两个 C0=32 写回 GM。

这像运 30 万本书时，每辆车只装一本书。书本身很轻，但发车、登记、开门、关门的成本
远大于搬书。所以 M 再小，都要先付接近 2 ms 的固定解包费用。

### 3.2 为什么首轮选 32

业务 K=3584，每块包含 K 方向 16 个值，因此一个 N64 切片有：

```text
3584 / 16 = 224 个 K-block
```

选 32 有三个很实在的原因：

- 物理布局上，这 32 块在 GM 里是连续的，能一次 DMA 搬进来；
- `224 / 32 = 7`，刚好整除，业务 shape 不会多一批尾块；
- 32 块在 UB 里的临时空间是安全的：

```text
packed INT4 输入  = 32 * 512 B  = 16 KiB
INT8 输出         = 32 * 1024 B = 32 KiB
FP16 cast 中间区  = 32 * 2048 B = 64 KiB
转置/辅助区                       0.5 KiB
合计约                           112.5 KiB
```

它是“先幅降低任务数，又不冒 UB 溢出风险”的保守工程值，不是理论最优常数。

原来的工作项数：

```text
14 experts * 96 个 N64 block * 224 个 K16 block = 301056
```

改成每批 32 块后：

```text
14 * 96 * (224/32) = 9408
```

数学上仍解包同样多的 INT4 数据，但管理成本大约少了 32 倍。写回时也不再每块发两次
DMA，而是用两次 2D DMA 把整批的前 32 列和后 32 列分别收集好。这就是约 2000 us
掉到 400 us 量级的主体收益。

### 3.3 为什么后来又改成 56

32 证明批处理方向正确后，继续在 UB 容量内增大批量。56 同样整除 224：

```text
224 / 56 = 4 批
14 * 96 * 4 = 5376 个工作项
```

56 批量约用 `28 + 56 + 112 + 0.5 = 196.5 KiB` UB，在当前约 240 KiB 可用预算内。
64 也只需 4 批，但占更多 UB，且 224 不能被 64 整除，最后是部分批。所以 56 比 64 更稳妥。
从 32 到 56 只是继续减少固定开销，因此只带来从 440+ us 到约 426 us 的小幅收益；
大跳变是从 1 到 32。

## 4. 当前输入到底支持什么

不要把“PyTorch carrier dtype”、“数学元素类型”和“硬件布局”混在一起。

| 路径 | A 数学类型 | B 数学类型 | Python/算子 carrier | 说明 |
| --- | --- | --- | --- | --- |
| packed 兼容路 | INT8 | signed INT4 `[-8,7]` | B 用 INT32 5D 承载 packed nibble | forward 执行 Stage-0 |
| pre-expanded 快路 | INT8 | 仍是 `[-8,7]` 的整数权重 | B 是 INT8 C0=32 NZ | 只是存储展开，不是 W8 重量化 |

当前 OpDef 中 `x` 两个二进制组合都是 INT8，`weight` 分别是 INT4/INT8；kernel 最终走
INT8 x INT8 FixPipe GMM。因此“当前算子可以收 INT8 weight”是对的，但这个 INT8 入参是
已排好 C0=32 NZ 的 carrier，不是任意 ND INT8 权重，也不是将有效精度扩展到 8 bit。

## 5. FP8/FP4 能否实现，改动大不大

下表中的“A/B”只指矩阵；group list 仍是 INT64，MX scale 为 FP8 E8M0，Situ 输出仍可以保持
INT8 + FP32 scale。

| 方案 | 950 组件现状 | 建议 | 改动/风险 |
| --- | --- | --- | --- |
| A=FP8, B=FP8 | ops-tensor `kernel_qgmm_mx.h` 已支持同 bit-width MXFP8 | 可实现 | 中等；需 A/B E4M3 + E8M0 scale 和新 tiling/dispatch |
| A=FP4, B=FP4 | 同一 QGMM MX 支持同 bit-width MXFP4 | 可实现，但不是首选 | 中到大；A 的动态 FP4 量化、scale 和精度风险都更大 |
| A=FP8, B=FP4 | ops-tensor 已有 `kernel_wqgmm_mix_weight_prologue.h` | **最值得做的新路径** | 中等；组件可复用，但 API/tiling/vLLM/checkpoint 都要接通 |
| A 保持 INT8, B=FP4 | 无可直接复用的 INT8xFP4 MX GMM | 不建议作为首路 | 大；要么 B 转 INT8，要么 A 转 FP8，都引入热路径开销/新数值契约 |
| A 保持 INT8, B=FP8 | 无当前融合契约的 INT8xFP8 直接组件 | 不建议 | 大；混合数制、scale 和 MMAD 路径都要新设计 |

ops-transformer 的 950 `GroupedMatmulWeightNz` checker 也印证了这个边界：它明确支持
INT8-INT4、FP8_E4M3-FP4_E2M1、FP8-FP8 和 FP4-FP4，但没有把 INT8-FP4 或 INT8-FP8 列为直接量化
组合。

### 5.1 为什么 FP8 x FP4 最合适复用现有组件

ops-tensor 的 `GroupedWeightPrologueMx` 专门解决“Cube 不直接按该存储形式消费 FP4 B”的问题：

```text
GM: packed MXFP4 weight + E8M0 scale
  -> AIV prologue: 按 tile 读入，转成 Cube 可消费的 FP8 E4M3 B'
  -> L1: 只保留当前 tile 的 B'
  -> AIC: MXFP8 A x B' + scaleA + scaleB
  -> BF16 GMM output
```

它与当前 packed INT4 路径的核心区别是：当前 Stage-0 先把**整份权重**展开到 GM workspace，
再启动 GMM；MX weight prologue 只把**当前 tile**在 AIV 上转换并直接送 L1，不生成整份
INT8 展开权重。因此它有机会同时保留 147 MiB 量级的 4-bit 常驻量和接近 INT8 快路的
时延。

局限是：该 kernel 目前静态断言 `BlockEpilogue=void`。第一版可先让它输出 BF16 到现有
`gmmOut` workspace，经过当前 barrier 后复用 Situ Stage-2，这样改 ops-tensor 最少。只有证明该
BF16 写回/同步是新瓶颈后，才值得扩展 ops-tensor 组件的 block epilogue 或将 Situ 接入新 kernel。

### 5.2 需要改哪些地方

#### ops-nn

- OpDef 新增 FP8/FP4 dtype 二进制组合，每个 input/output dtype 列表长度必须同步，避免再次出现
  `ascendc_bin_param_build.py ... input_dtype[idx] list index out of range`。
- 增加 `scale_a`/`scale_b` E8M0 输入，或对当前 scale 参数做版本化；不能复用 UINT64 FixPipe scale
  冒充 MX scale。
- InferShape/CheckSupport/tiling 增加 MX group-size（32）、layout、scale shape 和 workspace 计算。
- arch35 kernel 增加 dtype dispatch：INT 路径保持不动，MX 路径实例化 ops-tensor 现有组件。
- Torch wrapper/prepack 和 ST 新增真实 MXFP checkpoint 数据及精度/性能对比。

#### ops-tensor

- 第一阶段可不新写 MMAD/prologue，直接复用 `GmmWeightQuantMxKernel` +
  `GroupedWeightPrologueMx`。
- 需要新增的优先是适配层/稳定公共接口，不是另造一套 FP4 解包核。
- 如果后续要去掉 BF16 workspace，再为该 A8W4 kernel 设计可选 epilogue。这是第二阶段且改动大。

#### vllm-ascend/checkpoint

- 将模型 quant type 从 INT `W4A8_DYNAMIC` 切到 `W4A8_MXFP`，或为 FP8/FP8 选对应 MX 方案。
- loader 需传递 MXFP4 packed weight、E8M0 weight scale，激活端用 `npu_dynamic_mx_quant`生成
  FP8 E4M3 + E8M0 scale。
- fused op 调用处需把新 tensor/quant type 传到 ops-nn，不能继续把 MXFP4 carrier 当 INT4 解包。
- 现有 INT4 checkpoint 不能无损“换 dtype”成 FP4。最好从 BF16/FP16 原权重重做 MXFP4 量化；如果先
  反量化 INT4 再量化 FP4，会引入二次量化误差，必须重新做模型精度验证。

## 6. vllm-ascend 里右矩阵 weight dtype 由什么决定

结论：**不是 `dequant_situ_quant` 决定，也不是融合算子自己猜。**它由 checkpoint 量化描述决定，
vllm-ascend 再根据该描述选 quant scheme 和 loader。

### 6.1 当前 Kimi W4A8 INT 路径

1. `quant_model_description.json` 按层给出 `...weight -> W4A8_DYNAMIC`。
2. `modelslim_config.get_quant_type_for_layer()`/
   `get_linear_quant_type()` 读该值，对 gate/up 等 packed shard 还会检查类型一致。
3. registry 选中 `AscendW4A8DynamicFusedMoEMethod`，其 `QuantType.W4A8` 明确含义是
   `W=INT4, A=INT8`。
4. 旧版 checkpoint 用一个 int8 字节存一个 `[-8,7]` 值；新版用一个 int8 字节打包两个
   4-bit 值。loader 将 gate/up 合成 w13，转置、转 NZ，最后常用 int32 tensor 承载打包数据。
5. int32 只是 PyTorch/CANN 接口的 carrier：一个 int32 里装 8 个 INT4，不代表权重数学上是 INT32。
6. 真实 Kimi smoke test 将 safetensors 中 w1/w3 拼接，`maybe_trans_nz`后 `view(torch.int32)`，再传入
   `npu_grouped_matmul`；激活由 `npu_dynamic_quant` 生成 INT8 + per-token scale。

因此当前融合算子接到的右矩阵是 W4A8 INT checkpoint 链路的结果，不能在算子内部直接将其
解释成 FP4。

### 6.2 MXFP4 路径

compressed-tensors 配置在同时满足以下条件时选 `W4A8_MXFP`：

- format 是 `mxfp4-pack-quantized`；
- weight 是 FLOAT 4-bit；
- group strategy，group size=32；
- weight 静态量化。

`AscendW4A8MXFPDynamicFusedMoEMethod` 为权重分配 `uint8` packed storage（每字节两个 FP4）和
`uint8` E8M0 scale storage，在 runtime 指定：

```text
activation          = torch.float8_e4m3fn
weight              = torch_npu.float4_e2m1fn_x2
weight/activation scale = torch_npu.float8_e8m0fnu
group size          = 32
```

这是现有代码中将 INT4 改为“其他 4-bit 类型”的正确参考方案。但它改的不只是 weight：
A 从 INT8 变成 MXFP8，scale 从当前 UINT64/FP32 契约变成 E8M0 分组 scale，GMM kernel 也改成
MX 路径。

## 7. 性能判断：能不能保证不劣于 A3

### 已有硬证据

| 路径 | M=1024 实测 | 权重常驻 |
| --- | ---: | ---: |
| packed INT4，batch=56 | 426.587 us | 147 MiB |
| pre-expanded INT8 | 242.979 us | 294 MiB |
| A3 基线 | 279 us | 当前记录未拆分 |

所以如果目标只是“950 不劣于 A3 279 us”，现有 pre-expanded INT8 已经达到，不必为了
时延强行换数制。

### 对 MXFP8 x MXFP4 的合理预期

它有利因素是 4-bit 常驻、仅 tile 级转换到 L1、不需整权重 GM 展开；不利因素是
MX scale 读取、AIV prologue、FP8 激活生成，以及现有组件没有 Situ epilogue。它是最有希望同时
达到低内存和低时延的方案，但必须用同一 checkpoint、同一 group distribution 在 950 上 A/B，
不能在组件静态分析阶段保证 279 us。

## 8. 建议实施顺序

1. 此处原建议“恢复第二次 `WholeReduceMax`”已失效；当前应上板验证第 12 节的
   `Sigmoid + 原地 Tanh + 单次最终归约`，精度未闭环前不将其他数制变更混入。
2. 生产如可接受 294 MiB 权重，先用已实测 242.979 us 的 pre-expanded INT8。
3. 如必须保持约 147 MiB，建新的 MXFP8 x MXFP4 分支，首版复用 ops-tensor weight-prologue，仍输出
   BF16 workspace 给当前 Situ Stage-2。
4. 新分支达到精度后，实测分解 activation quant / weight prologue / GMM / Situ 时间。只在 BF16
   写回确认成为主瓶颈时，才扩展 ops-tensor epilogue 进一步融合。
5. FP8xFP8 和 FP4xFP4 可作为后续对照；不建议先从 INT8xFP4/FP8 新建一条无现成组件的混合
   MMAD 路径。

## 9. 本轮代码与参考位置

### 当前融合算子

- `matmul/grouped_matmul_situ_quant/op_kernel/arch35/gmsq_dsq_kernel.h`
- `matmul/grouped_matmul_situ_quant/op_kernel/arch35/gmsq_gmm_blaze.h`
- `matmul/grouped_matmul_situ_quant/op_kernel/arch35/gmsq_int4_weight_to_int8_preprocess.h`
- `matmul/grouped_matmul_situ_quant/op_host/grouped_matmul_situ_quant_def.cpp`
- `matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py`

### 基线/组件

- vllm-ascend `csrc/moe/dequant_situ_quant/op_kernel/dequant_situ_quant.h`
  `DequantSituQuantK3Kernel::DynamicQuant`
- ops-tensor `include/blaze/gemm/kernel/kernel_qgmm_mx.h`
- ops-tensor `include/blaze/gemm/kernel/kernel_qgmm_mx_activation_quant.h`
- ops-tensor `include/blaze/gemm/kernel/kernel_wqgmm_mix_weight_prologue.h`
- ops-tensor `examples/grouped_matmul/grouped_matmul_mx_a8w4/`
- ops-transformer `gmm/grouped_matmul/op_api/aclnn_grouped_matmul.cpp`
- ops-transformer `gmm/grouped_matmul/op_api/grouped_matmul_weight_quant_950_checker.cpp`

### vllm-ascend 类型和 loader

- `vllm_ascend/quantization/modelslim_config.py`
- `vllm_ascend/quantization/compressed_tensors_config.py`
- `vllm_ascend/quantization/quant_type.py`
- `vllm_ascend/quantization/quant_parser.py`
- `vllm_ascend/quantization/methods/w4a8.py`
- `vllm_ascend/quantization/methods/w4a8_mxfp4.py`
- `tests/e2e/nightly/single_node/ops/singlecard_ops/test_kimi_k3_weightnz_situ_pipeline.py`

## 10. 本地验证状态

- `git diff --check`：通过。
- 精度 ST 和 Torch wrapper 的 Python 语法编译：通过。
- 950 算子编译：本地 macOS 只有 Bash 3.2，`build.sh` 在第 15 行使用关联数组
  `declare -A`，因此在进入 CANN 编译前就退出；这不是本次 C++ 修改的编译报错。
- 当前主机无 ascend950，所以三个精度 case 和性能数字仍需在 950 环境执行
  2.4 中的命令闭环。

## 11. MXFP8 x MXFP4 最小可用版实现（2026-10-14）

### 11.1 目标和取舍

本版的“最小”是指三件事：

1. 不改算子名、Situ 公式、输出 `INT8 + FLOAT y_scale` 和单 launch 结构；
2. 不自研 MX MMAD，直接复用 ops-tensor 已有的
   `GroupedWeightPrologueMx + GmmWeightQuantMxKernel + BlockSchedulerWqgmmNResplit`；
3. 首版只支持 `K % 64 == 0 && N % 64 == 0`、无 bias、连续多 expert 权重。它不做
   padding/copy，避免为了扩大 shape 范围把 forward 性能损失掉。

因此这是“一般性能、精度损失最小”的集成版，不是已宣称达到 279 us 的最终版。
真实时延和精度必须在 950 上用同一 checkpoint 闭环。

### 11.2 新的数据契约

MX 分支由 dtype 组合唯一选中，没有新增 attr：

| 参数 | MX 含义 | dtype | 物理要求 |
| --- | --- | --- | --- |
| `x` | MXFP8 activation A | FLOAT8_E4M3FN | ND `[M,K]` |
| `weight` | MXFP4 weight B | FLOAT4_E2M1 | ops-tensor ZN packed，每字节 2 个 FP4 |
| `deq_scale` | 复用参数名作 `scaleB` | FLOAT8_E8M0 | 每 expert 物理 N-major，`N*(K/32)` 字节 |
| `per_token_scale` | 复用参数名作 `scaleA` | FLOAT8_E8M0 | `[M,K/64,2]`，即 `M*(K/32)` 字节 |
| `group_list` | expert count/offset | INT64 | 与旧路径一致 |

`K/64*2 == K/32` 不是两套 scale：MX 硬件每 32 个 K 值使用一个 E8M0 shared
exponent，上层常把相邻两个 32-block 写成 `[K/64,2]`。

MXFP4 权重的线性存储必须与 ops-tensor
`examples/grouped_matmul/scripts/gen_wqgmm_mx_a8w4_data.py::format_weight_zn` 一致：先形成
`[K/32,N/16,16,32]` FP4 element 顺序，再在最后的 K0 轴两个 nibble 打包。Torch wrapper
支持原生 `float4_e2m1fn_x2` 或不携带 dtype 语义的 `uint8` byte carrier，两者都必须显式传
`weight_dims=(E,K,N)`。wrapper 不在 forward 里重排权重。

vLLM 的 weight scale 会做
`reshape(E,N,K/64,2).transpose(-3,-2)`。这是一个非 contiguous 逻辑 view，底层物理存储仍是
component 所需的 N-major。wrapper 因此只重建 ACL descriptor，不调用 `contiguous()`，避免每次
forward 多一次 scaleB 拷贝。

### 11.3 计算流程

```text
MXFP8 A + scaleA(E8M0) + packed MXFP4 B + scaleB(E8M0)
    |
    | AIV GroupedWeightPrologueMx: 只把当前 N/K tile 的 FP4 解包/搬运到 L1
    | AIC MX MMAD: 按 32 个 K 一组应用 scaleA/scaleB
    v
BF16 gmmOut workspace [M,N]
    |
    | SyncAll
    v
原 GmsqSituQuantKernel: Situ + 逐行 absmax/127 + INT8 量化
    v
y INT8 [M,N/2] + y_scale FLOAT [M]
```

和 packed INT4 旧路径的关键差异是：旧路径每次调用先把整份 FP4/INT4 权重展开到
INT8 GM workspace；MX 路径只做 tile 级 prologue，所以 tiling 将 `expandedWeight` 和旧
`tileWorkspace` 都置为 0，user workspace 只留 BF16 `gmmOut`。

### 11.4 代码改动

- `op_host/grouped_matmul_situ_quant_def.cpp`：所有 dtype/format 列表同步扩为 3 项，避免再次出现
  `ascendc_bin_param_build.py ... input_dtype[idx] list index out of range`。
- `op_api/aclnn_grouped_matmul_situ_quant.cpp` 和 `op_graph/...proto.h`：增加 MX dtype 组合检查。
- `op_host/op_tiling/...cpp`：增加 MX shape/scale 校验、N 的 `256 + 128 + 64` 分段调度，
  并将 component scheduler 参数写入新的 `GmsqMxGmmTiling`。
- `op_kernel/arch35/gmsq_gmm_mx.h`：新增的薄封装，类型和 Params 组装直接参考
  ops-tensor `tests/ut/op_kernel/grouped_matmul_mx_a8w4/grouped_matmul_mx_a8w4.h`。
- `op_kernel/arch35/grouped_matmul_situ_quant.cpp`：按 `gmmMode` 选 integer/MX Stage-1，Stage-2 不变。
- Torch C++/Python wrapper：增加 FP8/FP4/E8M0 检查、FP4 raw carrier descriptor 和 vLLM
  non-contiguous scaleB 零拷贝适配。
- host tiling UT：新增 M=1024/K=3584/N=6144/E=14 MX case，检查 24 个 256-N block 以及
  output-only workspace。
- precision ST：新增 `E=4,M=32,K=N=128` 的确定性 MX case，包含空 expert；使用 E8M0
  code 127（scale=1）和可精确表示的 FP8/FP4 码值，串联 BF16 Situ golden。

### 11.5 精度边界

本版不把 INT 路径的 scale 强行换算成 MX scale。要测 MX，A/B 必须来自真正的
MX block quantization：

```text
A_real ~= fp8_code * 2^(scaleA_code - 127)
B_real ~= fp4_code * 2^(scaleB_code - 127)
```

因为 INT4/MSD 和 MXFP4 的码值、group scale 和舍入都不同，把原 INT4 byte 原样换 dtype 不是
精度测试。Stage-1 的建议 golden 是 ops-tensor example 相同的 FP32 解码后 matmul，然后
在 BF16 边界接现有 Situ K3 golden。

当前三个旧精度失败 case 属于 integer Stage-1/Stage-2 回归，不能用换 MX 数制来掩盖。
MX 路径与 INT 路径共用第 12 节的 Situ Stage-2：`ComputeReduceMax` 内只做一次最终
`WholeReduceMax`，不再保留被小 shape 修复删除的额外归约。

### 11.6 当前局限和上板顺序

1. 当前主机无 Ascend 950/CANN 编译环境；本地只能做 diff、Python 语法和 host 代码静态检查。
2. 首版仅 E2M1，不支持 E1M2；仅连续 weight，不支持 TensorList/sparse group-list type 2。
3. `baseM` 沿用融合算子当前的 16/64/256 策略，N 沿用 component 的 256/128/64 分解。
   这是可运行初值，不是已针对 1024 调优的最优 tiling。
4. GMM 仍先写 BF16 `[M,N]` 再读回做 Situ，这个 GM 中间往返是后续追 279 us 最可能的上限。
5. 第一轮上板必须先跑 ops-tensor 原生 MX example，再跑本融合算子。若 Stage-1 不对，
   先查 weight/scaleB 物理布局；Stage-1 BF16 对而 y 不对，再查 Situ，不要同时改两段。

建议上板用例顺序：`E=2,M=32,K=128,N=128` 非空 -> 含空 expert -> M tail ->
`E=14,M=1024,K=3584,N=6144` 性能，最后再跑 21k/25k 和 512k 大 shape。

## 12. 2026-10-14 第二轮：MX dtype 293 报错、全 shape 补齐与精度再定位

### 12.1 本轮结论

1. `shape[293] is invalid for input of size 128` 不是算子 shape 推导错，也不是 128 个
   scale 不够。当前上板环境的 `torch_npu.float8_e8m0fnu` 暴露为整数枚举值
   `293`，测试中的 `uint8_tensor.view(scale_dtype)` 实际变成了
   `uint8_tensor.view(293)`，PyTorch 才会报“128 个元素无法 reshape 成 293”。
2. 上一版 MX 测试只有一个缩小的 `E=4,M=32,K=N=128` case，而且在进 kernel
   前就被 `.view(293)` 拦住，所以既没验证 MX kernel，也不能说覆盖了业务 shape。
3. “恢复第二次 `WholeReduceMax`”是错误假设。当前仓内
   `quant/dequant_situ_quant` 的小 shape 修复提交 `90360d838`恰好删掉了这一次额外归约。
   `ComputeReduceMax` 末尾已经把全行收敛到最终值，再对 `temp[0:64]` 做一次归约，
   会把最终值和未定义/陈旧 lane 重新混在一起。
4. 融合端还有两个比“少一次归约”更大的计算序差异：把原地 `Tanh`
   改成非原地，并用 `Exp + Adds + Div` 手写 sigmoid。这两处都改变了 dav_3510 上的
   向量指令、临时缓冲区和近似实现，所以“只恢复一次归约”不可能保证数值对齐。
5. 本轮不直接调用 `quant/dequant_situ_quant`：它的 OpDef 只注册 910B/910_93，
   确实不支持 arch35。参考的是其已修复小 shape 的计算序。`asc-devkit` 中
   `Sigmoid` 的实现明确包含 `__NPU_ARCH__ == 3510`，因此这个向量 API 可用于
   ascend950；不能由此反推整个独立算子支持 950。

### 12.2 `293` 兼容修复

修复方案是把“Torch 载体 dtype”与“ACL 真实数值 dtype”分开：

```text
Python/Torch storage                 C++ 重建的 aclTensor dtype
uint8 x E4M3 raw codes        --->   ACL_FLOAT8_E4M3FN
uint8 scaleA/scaleB raw codes --->   ACL_FLOAT8_E8M0
uint8 packed FP4 bytes        --->   ACL_FLOAT4_E2M1
```

Python 不再对 E8M0 做 `.view(torch_npu.float8_e8m0fnu)`，因此不会再将 293 当成 shape。
C++ wrapper 直接用原始 storage pointer 创建 ACL tensor，没有 cast、没有 H2D 之外的拷贝，
也不改变算子 host/kernel 看到的真实 dtype。新版 `torch_npu` 如果已有真正的
E4M3/E8M0 dtype 仍可直接传入，`uint8` 只是兼容载体。

涉及代码：

- `torch_extension/csrc/grouped_matmul_situ_quant.cpp`：MX 的 x/scaleA/scaleB 同时接受原生
  MX dtype 和 `uint8` raw carrier，创建 descriptor 时仍显式使用 ACL MX dtype。
- `torch_extension/grouped_matmul_situ_quant.py`：meta 推导同步放行 raw carrier，避免
  eager 能跑而 compile/meta 路径拒绝。
- `tests/st/test_grouped_matmul_situ_quant_precision.py`：删除 `.view(scale_dtype)`，E8M0 code
  127 以 `uint8` 原样传入。

### 12.3 精度计算序修复

`gmsq_dsq_kernel.h` 现在使用如下计算序：

```text
BF16 gmmOut -> FP32
sigmoid = AscendC::Sigmoid(gate)       # 维护版 K3 专用 API
gate = beta * Tanh(gate / beta)        # 原地，与维护版一致
up   = linearBeta*Tanh(up/linearBeta)  # linearBeta <= 0 则跳过
situ = gate * sigmoid * up
abs(situ) -> ComputeReduceMax          # 内部最后一次 WholeReduceMax
scale = absmax / 127
F32 --RINT--> I32 --ROUND--> F16 --TRUNC--> I8
```

具体改动：

- 把 6 段 `Muls/Exp/Adds/Duplicate/Div` 手写 sigmoid 换成维护版的
  `AscendC::Sigmoid`，使用 temp 后半段作 scratch。
- gate/up 恢复原地 `Tanh`；仓内 GRU、Mish 和两份 Situ 都有同样用法，
  旧文档中“dav_3510 禁止源目重叠”没有代码证据。
- 删除额外的第二次 `WholeReduceMax`，和小 shape 修复后的维护版一致。
- temp UB 从非原地版的 `4*H float` 恢复为 `2*H float`，host UB 容量估算同步修正。

为什么上一次没修好：当时是“看到一个差异 -> 只补一行”，没有先查同仓已合入的
小 shape 修复历史，也没有将整个向量指令序对齐。更关键的是 MX case 在 Python 层就
因 293 退出，所以当时没有任何 MX 设备精度证据。

### 12.4 测试矩阵：本轮才算覆盖全业务 shape

仓内记录的正式业务 M 是 `1024/21504/25600/516096/512000`；前期性能扫描还有
`1/128/512`。MX 测试现在覆盖：

| 级别 | case | 默认行为 |
| --- | --- | --- |
| 精度边界 | `empty_experts` / `m_tail_baseM` / `linear_beta_off` | 默认跑 |
| 真实小 M | `M=1/128/512/1024, E=14,K=3584,N=6144` | 默认跑 |
| 业务大 M | `M=21504/25600` | `GMSQ_RUN_LARGE=1` |
| 业务超大 M | `M=516096/512000` | `GMSQ_RUN_FULL=1` |

超大 case 不默认跑是内存安全策略，不是没有加 case。MX golden 利用每行相同的
可精确表示码值，每个 expert 只做一次 FP32 GMM；NPU 输出按 4096 行分块回传比对，
不再物化另一份 512k x 3072 的期望输出。失败时会打印 expert、行区间、
bad element 数、首个错行/列与 scale 差异。

```bash
# 三个精度边界 + M=1/128/512/1024
pytest -sv matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  -k mxfp8_mxfp4

# 再加 21504/25600
GMSQ_RUN_LARGE=1 pytest -sv \
  matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  -k mxfp8_mxfp4

# 全部，包含 516096/512000；需预留足够 NPU workspace
GMSQ_RUN_FULL=1 pytest -sv \
  matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  -k mxfp8_mxfp4
```

### 12.5 本轮静态验证和剩余风险

已完成：

- Python ST 和 wrapper `py_compile`；
- `git diff --check`；
- MXFP4 pack/unpack 的轴顺序逐项对照
  `ops-tensor/examples/grouped_matmul/scripts/gen_wqgmm_mx_a8w4_data.py::format_weight_zn`；
- E4M3/FP4/E8M0 原始 code 和 ACL descriptor 数值类型的一致性检查；
- arch35 `Sigmoid` API 支持性查证。

当前主机无 ascend950，所以不把本轮写成“已上板通过”。必须重新编译并运行上述
命令；旧 wheel/旧算子包不会包含这些 kernel 改动。如果三个 INT 和 MX 边界仍以相同行带失败，
下一步不再修改 Situ，而是临时导出 Stage-1 BF16 `gmmOut`，与基线 GMM 逐行比较：

- `gmmOut` 已错：问题在共享 Stage-1，聚焦 FixPipe scale/per-token epilogue/块覆盖；
- `gmmOut` 一致但最终输出错：问题才仍在 Situ/absmax/cast。

这个二分是当前剩余的局限：融合 API 没有暴露中间 BF16，本地也无法代替 950 上的
数值证据。但本轮已把先前三个无效变量（tail-split workaround、额外归约、
非原地/手写激活）从当前代码中清除。
