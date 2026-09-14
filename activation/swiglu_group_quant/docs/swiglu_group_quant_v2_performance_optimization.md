# SwigluGroupQuant V2 / SwigluGroupQuantWithDualAxis 性能优化记录

## 1. 文档范围

本文记录 `SwigluGroupQuant` 单轴 V2 路径和 `SwigluGroupQuantWithDualAxis` 双轴路径已经实施的性能优化、实测收益、具体代码修改，以及穿刺实验中未保留的方案。

本文只讨论本融合算子自身的优化结果，不把小算子拼接耗时作为验收基线。原 V1 Kernel 的以下两个文件保持不变：

- `activation/swiglu_group_quant/op_kernel/arch35/swiglu_group_quant_base.h`
- `activation/swiglu_group_quant/op_kernel/arch35/swiglu_mx_quant_perf.h`

相关提交：

- `9bc3ca67c perf(swiglu): align V2 activation and batch FP8 scales`
- `1329ebc5c perf(swiglu): tune single and dual quant pipelines`

## 2. 测量口径和最终收益

测试环境为 A5-222、Ascend 950。使用 `msprof` 的 AICore Task Duration，先预热 3 次，再统计后续 10 次调用。表中“基线”是 `9bc3ca67c` 数值对齐及 scale 批处理完成后的同机结果；“最终”是 `1329ebc5c` 中的 tiling、双缓冲和编译期分支优化完成后，两轮重复测试的均值。

| 路径 | 输入 shape `[T, 2H]` | 基线 / us | 最终 / us | 收益 |
| --- | ---: | ---: | ---: | ---: |
| 单轴 | `[512, 8192]`，即 `H=4096` | 10.9279 | 10.0887 | 7.7% |
| 单轴 | `[2048, 8192]`，即 `H=4096` | 26.5765 | 25.4881 | 4.1% |
| 单轴 | `[512, 32768]`，即 `H=16384` | 30.7347 | 27.1849 | 11.5% |
| 双轴 | `[512, 8192]`，即 `H=4096` | 17.5073 | 17.2611 | 1.4% |
| 双轴 | `[2048, 8192]`，即 `H=4096` | 40.8608 | 39.8329 | 2.5% |
| 双轴 | `[512, 32768]`，即 `H=16384` | 38.5561 | 37.0776 | 3.8% |

上述 shape 使用算子输入的实际末维 `2H` 表示；历史性能记录中使用的 `[T, H]` 简写分别为 `[512,4096]`、`[2048,4096]` 和 `[512,16384]`。

## 3. 已保留的优化

### 3.1 激活计算改为编译期策略分发

问题：V2 激活 VF 同时承载有 Clamp 和无 Clamp 两种路径。如果在 VF 内按运行时布尔量判断，会给热循环引入非常量控制流，也不利于编译器消除无关指令。

修改文件：

- `activation/swiglu_group_quant/op_kernel/arch35/swiglu_group_quant_v2_common.h`

核心修改：

```cpp
template <typename T, bool hasClamp>
__simd_callee__ inline void ActivationV2(...)
{
    if constexpr (hasClamp) {
        Mins(a, a, clampLimit, mask);
        Mins(b, b, clampLimit, mask);
        Maxs(b, b, -clampLimit, mask);
    }
    Muls(y, a, -alpha, mask);
    Exp(y, y, mask);
    Adds(y, y, 1.0f, mask);
    Div(y, a, y, mask);
    Adds(tmp, b, bias, mask);
    Mul(y, y, tmp, mask);
    RoundToInput<T>(y, mask);
}
```

调用侧用 `ActivationV2<T0, hasClamp>` 实例化。`hasWeight`、`prepareScale1`、`outputOrigin` 和 `batchScale` 也沿用模板参数，使 VF 内的模式选择均为 `if constexpr`。

收益：

- 无 Clamp 实例不生成 Clamp 指令和运行时分支。
- 保留 FP32 激活计算，只在激活结果边界做一次输入 dtype 的舍入，减少中间 Cast。
- 计算顺序与 `ClippedSwiglu(clamp_mode=0)` 对齐，兼顾精度和后续量化输入的一致性。

该项与数值对齐同时落地，没有保存可独立归因的干净 A/B 微秒数据，因此不单独声明数值收益。

### 3.2 FP8 scale 编码批处理

问题：旧写法在每个 32 元素 MX block 上立即完成 amax 编码、scale byte 打包和 4 倍 reciprocal scale 展开。每次只处理少量 scale，会反复执行常量准备、Pack、Interleave 和存储设置。

修改文件：

- `activation/swiglu_group_quant/op_kernel/arch35/swiglu_group_quant_v2_common.h`

核心修改分为两阶段：

1. `PrepareUAndScale1Vf<..., batchScale=true>` 在完整对齐 tile 中仅收集紧凑 FP32 amax。
2. `BatchScaleVf` 每轮最多处理 64 个 amax，统一调用 `EncodeMxScale`，再批量写 scale byte 和展开后的 reciprocal scale。

```cpp
if constexpr (batchScale) {
    StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(maxAddr, scale, unaligned, 4);
} else {
    EncodeMxScale(...);
    // 尾块继续使用原来的即时编码和存储路径。
}
```

```cpp
const uint16_t loops = (count + 63) / 64;
for (uint16_t loop = 0; loop < loops; ++loop) {
    LoadAlign(value, maxAddr + loop * 64);
    EncodeMxScale(encoded, inverse, value, coeff, mask);
    // Pack scale，并一次展开、写出 4 份 reciprocal scale。
}
```

同时按批处理工作区扩大 FP8 scale queue：

```cpp
CeilDiv(rowFactor * scaleColNum, 64) * 256
```

完整对齐 tile 走批处理；非对齐尾块继续走已经验证的逐段路径，避免改变尾块语义。

收益：减少每个 MX block 重复的寄存器常量构造、编码和展开开销。该项也没有保存独立干净 A/B 数据，最终精度和性能结果包含此实现。

### 3.3 单轴 tile 从 256 列扩大到 512 列

问题：单轴在大 `H` 下，256 列 tile 会增加列循环次数、队列调度次数和 tile 边界开销。

修改文件：

- `activation/swiglu_group_quant/op_host/arch35/swiglu_group_quant_v2_tiling.cpp`

具体修改：

```cpp
constexpr int64_t kTileCols = 512;             // 原值 256
rowFactor_ = std::min<int64_t>(rowOfFormerBlock_, 32); // 原上限 64
if (IsFp4(dstType_) || outputOrigin) {
    rowFactor_ = std::min<int64_t>(rowFactor_, 16);     // 原上限 32
}
```

扩大列 tile 后相应降低行 tile，确保 FP32 中间结果、输入/输出队列、scale 工作区、可选 `yOrigin` 和 FP4 repack scratch 仍满足 UB 预算。

单项实测收益（两轮均值，相对相同代码下的 256 列方案）：

| 简写 shape `[T,H]` | 256 列 / us | 512 列 / us | 收益 |
| --- | ---: | ---: | ---: |
| `[512,4096]` | 10.9279 | 10.1133 | 7.5% |
| `[2048,4096]` | 26.5765 | 25.5139 | 4.0% |
| `[512,16384]` | 30.7347 | 27.1918 | 11.5% |

收益主要来自减少列 tile 数量；`H=16384` 的列循环更多，因此收益最大。

### 3.4 双轴输入队列开启双缓冲和预取

问题：双轴每个 tile 先搬入 A/B，再依次执行激活、第一路量化和第二路量化。单深度输入队列无法让下一个 tile 的 MTE2 搬运与当前 tile 的 Vector 计算重叠。

修改文件：

- `activation/swiglu_group_quant/op_kernel/arch35/swiglu_group_quant_v2_dual.h`
- `activation/swiglu_group_quant_with_dual_axis/op_host/arch35/swiglu_group_quant_with_dual_axis_tiling.cpp`

具体修改：

```cpp
pipe_->InitBuffer(aQue_, 2, ...); // 原深度 1
pipe_->InitBuffer(bQue_, 2, ...); // 原深度 1
```

```cpp
PrefetchTask(firstTask, ...);
for (int64_t task = firstTask; task < work; task += cores) {
    if (task + cores < work) {
        PrefetchTask(task + cores, ...);
    }
    ProcessTile(...);
}
```

`PrefetchTask` 负责为下一个属于本核的 task 分配 A/B LocalTensor、执行两路 GM→UB 搬运并入队。`ProcessTile` 从队列出队；激活阶段消费完成后立即释放 A/B，使双缓冲槽能够继续周转。任务归属和顺序保持不变。

Host UB 预算中的输入项同步从一套 A/B 改为两套 A/B：

```cpp
const int64_t inputBytes = 4 * rowFactor_ * dFactor_ * 2;
```

其中第一个 `4` 表示 A/B 两路乘以 queue depth 2，末尾 `2` 是 FP16/BF16 元素字节数。

单项实测收益（相对未预取的双轴方案）：

| 简写 shape `[T,H]` | 无预取 / us | 双缓冲预取 / us | 收益 |
| --- | ---: | ---: | ---: |
| `[512,4096]` | 17.5700 | 17.4376 | 0.8% |
| `[2048,4096]` | 41.2387 | 40.1863 | 2.6% |
| `[512,16384]` | 38.8780 | 37.4716 | 3.6% |

### 3.5 双轴第二路按行数编译期特化

问题：第二路量化对完整 64 行 tile 和不足 64 行的尾 tile 需要不同的扫描范围。如果在 VF 内按运行时行数判断，会在热路径留下非常量 `if`。

修改文件：

- `activation/swiglu_group_quant/op_kernel/arch35/swiglu_group_quant_v2_common.h`

具体修改：

```cpp
template <bool shortRows>
__simd_vf__ inline void PrepareScale2FromMaxAndQuantizeVf(...)
{
    if constexpr (shortRows) {
        // 仅尾行需要的处理。
    } else {
        // 固定 64 行完整 tile 路径。
    }
}
```

运行时判断放在 AICore wrapper 中，只用于选择不同 VF 实例：

```cpp
if (rows < kV2DualRows) {
    AscendC::VF_CALL<PrepareScale2FromMaxAndQuantizeVf<true>>(...);
} else {
    AscendC::VF_CALL<PrepareScale2FromMaxAndQuantizeVf<false>>(...);
}
```

因此 VF 内没有非常量模式分支，完整 tile 的实例不会生成尾行处理指令。

单项实测收益（相对仅有双缓冲预取的方案）：

| 简写 shape `[T,H]` | 特化前 / us | 特化后 / us | 收益 |
| --- | ---: | ---: | ---: |
| `[512,4096]` | 17.4376 | 17.2611 | 1.0% |
| `[2048,4096]` | 40.1863 | 39.8329 | 0.9% |
| `[512,16384]` | 37.4716 | 37.0776 | 1.1% |

## 4. 穿刺实验及回退原因

以下修改均实际实现并测试过，但没有进入最终代码。

| 实验 | 具体代码方向 | 实测结果 | 结论 |
| --- | --- | --- | --- |
| 删除未使用 VF 寄存器 | 删除未参与输出的 `RegTensor` 和 `Duplicate` | 波动混合，没有稳定收益 | 回退 |
| 双轴 tile 128→256 | 扩大 `kTileCols`，第二路增加两个 64 列分段扫描 | `[512,4096]` 约 15.73 us，快约 10%；`[2048,4096]` 约 47.09 us，慢约 15.2%；`[512,16384]` 约 46.55 us，慢约 20.7% | 大 shape 明显退化，回退 |
| 单轴输入双缓冲 | 在 `swiglu_mx_quant_v2_perf.h` 给单轴 A/B queue 加 depth 2 和下一 tile 预取 | 10.8176 / 25.9496 / 27.6435 us，相对 512 列方案慢 6.9% / 1.7% / 1.5% | 单轴 tile 内计算和队列生命周期不适合直接套用双轴方案，回退 |
| 删除激活末尾舍入 | 去掉 `RoundToInput<T>`，让 FP32 激活结果直接进入 weight/quant | 性能约快 5%～7%，但 24 组精度用例出现 125 个输出差异，部分双轴 RRMSE 超过 `1e-2`，scale byte 也变化 | 违反数值契约，回退 |
| 尾块 scale 批处理 | 尾块也先按完整行 stride 收集 amax，再单独调用 tail batch-scale VF | 主力对齐 shape 退化约 3%～4% | 即使尾块可能局部受益，也不能接受主路径退化，回退 |
| U 改为输入低精度保存 | 无 weight 单轴 FP8 路径将 U 存为 FP16/BF16，量化前再 Cast 回 FP32 | 10.6266 / 27.4711 / 29.1632 us，慢约 5%～8% | Cast 和额外 Vector 指令抵消 UB/带宽收益，回退 |
| reciprocal scale 紧凑化 | 每个 MX32 只保存一个 FP32 reciprocal，量化时按 32 元素拆段并广播 | 10.8126 / 27.3948 / 29.3806 us，慢约 7%～8% | 分段、广播及成倍的 load/store 指令更贵，回退 |

三个数值依次对应简写 shape `[512,4096]`、`[2048,4096]`、`[512,16384]`。

## 5. 最终 UB 预算

Host tiling 使用与 Kernel queue/TBuf 一致的字节模型，并在 `plannedBytes_ > ubSize_` 时拒绝方案。

### 5.1 单轴 FP8：32×512、FP32 weight

| 项目 | 字节数 |
| --- | ---: |
| A/B 输入双份队列内存 | 131,072 |
| FP32 U | 65,536 |
| 输出队列 | 32,768 |
| scale queue / 批处理暂存 | 4,608 |
| reciprocal scale | 8,192 |
| weight | 256 |
| UB guard | 8,192 |
| 合计 | 250,624 |

这里的输入队列字节数包含 A/B 两个输入及各自 queue 内存；单轴实现没有第二路量化资源。

### 5.2 单轴 FP4 + `yOrigin` + weight 最坏组合

行上限为 16，合计 187,392 字节。

### 5.3 双轴：64×128、输入 depth 2、FP32 weight

合计 128,768 字节。双轴列 tile 没有采用穿刺实验中的 256，最终保持 128。

## 6. 精度和回归结果

最终保留代码完成以下验证：

- FP8 单轴/双轴：24 组，0 个差异项。
- weight/dtype 组合：120 组通过；输入支持 FP16/BF16，weight 支持 FP16/BF16/FP32。
- FP4 CPU Golden：128 组，packed mismatch 0，scale mismatch 0。
- 隔离 Torch 测试：139 passed。
- V1 回归：32 组 byte-exact。

尚未运行或不能由上述结果替代的项目：

- 新鲜环境下的 TorchAir/GE 后端完整执行：未运行。
- 单独的 V1 NPU 性能回归：未运行。
- 端到端图模式性能：未运行。

## 7. 当前实现结论

最终方案优先保留可重复的增益：单轴通过增大列 tile 减少调度开销；双轴通过 A/B 输入双缓冲隐藏部分 MTE2 时间，并用 AICore wrapper 选择编译期 VF 实例。双轴 `group_index` 的 2026-09-14 cumsum 契约更新没有改变 tile 大小和 UB 预算，但旧性能数据是在更新前采集的，需重新 profiling 后才能确认新调度的最终耗时。对于看似节省 UB 或 Cast、但会增加 Vector 指令或改变数值边界的方案，均以实测结果和精度契约为准回退。

后续继续优化时，应保持两个约束：VF 内的功能分支必须是编译期常量；任何减少 Cast 或改变中间存储精度的方案，都必须先通过现有 FP8、FP4、weight/dtype 和 V1 回归，再比较 msprof 数据。
