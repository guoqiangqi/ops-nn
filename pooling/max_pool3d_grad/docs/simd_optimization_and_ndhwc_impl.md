# MaxPool3DGrad SIMD 优化与 NDHWC 实现

## 第一部分：NCDHW SIMD 模板性能优化

### 1. Gather 阶段 ConvertIndexWithoutPadAlign 快除优化

**问题定位**

当前 3D Small Kernel 的 Gather 阶段在索引反算时使用了硬件除法 `Reg::Div`，而同算子的 Scatter 阶段以及 2D `max_pool_grad` 的 Gather 阶段均已替换为 `FastDivImpl`（magic number 乘法 + 移位）。Gather 阶段的除数在同一批次内为常量，完全满足快除的前提条件。

**涉及文件**

- 当前实现：`max_pool3d_grad_small_kernel_impl_gather.h`
- 2D 参考实现：`pool_grad_common/op_kernel/arch35/max_pool_grad_nchw_scatter_common.h`
- 快除原语：`pool_utils/op_kernel/arch35/compute/pool_fast_div.h`

**当前 3D Gather 中的 3 处硬件除法**

`ConvertIndexWithoutPadAlign`（`max_pool3d_grad_small_kernel_impl_gather.h:23-78`）：

| # | 位置 | 代码 | 除数 | 语义 |
|---|------|------|------|------|
| 1 | 第47行 | `Reg::Div(t1Reg, srcReg, t3Reg, allMaskB32)` | `wStrideOffset * hInputActualPad` | 计算 d 坐标 |
| 2 | 第50行 | `Reg::Div(divResultReg, t2Reg, constReg, allMaskB32)` | `wStrideOffset` | 计算 h 坐标 |

`ConvertIndexWithoutPadAlignNc`（`max_pool3d_grad_small_kernel_impl_gather.h:132-150`）：

| # | 位置 | 代码 | 除数 | 语义 |
|---|------|------|------|------|
| 3 | 第145行 | `Reg::Div(divResultReg, ncIndexReg, constReg, allMaskB32)` | `ncOutputCount` | 分离 NC 维度索引 |

**2D max_pool_grad 的参考实现**

2D 算子已将相同的索引反算逻辑替换为快除，提供了完整的参考模式：

1. **单 NC 路径** — `ConvertIndexInt32FastDiv`（`max_pool_grad_nchw_scatter_common.h:1363-1403`）：
   - 在 Gather 循环外预计算 `GetUintDivMagicAndShift<uint32_t>(magic, shift, wInputActualAlignedPad)`
   - 循环内调用 `FastDivImpl(divResultU32, srcReg, magicReg, shift, allMaskB32)` 替代 `Reg::Div`
   - 调用方式见 `max_pool_grad_nchw_small_kernel.h:435-437`：
     ```cpp
     uint32_t magic = 0, shift = 0;
     GetUintDivMagicAndShift<uint32_t>(magic, shift, wInputActualAlignedPad);
     // 循环内:
     ConvertIndexWithoutPadAlignInt32(maxIndexReg, wInputActualAlignedPad, left,
                                      wInput, hIndexBase, maxIndexConvertReg,
                                      ncInputOffset, magic, shift);
     ```

2. **多 NC 批处理路径** — `ConvertIndexNcInt32FastDivVF`（`max_pool_grad_nchw_scatter_common.h:1446-1467`）：
   - 使用两个独立的 magic/shift 对：一个用于 NC 维度分离，一个用于 HW 索引反算
   - 调用方式见 `max_pool_grad_nchw_small_kernel.h:395-408`：
     ```cpp
     ConvertIndexWithoutPadAlignNcInt32(maxIndexReg, wInputActualAlignedPad, left,
                                        wInput, hIndexBase, maxIndexConvertReg,
                                        ncInputOffset, ncOutputCount, inputNcSize,
                                        magicNc, shiftNc, magicWStride, shiftWStride);
     ```

**3D 改造方案**

需要将 `ConvertIndexWithoutPadAlign` 和 `ConvertIndexWithoutPadAlignNc` 中的 3 处 `Reg::Div` 替换为 `FastDivImpl`，具体改造步骤：

1. **新增 3D 快除索引反算函数** `ConvertIndex3DInt32FastDiv`：
   - 输入参数增加 `magicDhw`/`shiftDhw`（除数 `wStrideOffset * hInputActualPad`）和 `magicW`/`shiftW`（除数 `wStrideOffset`）
   - 第一处除法替换：`FastDivImpl(dResultU32, srcReg, magicDhwReg, shiftDhw, allMaskB32)` → 得 d 坐标
   - 第二处除法替换：`FastDivImpl(hResultU32, t2Reg, magicWReg, shiftW, allMaskB32)` → 得 h 坐标
   - 保留 IS_PAD 的 clamp 逻辑

2. **新增 3D NC 批处理快除函数** `ConvertIndexNc3DInt32FastDivVF`：
   - 输入参数增加 `magicNc`/`shiftNc`（除数 `ncOutputCount`）
   - NC 维度分离替换：`FastDivImplVF(ncResultU32, ncIndexReg, magicNcReg, shiftNc, allMaskB32)`
   - 然后调用 `ConvertIndex3DInt32FastDiv` 完成 DHW 索引反算

3. **调用侧改造**（`SingleRowGather` / `MultiRowGather` / `MultiDepGather` / `MultiNcGather`）：
   - 在各 Gather 函数的循环外预计算 magic/shift：
     ```cpp
     uint32_t magicDhw = 0, shiftDhw = 0;
     GetUintDivMagicAndShift<uint32_t>(magicDhw, shiftDhw,
         static_cast<uint32_t>(wInputActualAlignedPad * hInputActualPad));
     uint32_t magicW = 0, shiftW = 0;
     GetUintDivMagicAndShift<uint32_t>(magicW, shiftW,
         static_cast<uint32_t>(wInputActualAlignedPad));
     ```
   - `MultiNcGather` 额外预计算：
     ```cpp
     uint32_t magicNc = 0, shiftNc = 0;
     GetUintDivMagicAndShift<uint32_t>(magicNc, shiftNc,
         static_cast<uint32_t>(ncOutputCount));
     ```
   - 循环内调用替换为新的快除函数

**预期收益**

`Reg::Div` 在 Ascend 向量单元上是多周期指令，而 `FastDivImpl` 展开为 `Mull`（乘法取高位）+ `Add` + `ShiftRights` 三条单周期指令。在 Gather 阶段每次索引反算减少 2 条除法指令（NC 路径减少 3 条），对于大 shape 场景（NC 数量多、DHW 输出维度大）收益显著。

### 2. Ksize One 快速路径（暂不实现）

**问题定位**

当 `ksize = {1,1,1}` 时，MaxPool3D 退化为恒等映射：每个输出位置恰好对应一个输入位置，无需窗口比较。当前 `max_pool3d_grad` 没有 ksize=1 的快速路径，仍然走完整的 Small Kernel（Gather + Scatter）或 SIMT 路径，存在不必要的计算开销。

**现有参考实现**

正向 `pool_3d_common` 已有 ksize=1 专用模板：

- **文件**：`pool_3d_common/op_kernel/arch35/pool_3d_ksize_one_kernel.h`
- **类名**：`Pool3DKsizeOneKernel<T, OP_TYPE>`
- **Tiling Key**：`100001`
- **优先级**：0（最高，优先于所有其他模板）
- **支持格式**：NCDHW（NdDma 4D）和 NDHWC（NdDma 5D）

**核心逻辑**（`pool_3d_ksize_one_kernel.h:181-195`）：

```cpp
void Compute(uint32_t datalen)
{
    if constexpr (OP_TYPE == OP_TYPE_MAX_POOL_3D) {
        // MaxPool ksize=1：直接 Copy，无窗口比较
        LocalTensor<T> maxOutLocal = outputQue_.AllocTensor<T>();
        LocalTensor<T> xLocal = inputQue_.DeQue<T>();
        AscendC::Copy(maxOutLocal, xLocal, datalen);
        inputQue_.FreeTensor<T>(xLocal);
        outputQue_.EnQue<T>(maxOutLocal);
    } else {
        ComputeAvg(datalen);  // AvgPool：Copy + Div
    }
}
```

**Tiling 策略**（`pool_3d_one_kize_tiling.cpp:80-130`）：

渐进式全载，优先最大化 UB 利用率：

```
1. D×H×W 全载 → 仅沿 N 切分
2. H×W 全载   → 沿 N、D 切分
3. W 全载      → 沿 N、D、H 切分
4. W 不全载    → 沿 N、D、H、W 切分
```

**IsCapable 条件**（`pool_3d_one_kize_tiling.cpp:49-60`）：

```cpp
bool IsCapable()
{
    if (kernelSize[D] != 1 || kernelSize[H] != 1 || kernelSize[W] != 1) return false;
    if (format == NDHWC && channels * dtypeSize > 256) return false;
    return true;
}
```

**max_pool3d_grad 的改造方案**

ksize=1 时，反向传播退化为：`y[i] = grads[i]`（梯度直接回填，无需 argmax）。

| 维度 | 改造内容 |
|------|---------|
| **Tiling** | 新增 `MaxPool3DGradKsizeOneTiling`，优先级 0（最高），`IsCapable()` 判断 `kD==1 && kH==1 && kW==1` |
| **Kernel** | 新增 `MaxPool3DGradKsizeOneKernel<T>`，核心逻辑为 stride-sampled Copy（grads → y） |
| **数据搬运** | NdDma 多级循环搬运，NCDHW 用 4D，NDHWC 用 5D |
| **argmax** | 不需要（跳过正向 MaxPool + argmax 计算） |
| **workspace** | 不需要（仅系统 workspace 16MB） |

**Kernel 代码结构**：

```
MaxPool3DGradKsizeOneKernel<T>
├── Init(GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y)
│   xGm_.SetGlobalBuffer(grads);     // 注意：读 grads 而非 orig_x
│   yGm_.SetGlobalBuffer(y);
│   pipe_->InitBuffer(inputQue_, 2, inUbSize);
│   pipe_->InitBuffer(outputQue_, 2, inUbSize);
│
├── Process()
│   for (idx = startIdx..endIdx):
│       计算 srcOffset / dstOffset（stride 采样）
│       CopyIn(srcOffset, tensorInfo);   // NdDma 多级循环
│       Compute(totalNum);               // AscendC::Copy
│       CopyOut(dstOffset, totalNum);    // DataCopyPad
│
├── CopyIn(offset, inputInfo)
│   // NCDHW: NdDmaLoopInfo<FOUR>
│   //   loopSrcStride = {sW, sH*wIn, sD*hIn*wIn, dIn*hIn*wIn}
│   // NDHWC: NdDmaLoopInfo<FIVE>
│   //   loopSrcStride = {1, sW*C, sH*wIn*C, sD*hIn*wIn*C, dIn*hIn*wIn*C}
│
└── Compute(datalen)
    AscendC::Copy(outputLocal, inputLocal, datalen);  // 直接拷贝
```

**预期收益**

ksize=1 场景下跳过：
- 正向 MaxPool 窗口比较（kD×kH×kW 次 Gather + Compare + Max）
- argmax 计算和写入
- 反向 Scatter（Gather-Add-Scatter）

退化为纯数据搬运，性能接近内存带宽上限。

### 3. 全载模板 Full Load（暂不实现）

**问题定位**

当前 `max_pool3d_grad` 的 NCDHW Small Kernel 路径在 D/H/W 维度都可能切分，导致同一 NC 平面的 grad/argmax 数据被多次加载。当整个 D×H×W 空间维度可以一次性放入 UB 时，应避免空间维度切分，减少冗余加载。

**现有参考实现**

`max_pool3d_grad_with_argmax` 已有全载子路径：

- **文件**：`max_pool3d_grad_with_argmax/op_kernel/arch35/max_pool3d_grad_with_argmax_simd_full_load.h`
- **类名**：`MaxPool3DGradWithArgmaxNCDHWFullLoadKernel<T1, T2, IS_CHECK_RANGE>`
- **触发条件**：`TrySplitNC()` 成功（D×H×W 全部放入 UB，仅沿 NC 切分）
- **Tiling Key**：`isFull=1`

**与普通 SIMD 的差异**：

| 维度 | 普通 SIMD (`isFull=0`) | 全载 (`isFull=1`) |
|------|----------------------|------------------|
| UB 数据 | D/H/W 子块 | 整个 D×H×W 平面 |
| 切分维度 | D/H/W 可能切分 | 仅 NC 切分 |
| CopyIn | 加载子区域 | 一次加载完整 DHW 平面 |
| CopyOut | 写出子区域 | 一次写出完整 DHW 平面 |
| ScalarCompute | 计算 D/H/W 的 Inner/Tail/Outer | D/H/W 的 Actual = 完整维度，无 Tail |
| 四级策略 | `singleLineProcessVF` 等 | `fullLoadSingleLineProcessVF` 等 |

**Tiling 判断逻辑**（`max_pool3d_grad_with_argmax_simd_tiling.cpp:353-379`）：

```cpp
void SearchBestTiling()
{
    if (TrySplitNC()) {       // D*H*W 全部放入 UB
        splitData.isFull = 1; // 全载模式
        return;
    }
    // fallback: TrySplitAlignD → TrySplitAlignH → TrySplitAlignW → SplitUnalignDHW
}

bool TrySplitNC()
{
    splitData.wOutputInner = inputData.wX;  // 完整 W
    splitData.hOutputInner = inputData.hX;  // 完整 H
    splitData.dOutputInner = inputData.dX;  // 完整 D
    splitData.highAxisInner = 1;
    if (IsMeetUBSizeNC()) {
        // 二分搜索最大化 highAxisInner（NC 切分粒度）
        // ...
        return true;
    }
    return false;
}
```

**FullLoad Kernel 核心逻辑**（`max_pool3d_grad_with_argmax_simd_full_load.h`）：

```cpp
void ScalarCompute(int64_t loopNum)
{
    // 与普通 SIMD 的关键差异：
    // D/H/W 不切分，Actual = 完整维度
    dOutputActual_ = dOutput_;   // 完整 D
    hOutputActual_ = hOutput_;   // 完整 H
    wOutputActual_ = wOutput_;   // 完整 W
    // 无 dAxisIndex_/hAxisIndex_/wAxisIndex_ 偏移
}

void CopyIn()
{
    // 一次加载完整 DHW 平面（× highAxisActual 个 NC 块）
    DataCopyExtParams copyParam = {
        .blockCount = highAxisActual_,
        .blockLen   = dhwPlaneBytes,           // 完整 D×H×W
        .srcStride  = (argmaxPlaneSize - dhwPlaneElems) * sizeof(T),
        .dstStride  = (dhwPlaneAligned - dhwPlaneElems) * sizeof(T) / BLOCK_SIZE
    };
}

void CopyOut()
{
    // 一次写出完整 DHW 平面
    DataCopyExtParams copyParam = {
        .blockCount = 1,
        .blockLen   = highAxisActual_ * outputPlaneDHW * sizeof(T)
    };
}
```

**max_pool3d_grad 的改造方案**

| 维度 | 改造内容 |
|------|---------|
| **Tiling** | 在 `MaxPool3DGradNCDHWSmallKernelTiling` 的 `DoOpTiling` 中增加 `TrySplitNC()` 判断 |
| **GetTilingKey** | 增加 `isFull` 维度，`isFull=1` 时选择 FullLoad kernel |
| **Kernel** | 新增 `MaxPool3DGradNCDHWFullLoadKernel`，参考 `MaxPool3DGradWithArgmaxNCDHWFullLoadKernel` |
| **正向阶段** | FullLoad 下正向 MaxPool + argmax 的 CopyIn 一次加载完整 orig_x 的 DHW 平面 |
| **反向阶段** | FullLoad 下反向 Scatter 的 CopyIn 一次加载完整 grads 的 DHW 平面 |

**适用场景**：

- D×H×W 较小（如 8×8×8 = 512 元素），NC 较大（如 64×128 = 8192）
- 此时 D×H×W 的 grad + argmax + output 可放入 UB（约 512 × (4+4+4) = 6KB）
- 普通路径会沿 D/H/W 切分，导致同一 NC 块的数据被多次加载

### 4. NCDHW Tiling Key 优化

**问题定位**

当前 NCDHW Small Kernel 的 `GetTilingKey()` 实现存在冗余：
- 动态计算 `idxDtype`：根据 `outDataCount <= MAX_INT32` 判断使用 `TPL_INT32` 或 `TPL_INT64`
- 从 split data 读取 `isCheckRange`：每次调用都需要访问 `base->GetSplitData().isCheckRange`

实际上，`IsCapable()` 已经检查了 `inputDataCount <= MAX_INT32`，超过 MAX_INT32 的情况直接返回 false，不会进入 tiling。因此 `idxDtype` 永远是 `TPL_INT32`，`TPL_INT64` 分支是死代码。

**优化方案**

参考 NDHWC 的实现，统一 NCDHW 的 `GetTilingKey()` 风格：

1. **固定 `idxDtype = TPL_INT32`**：删除动态计算逻辑
2. **使用成员变量 `isCheckRange_`**：在 `DoOpTiling()` 中从 split data 复制到成员变量
3. **删除 kernel 分发死代码**：移除 `max_pool3d_grad.cpp` 中的两个 `TPL_INT64` 分支

**涉及文件**

- `max_pool3d_grad/op_host/arch35/max_pool3d_grad_tiling.h`：新增 `isCheckRange_` 成员变量
- `max_pool3d_grad/op_host/arch35/max_pool3d_grad_small_kernel_tiling.cpp`：简化 `GetTilingKey()` 和 `DoOpTiling()`
- `max_pool3d_grad/op_kernel/max_pool3d_grad.cpp`：删除 `TPL_INT64` 分支

**改造前后对比**

改造前（`max_pool3d_grad_small_kernel_tiling.cpp:56-64`）：

```cpp
uint64_t MaxPool3DGradNCDHWSmallKernelTiling::GetTilingKey() const
{
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    uint32_t idxDtype = outDataCount <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    uint32_t isChannelLast = 0;
    uint32_t isSimt = 0;
    uint32_t useINT64Index = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, base->GetSplitData().isCheckRange, useINT64Index);
}
```

改造后：

```cpp
uint64_t MaxPool3DGradNCDHWSmallKernelTiling::GetTilingKey() const
{
    uint32_t idxDtype = TPL_INT32;
    uint32_t isSimt = 0;
    uint32_t isChannelLast = 0;
    uint32_t useINT64Index = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, isCheckRange_, useINT64Index);
}
```

`DoOpTiling()` 新增 `isCheckRange_` 赋值：

```cpp
ge::graphStatus MaxPool3DGradNCDHWSmallKernelTiling::DoOpTiling() 
{ 
    auto ret = base->DoOpTiling(context_);
    isCheckRange_ = base->GetSplitData().isCheckRange;
    return ret;
}
```

**Kernel 分发简化**

改造前（`max_pool3d_grad.cpp:36-59`）：4 个 NCDHW 分支

```cpp
if constexpr (IS_SIMT == 0 && INDEX_DTYPE == TPL_INT32 && IS_CHECK_RANGE == 1) {
    // NCDHW INT32 check_range
} else if (IS_SIMT == 0 && INDEX_DTYPE == TPL_INT64 && IS_CHECK_RANGE == 1) {
    // NCDHW INT64 check_range (死代码)
} else if (IS_SIMT == 0 && INDEX_DTYPE == TPL_INT32 && IS_CHECK_RANGE == 0) {
    // NCDHW INT32 no_check_range
} else if (IS_SIMT == 0 && INDEX_DTYPE == TPL_INT64 && IS_CHECK_RANGE == 0) {
    // NCDHW INT64 no_check_range (死代码)
}
```

改造后：1 个 NCDHW 分支（与 NDHWC 一致）

```cpp
if constexpr (IS_SIMT == 0 && IS_CHANNEL_LAST == 0 && INDEX_DTYPE == TPL_INT32) {
    Pool3DGradSmallKernel<DTYPE_ORIG_X, int32_t, int32_t, IS_CHECK_RANGE> op(pipe, tilingData);
    op.Init(orig_x, orig_y, grads, y);
    op.Process();
}
```

通过 `IS_CHECK_RANGE` 模板参数直接传递，无需在入口处分发。

**优化效果**

| 维度 | 优化前 | 优化后 |
|------|--------|--------|
| NCDHW idxDtype | 动态计算 | 固定 TPL_INT32 |
| NCDHW isCheckRange | 从 split data 读取 | 成员变量 |
| NCDHW GetTilingKey | 7 行 | 5 行（与 NDHWC 一致） |
| cpp NCDHW 分支 | 4 个 | 1 个（与 NDHWC 一致） |
| 代码复杂度 | 高 | 低 |

**与 NDHWC 的一致性**

优化后 NCDHW 和 NDHWC 的 `GetTilingKey()` 完全一致（除 `isChannelLast` 值不同）：

```cpp
// NCDHW (优化后)
uint64_t MaxPool3DGradNCDHWSmallKernelTiling::GetTilingKey() const
{
    uint32_t idxDtype = TPL_INT32;
    uint32_t isSimt = 0;
    uint32_t isChannelLast = 0;  // NCDHW = 0
    uint32_t useINT64Index = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, isCheckRange_, useINT64Index);
}

// NDHWC (现有)
uint64_t MaxPool3DGradNDHWCSmallKernelTiling::GetTilingKey() const
{
    uint32_t idxDtype = TPL_INT32;
    uint32_t isSimt = 0;
    uint32_t isChannelLast = 1;  // NDHWC = 1
    uint32_t useINT64Index = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, isCheckRange_, useINT64Index);
}
```

### 5. 性能验证方案

#### 5.1 测试矩阵

- dtype: float16, bfloat16, float32
- shape: 小/中/大 N×C×D×H×W 组合
- ksize: 2×2×2, 3×3×3, 5×5×5
- stride: 1, 2
- padding: SAME, VALID, CALCULATED

#### 5.2 性能对比基线与指标

- 基线：优化前的 NCDHW Small Kernel 路径
- 指标：端到端执行时间（cycle 数）
- 对比维度：优化前 vs 优化后，按 shape 大小分组

#### 5.3 Profiling 方法

- 指令级 cycle 分析：对比 `Reg::Div` vs `FastDivImpl` 的指令数差异
- 整体性能：使用算子测试框架测量端到端时间
- 重点关注大 shape 场景（NC 数量多、DHW 输出维度大），此时 Gather 阶段的索引反算调用次数多，收益更显著

---

## 第二部分：NDHWC SIMD 模板实现

### 1. 需求分析

#### 1.1 现状

- `max_pool3d_grad` 的 Small Kernel 路径（`Pool3DGradSmallKernel`）仅支持 NCDHW 格式，`IsCapable()` 中 `inputFormat != FORMAT_NCDHW` 直接返回 false
- NDHWC 格式当前仅有 SIMT 路径（`MaxPool3DGradSimtKernel`），对小 kernel 场景性能不佳
- 正向 pool3d NDHWC（`pool_3d_common`）已有完整的两级分发体系，可作为参考

#### 1.2 目标

为 `max_pool3d_grad` 新增 NDHWC SIMD 路径，覆盖小 kernel 场景，与现有 SIMT 路径互补。

#### 1.3 与 SIMT 路径的互补关系

- SIMT 路径：适合大 kernel、大 shape 场景（线程级并行，256 线程并发）
- SIMD 路径：适合小 kernel 场景（向量寄存器级并行，Gather/Scatter 指令加速）
- Tiling 层通过 `IsCapable()` 优先级自动选择最优路径

### 2. 正向算子现有实现分析

#### 2.1 分发架构总览

正向 pool NDHWC 采用**两级分发**，不是三路并列：

```
第一级：Small Kernel Tiling (高优先级) vs Big Kernel Tiling (低优先级/fallback)
         ↓                                    ↓
第二级：按 C 大小分两路                   内部分裂模式
  ├── 小C (Gather)                       NO_SPLIT / SPLIT_D / SPLIT_H / SPLIT_W / SPLIT_C
  └── 大C (LoadAlign)
```

#### 2.2 第一级：Small Kernel vs Big Kernel

| 维度 | Small Kernel Tiling | Big Kernel Tiling |
|------|--------------------|--------------------|
| 优先级 | 高（priority 12） | 低（priority 13） |
| 触发条件 | UB 可容纳最小分块配置 | Small Kernel `IsCapable()` 返回 false |
| 额外条件 | 输出元素数 >= coreNum | `kD*kH*kW*C*dtypeSize >= 256` 且 `N*D*H*W < 2*coreNum` |
| Tiling Key | 200001/211110/222220 等 | 411110 |
| 2D 是否有 | 无独立路径 | 无独立路径 |

#### 2.3 第二级：Small Kernel 内部按 C 大小分发

**阈值**：`channels * dtypeSize >= NOT_GATHER_THRESHOLD (64 bytes)`

| dtype | dtypeSize | 大C 阈值 |
|-------|-----------|----------|
| float16 | 2 | C >= 32 |
| bfloat16 | 2 | C >= 32 |
| float32 | 4 | C >= 16 |

| 子路径 | 条件 | Tiling Key (无pad) | Tiling Key (有pad) | Kernel 类 |
|--------|------|-------------------|-------------------|-----------|
| 小C (Gather) | `C * dtypeSize < 64` | 200001 | 211110 | `Pool3dNDHWCSmallKernel` / `Pool3dNDHWCSmallKernelPad` |
| 大C (LoadAlign) | `C * dtypeSize >= 64` | 222220 | 222221 | `Pool3dNDHWCBigChannel` / `Pool3dNDHWCBigChannelPad` |

#### 2.4 小C 路径详解（Gather）

**文件**：`pool_3d_common/op_kernel/arch35/pool_3d_ndhwc_small_kernel.h`

**核心思路**：C 维度短，单个空间位置的 C 数据不足以填满向量寄存器，需 Gather 跨多个 DHW 位置聚合数据。

**数据加载**：
- `CopyInMultiRows`：`DataCopyPad` 加载，`blockLen = inCols * channels * sizeof(T)`，C 随 W 一起连续
- C 是最内层维度（stride=1），Gather 索引将多个空间位置的 C 数据聚合到一个 VReg

**Gather 索引生成**（`pool_3d_ndhwc_gather_index_common.h`）：
```
ShapeInfo = {
    inStride:     {1, channels, oneRowElements, onePlaneElements, oneBatchElements},
    gatherSize:   {channels, outUbFactorW, outUbFactorH, outUbFactorD, ubFactorN},
    gatherStride: {1, sW, sH, sD, 1}
}
```

**四级并发策略**：

| 策略 | Gather 维度 | 条件 | 外循环 |
|------|------------|------|--------|
| `GATHER_SINGLE_ROW` | 2D (W×C) | W 维度大 | n, d, h |
| `GATHER_MULTI_ROW` | 3D (H×W×C) | H×W 适中 | n, d |
| `GATHER_MULTI_PLANE` | 4D (D×H×W×C) | D×H×W 适中 | n |
| `GATHER_MULTI_BATCH` | 5D (N×D×H×W×C) | 全部适中 | 无 |

**Max 比较**（`MaxPool3DImpl` in `pool_3d_common.h`）：
- 初始化 `-inf`
- 三层 kernel 循环 (kD, kH, kW)
- 每个位置：`Reg::Gather(vd1, srcAddr, v2, pMask)` → `Reg::Max(res, vd1, res, pMask)`

**Padding 变体**：`Pool3dNDHWCSmallKernelPad<T, OP_TYPE, OUT_DIV>`
- 独立类，加载后用 `CopyPad::CopyAndPad<NEG_INF>` 填充 padding 区域
- 通过 `dLower/dUpper, hLower/hUpper, wLower/wUpper` 裁剪边界

#### 2.5 大C 路径详解（LoadAlign）

**文件**：`pool_3d_common/op_kernel/arch35/pool_3d_ndhwc_big_channel.h`

**核心思路**：C 维度连续内存足够长，不需要 Gather 索引优化，按 C 分块直接处理。

**数据加载**：
- `CopyInMultiChannels`：C 对齐到 UB block size，`alignChannels = CeilAlign(C, blockSize/sizeof(T))`
- `blockLen = C * sizeof(T)`，C 维度连续加载，不使用 Gather

**Compute**（`ComputeSingleChannels`）：
- 四层循环 (n, d, h, w)，每个空间位置独立处理
- C 维度按 `repeatElm = VRegSize / sizeof(T)` 分块迭代：`cLoop = alignChannels / repeatElm`
- 每块内调用 `MaxPoolSingleChannel`：
  - 三层 kernel 循环 (kD, kH, kW)
  - `Reg::LoadAlign` + `Reg::CreateAddrReg` 编码 3D 偏移到地址寄存器
  - `Reg::Max(res, vd0, res, pMask)` 更新最大值

**与 Gather 路径的关键差异**：

| 维度 | 小C (Gather) | 大C (LoadAlign) |
|------|-------------|-----------------|
| C 数据加载 | `Reg::Gather`（索引收集） | `Reg::LoadAlign`（连续对齐加载） |
| 并行粒度 | 多个空间位置 × C 同时向量化 | 单个空间位置，C 分块迭代 |
| 索引计算 | 预计算 Gather 索引向量 | `Reg::CreateAddrReg` 编码偏移 |
| 向量寄存器利用率 | C 短时充分利用 | C 长时充分利用 |

**Padding 变体**：`Pool3dNDHWCBigChannelPad<T, OP_TYPE, OUT_DIV>`
- 使用 `CopyPad::CopyAndPad<NEG_INF>` 填充

#### 2.6 Big Kernel 路径详解（Fallback）

**文件**：`pool_3d_common/op_kernel/arch35/pool_3d_big_kernel_ndhwc.h`

**核心思路**：kernel 体积大，UB 无法一次容纳完整窗口数据，需分块加载。不区分 C 大小，内部按 UB 容量自动选择分裂模式。

**触发条件**：Small Kernel Tiling 的 `IsCapable()` 返回 false，且 `kD*kH*kW*C*dtypeSize >= 256`。

**内部分裂模式**（运行时由 `tilingMode_` 决定）：

```
if (kD*kH*kW*cAlign + outBuf fits in UB)  → NO_SPLIT
elif (kH*kW*cAlign + outBuf fits)          → SPLIT_D（D 维度分块，跨块 Max 归约）
elif (kW*cAlign + outBuf fits)             → SPLIT_H（H 维度分块）
elif (cAlign + outBuf fits)                → SPLIT_W（W 维度分块）
else                                       → SPLIT_C（C 维度也需分块）
```

**两个 Compute 子路径**（按 C 大小在运行时选择）：

| 子路径 | 条件 | 数据加载方式 |
|--------|------|------------|
| `ComputeSingleNorm` | `C * sizeof(T) >= 32 bytes` | `Reg::LoadAlign` + `Reg::CreateAddrReg` |
| `ComputeSingleWithGather` | `C * sizeof(T) < 32 bytes` | `Reg::Arange` + `Reg::Muls(v, v, C)` 生成 Gather 索引 |

**Padding 处理**：无独立 pad 类，`CalcKernelSize` 裁剪 kernel 窗口到有效输入范围，padding 区域不被加载。

#### 2.7 2D MaxPoolWithArgmax NHWC 对比

2D 没有 Big Kernel 路径，只有 Small Kernel 内部的两路分发：

**阈值**：`2 * C > VRegSize / sizeof(index_type)` → Big C，否则 Small C

| 维度 | 2D Small C | 2D Big C |
|------|-----------|---------|
| 类名 | `MaxPoolWithArgmaxSmallC` | `MaxPoolWithArgmaxNhwCKernel` |
| 继承关系 | 继承自 Big C 基类 | 基类 |
| C 数据加载 | `Reg::Gather` | `Reg::LoadAlign` |
| 并发策略 | MultiBatch / MultiRow / SingleRow | 逐空间位置，C 分块迭代 |
| argmax 格式 | v1: HWC 线性索引; v3: HW 平面索引 | HWC 线性索引 |
| NaN 传播 | v1 支持 NANPROP | v1 支持 NANPROP |
| Tiling Key | 700001/700002 | 800001/800002 |

额外逻辑：如果 kernel 被 split 或 `wOutputInner==1 && hOutputInner==1`，强制走 Big C。

#### 2.8 3D vs 2D 对比总结

| 维度 | 2D NHWC | 3D NDHWC |
|------|---------|---------|
| 路径数 | 2（Big C / Small C） | 2 + 1 fallback（Small Kernel 内 Big C / Small C + Big Kernel） |
| 分发层级 | 一级（仅按 C 大小） | 两级（先按 kernel 体积，再按 C 大小） |
| 阈值 | `2*C > VRegSize/sizeof(idx)` | `C*dtypeSize >= 64` (bytes) |
| Big C 数据加载 | `Reg::LoadAlign` | `Reg::LoadAlign` + `CreateAddrReg` |
| Small C 数据加载 | `Reg::Gather` + 预计算索引 | `Reg::Gather` + 预计算索引 |
| Gather 索引维度 | 2D/3D/4D (W/H/N × C) | 2D/3D/4D/5D (W/H/D/N × C) |
| Padding 处理 | 基类内 IS_PAD 模板参数 | 独立 Pad 类 + CopyAndPad |
| Big Kernel 路径 | 无 | 有（kernel 体积大时分块加载） |

### 3. max_pool3d_grad NDHWC 实现方案

#### 3.1 Tiling

##### 3.1.1 UB 分配策略

采用 **TBufPool alias** 模式，forward 和 backward 阶段分时复用同一块 UB 内存。

**核心思路**：

- argmax buffer、help buffer 通过 `pipe_.InitBuffer()` 分配，跨 forward/backward 持久化
- 创建两个 TBufPool：`forwardBufPool_` 和 `backwardBufPool_`
- `backwardBufPool_` 通过 alias 参数共享 `forwardBufPool_` 的物理内存
- 每个阶段结束后调用 `Reset()` 释放该阶段的 buffer
- 总 UB = argmaxBuf + helpBuf + max(forwardSize, backwardSize)

**Kernel 侧实现**（`max_pool3d_grad_ndhwc_impl_gather.h`）：

```cpp
// 1. 持久化 buffer（跨 forward/backward）
argmaxBuff_.InitBuffer(tilingData_.base.argmaxBufferSize);
helpBuf_.InitBuffer(HELP_BUFFER);

// 2. TBufPool alias: forward/backward 分时复用同一块 UB
int64_t forwardSize = tilingData_.base.inputBufferSize * BUFFER_NUM;
int64_t backwardSize = tilingData_.base.gradBufferSize * BUFFER_NUM + 
                       tilingData_.base.outputBufferSize * BUFFER_NUM;
totalStageBufferSize_ = (forwardSize > backwardSize) ? forwardSize : backwardSize;

forwardBufPool_.InitBufPool(forwardSize);
backwardBufPool_.InitBufPool(backwardSize, forwardBufPool_);  // alias
```

**Process 流程**：

```cpp
for (loopNum = 0; loopNum < curCoreProcessNum_; ++loopNum) {
    ScalarCompute(loopNum);
    
    // === Forward: input → Gather → argmax ===
    __ubuf__ T* inputAddr = (__ubuf__ T*)forwardBufPool_.AllocBuffer(
        tilingData_.base.inputBufferSize * BUFFER_NUM);
    ForwardScalarCompute();
    ForwardCopyIn(inputAddr);
    Forward(inputAddr);
    forwardBufPool_.Reset();
    
    // === Backward: grad → Scatter → output ===
    __ubuf__ T* gradAddr = (__ubuf__ T*)backwardBufPool_.AllocBuffer(
        tilingData_.base.gradBufferSize * BUFFER_NUM);
    __ubuf__ T* outputAddr = (__ubuf__ T*)backwardBufPool_.AllocBuffer(
        tilingData_.base.outputBufferSize * BUFFER_NUM);
    CopyInGrad(gradAddr);
    Backward(gradAddr, outputAddr);
    CopyOut(outputAddr);
    backwardBufPool_.Reset();
}
```

**内存布局**：

```
持久化 buffer:
| argmaxBuff_ (forward写→backward读) | helpBuf_ |

TBufPool 共享区域 (forwardBufPool_ / backwardBufPool_ alias):
Forward 阶段: | inputBuf[0] | inputBuf[1] |
Backward 阶段: | gradBuf[0] | gradBuf[1] | outputBuf |
```

**收益分析**（以 NDHWC float32, C=64, tile: highAxis=1, dOut=4, hOut=4, wOut=8, kernel=3×3×3, stride=1 为例）：

| Buffer | 尺寸 |
|--------|------|
| inputBuf | 1 × 6 × 6 × 10 × 64 × 4 = 92,160 bytes |
| gradBuf | 1 × 6 × 6 × 10 × 64 × 4 = 92,160 bytes |
| outputBuf | 1 × 4 × 4 × 8 × 64 × 4 = 32,768 bytes |
| argmaxBuf | 1 × 6 × 6 × 10 × 4 = 1,440 bytes |

| 策略 | 公式 | 总 UB |
|------|------|-------|
| 策略一（全双缓冲） | (input+output+grad+argmax) × 2 | 437,056 bytes |
| 策略二（分时复用） | argmax + max(input×2, grad×2+output×2) | 251,296 bytes |
| **节省** | — | **185,760 bytes (42%)** |

节省来源：正向的 inputBuf 和反向的 gradBuf+outputBuf 不再同时占用 UB，而是分时复用同一块区域。NDHWC 下 inputBuf 含 C 因子，C 越大节省越多。

**与 2D BigKernel 方案的差异**：

| 特性 | 2D BigKernel | NCDHW/NDHWC 实现 |
|------|-------------|------------------|
| Buffer 管理 | 2 个 TBufPool（forward + backward，alias） | 2 个 TBufPool（forward + backward，alias） |
| 实现复杂度 | 较高（需要管理两个 BufPool） | 较高（需要管理两个 BufPool） |
| 内存效率 | 高 | 高 |
| API 复杂度 | 需要 InitBuffer/Reset | 需要 InitBuffer/Reset |

**与 NCDHW 原始实现的对比**：

| 特性 | NCDHW (原始) | NCDHW/NDHWC (新实现) |
|------|-------------|---------------------|
| Buffer 管理 | 一次性分配所有 buffer（TQue + TBuf） | 2 个 TBufPool（forward + backward，alias） |
| Forward/Backward | 合并在 Compute() | 分开，共享内存 |
| CopyIn | 同时加载 input+grad（TQue 双缓冲） | 分开加载（TBufPool 管理） |
| 内存效率 | 低（所有 buffer 同时存在） | 高（forward/backward 共享） |
| 代码复杂度 | 中（TQue 管理） | 较高（TBufPool 管理） |

**优化效果**：NCDHW 已优化为 TBufPool 共享方案，与 NDHWC 保持一致，内存效率提升约 42%。

##### 3.1.2 Buffer 计算公式（NDHWC）

**NDHWC 与 NCDHW 的关键差异**：所有 buffer 的 blockLen 都含 C 因子，C 是最内层连续维度。

**输入空间维度推导**（从输出 tile 反推输入 tile）：

```cpp
dInputInner = CeilDiv(dOutputInner + dKernel - 1, dStride);
hInputInner = CeilDiv(hOutputInner + hKernel - 1, hStride);
wInputInner = CeilDiv(wOutputInner + wKernel - 1, wStride);
```

**四个 Buffer 公式**：

| Buffer | NCDHW 公式 | NDHWC 公式 |
|--------|-----------|-----------|
| `inputBuf` | `highAxis × dIn × hIn × wInAligned × dtypeSize` | `highAxis × dIn × hIn × wIn × C × dtypeSize` |
| `gradBuf` | `highAxis × dIn × hIn × wInAligned × dtypeSize` | `highAxis × dIn × hIn × wIn × C × dtypeSize` |
| `argmaxBuf` | `highAxis × dIn × hIn × wIn × indexSize` | `highAxis × dOut × hOut × wOut × indexSize` |
| `outputBuf` | `highAxis × dOut × hOut × wOutAligned × 4` | `highAxis × dOut × hOut × wOut × C × 4` |

**对齐处理**：

- NCDHW 下 W 维度需要对齐到 `maxDataNumInOneBlock = ubBlockSize / dtypeSize`
- NDHWC 下 C 是最内层，W×C 整体连续，对齐粒度变为 `CeilAlign(C, ubBlockSize / dtypeSize)`
- 大C 路径：`alignChannels = CeilAlign(C, ubBlockSize / dtypeSize)`，buffer 按 `alignChannels` 分配
- 小C 路径：C 整体放入 VReg，无需额外对齐

**总 UB 公式**：

```cpp
// 正向阶段：加载 orig_x，计算 MaxPool + argmax
forwardStageSize = inputBuf × DOUBLE_BUFFER + MERGE_BUF_ALIGN;

// 反向阶段：加载 grads，Scatter 梯度，写出 y
backwardStageSize = gradBuf × DOUBLE_BUFFER + outputBuf × DOUBLE_BUFFER;

// argmax 持久化，正反向分时复用
totalBufferSize = argmaxBuf + max(forwardStageSize, backwardStageSize);

// Padding 场景额外开销（可选，参考 NCDHW Small Kernel）
if (isPad) {
    totalBufferSize += inputBuf;  // 额外的 padding buffer
}
```

##### 3.1.3 IsCapable 判断条件

```cpp
bool MaxPool3DGradNDHWCSmallKernelTiling::IsCapable()
{
    // 1. 格式校验
    if (inputData.inputFormat != ge::Format::FORMAT_NDHWC) return false;

    // 2. Dilation 校验（与 NCDHW Small Kernel 一致）
    if (dDilation != 1 || hDilation != 1 || wDilation != 1) return false;

    // 3. 索引范围校验（FastDiv 仅支持 uint32）
    int64_t inputDataCount = nX * cX * dX * hX * wX;
    if (inputDataCount > MAX_INT32) return false;

    // 4. UB 容量校验：最小分块配置可放入 UB
    SetMinimalSplit();  // highAxis=1, dOut=1, hOut=1, wOut=min(wX, proDataNumInOneBeatT2)
    DoBufferCalculate();
    if (totalBufferSize > availableUb) return false;

    // 5. 并行度校验
    int64_t totalLoops = nX * cX * dGrad * hGrad * wGrad;
    if (totalLoops < coreNum_) return false;

    return true;
}
```

**最小分块配置**：

```cpp
void SetMinimalSplit()
{
    splitData.highAxisInner = 1;
    splitData.dOutputInner = 1;
    splitData.hOutputInner = 1;
    splitData.wOutputInner = std::min(inputData.wX, baseData.proDataNumInOneBeatT2);
    splitData.cOutputInner = inputData.cX;  // NDHWC 下 C 不切分（最小配置）
}
```

##### 3.1.4 GetTilingKey 编码

**编码维度**：

```cpp
uint64_t GetTilingKey() const
{
    uint32_t idxDtype = TPL_INT32;  // 固定 INT32
    uint32_t isSimt = 0;
    uint32_t isChannelLast = 1;  // NDHWC
    uint32_t useINT64Index = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, isCheckRange_, useINT64Index);
}
```

**说明**：`isCheckRange_` 是 tiling 类的成员变量，仅在 host 侧用于编码 tiling key，不传给 kernel（与 NCDHW 的 `Pool3DGradNCDHWSplitInfo::isCheckRange` 设计一致）。对齐切分时设为 0，非对齐切分时设为 1。

**Tiling Key 映射表**：

| isCheckRange | Tiling Key | Kernel 类 |
|--------------|-----------|-----------|
| 0 | key A | `MaxPool3DGradNDHWCSmallKernel<T, int32_t, 0>` |
| 1 | key B | `MaxPool3DGradNDHWCSmallKernel<T, int32_t, 1>` |

Kernel 内部运行时按 C 大小选择 Gather / LoadAlign 路径，不在 Tiling Key 层面分发。

##### 3.1.5 Tiling 搜索策略

参考 `pool3d_grad_ncdhw_small_kernel_tiling.cpp:308-351` 的优先级级联搜索：

```cpp
void DoUBTiling()
{
    // 优先级 1：沿 NC 轴切分（保持完整 DHW）
    if (TrySplitNC()) return;

    // 优先级 2：沿 D 轴对齐切分（无 pad/overlap 时）
    if (!isPad_ && TrySplitAlignD()) return;

    // 优先级 3：沿 H 轴对齐切分
    if (!isPad_ && TrySplitAlignH()) return;

    // 优先级 4：沿 W 轴对齐切分
    if (!isPad_ && TrySplitAlignW()) return;

    // 优先级 5：细粒度非对齐切分（最后手段）
    SplitUnalignDHW();
}
```

**每个策略使用二分搜索**：

```cpp
bool TrySplitAlignD()
{
    int64_t lo = 1, hi = dGrad;
    while (lo < hi) {
        int64_t mid = (lo + hi + 1) / 2;
        splitData.dOutputInner = mid;
        DoBufferCalculate();
        if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    splitData.dOutputInner = lo;
    return IsMeetUBSize();
}
```

**NDHWC 特殊处理**：

- 小C 路径：C 不切分（整体放入 VReg），仅切分 DHW
- 大C 路径：C 可切分为 `cOutputInner`，按 `alignChannels` 对齐
- `IsMeetUBSize()` 校验：`totalBufferSize <= availableUb`

##### 3.1.6 Tiling 数据结构

**复用 `Pool3DGradNCDHWTilingData`，新增 NDHWC 专用字段**：

```cpp
struct Pool3DGradNDHWCTilingData {
    Pool3DGradNCDHWTilingData base;  // 复用 NCDHW 所有字段

    // === NDHWC 新增字段 ===
    int64_t cDim;                    // C 维度大小
    int64_t cOutputInner;            // C 轴切分 inner
    int64_t cOutputTail;             // C 轴切分 tail
    int64_t cOutputOuter;            // C 轴切分 outer
    int64_t isBigKernel;             // 0=小kernel, 1=大kernel
};
```

**说明**：`isCheckRange` 不在 tiling data 中，而是作为 tiling 类的成员变量 `isCheckRange_`（与 NCDHW 的 `Pool3DGradNCDHWSplitInfo::isCheckRange` 设计一致），仅在 host 侧用于编码 tiling key。
```

**C 维度相关字段说明**：

| 字段 | 小C 路径 | 大C 路径 |
|------|---------|---------|
| `cDim` | C 整体大小 | C 整体大小 |
| `cOutputInner` | = cDim（不切分） | C 分块大小 |
| `cOutputTail` | 0 | C 尾部大小 |
| `cOutputOuter` | 1 | C 分块数 |

##### 3.1.7 Workspace 分配

**参考现有 SIMT 路径**（`max_pool3d_grad_simt_tiling.cpp:249-258`）：

```cpp
ge::graphStatus GetWorkspaceSize()
{
    auto sys_workspace = WS_SYS_SIZE;  // 16 MB
    size_t argmaxSize = outShapeSize * sizeof(int64_t);  // argmax 存 GM（SIMT 路径）

    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    currentWorkspace[0] = argmaxSize + sys_workspace;
    return ge::GRAPH_SUCCESS;
}
```

**SIMD 路径的 Workspace**：

- argmax 在 UB 中计算和消费，**不需要 GM workspace**
- 仅分配系统 workspace：`currentWorkspace[0] = WS_SYS_SIZE;`
- 与 NCDHW Small Kernel 基类一致（`max_pool3d_grad_tiling_base.cpp:514-521`）

##### 3.1.8 Local Memory 配置

**参考现有 Small Kernel 路径**：

- 不调用 `SetLocalMemorySize()`，UB 大小由 tiling data 中的 buffer 尺寸隐式控制
- `availableUb = ubSize - UB_RESVERVED_SIZE`（`UB_RESVERVED_SIZE = 5120 bytes`）
- Kernel 侧通过 `InitBufPool` 分配实际 UB buffer

**与 SIMT 路径的差异**：

| 路径 | UB 配置方式 |
|------|------------|
| SIMT | `SetLocalMemorySize(ubSize - 128KB)`，显式设置 |
| SIMD Small Kernel | 隐式，通过 tiling data buffer 尺寸控制 |

##### 3.1.9 NDHWC Tiling 公共类抽取

**问题定位**

当前 NDHWC 的 tiling 搜索逻辑全部自包含在 `max_pool3d_grad_ndhwc_small_kernel_tiling.cpp`（564 行）中。
`AvgPool3DGradNDHWCTiling`（`avg_pool3_d_grad_ndhwc_tiling.cpp`，526 行）采用了完全相同的搜索策略：

| 方法 | MaxPool3DGrad | AvgPool3DGrad | 逻辑一致？ |
|------|---------------|---------------|-----------|
| `TrySplitN` | 二分搜索 N，D/H/W/C 全载 | 相同 | ✅ |
| `TrySplitAlignD/H/W` | 二分搜索 stride 对齐倍数 | 相同 | ✅ |
| `TrySplitAlignC` | cache line 对齐二分搜索 | 相同 | ✅ |
| `SplitUnalignDHWC` | D→H→W 缩减 + C fallback | 相同 | ✅ |
| `SearchBestTiling` | N→AlignD/H/W/C→Unalign | 相同 | ✅ |
| `DoBlockTiling` | 5D outer 乘积 | 相同 | ✅ |
| `IsMeetTargetCoreNum` | 5D outer ≥ coreNum | 相同 | ✅ |
| `DoBufferCalculate` | 分时复用 + argmax | 简单 ×2 | ❌ |
| `SetTilingData` | 写 `Pool3DGradNDHWCTilingData` | 写 `AvgPool3DGradNDHWCTilingData` | ❌ |

~400 行搜索逻辑完全重复，仅 buffer 公式和 tiling data 写入不同。

**参考：NCDHW 公共类模式**

```
pool_grad_common/op_host/arch35/
  pool3d_grad_ncdhw_small_kernel_tiling.h   ← InputInfo/BaseInfo/SplitInfo + helper class
  pool3d_grad_ncdhw_small_kernel_tiling.cpp ← 搜索逻辑（非 virtual，NCDHW buffer 公式统一）

max_pool3d_grad/op_host/arch35/
  max_pool3d_grad_tiling.h                  ← MaxPool3DGradNCDHWTilingHelper : common class
  max_pool3d_grad_small_kernel_tiling.cpp   ← 委托给 helper
```

NDHWC 与 NCDHW 的关键差异：NCDHW 的 buffer 公式在算子间一致（无 argmax 差异），`DoBufferCalculate` 不需要 virtual。
NDHWC 的 buffer 公式因算子而异（MaxPool3DGrad 分时复用 + argmax，AvgPool3DGrad 简单 ×2），buffer 计算逻辑放在子类中。基类通过 `virtual IsMeetUBSize() = 0` 桥接搜索逻辑和子类的 buffer 计算。

**公共类设计**

新建文件：`pool_grad_common/op_host/arch35/pool3d_grad_ndhwc_small_kernel_tiling.h`

```cpp
struct Pool3DGradNDHWCInputInfo {
    int64_t dPad, hPad, wPad, dPadBack, hPadBack, wPadBack;
    int64_t dStride, hStride, wStride;
    int64_t dKernel, hKernel, wKernel;
    int64_t dDilation, hDilation, wDilation;
    int64_t nX, cX, dX, hX, wX;
    int64_t dGrad, hGrad, wGrad;
    ge::DataType inputDtype;
    ge::Format inputFormat;
};

struct Pool3DGradNDHWCBaseInfo {
    int64_t vRegSize, ubBlockSize;
    int64_t inputBytes, indexBytes;
    int64_t availableUb;
    int64_t totalCoreNum, coreUsedForBestPerformance;
    int64_t maxDataNumInOneBlock;
    int64_t proDataNumInOneBeat;
    int64_t moveDataNumCacheLine;
    int64_t dProBatchSize, hProBatchSize, wProBatchSize;
    int64_t isPad, isOverlap;
};

struct Pool3DGradNDHWCSplitInfo {
    int64_t isCheckRange{0};
    int64_t nOutputInner{1}, nOutputTail{1}, nOutputOuter{1};
    int64_t dOutputInner{1}, dOutputTail{1}, dOutputOuter{1};
    int64_t hOutputInner{1}, hOutputTail{1}, hOutputOuter{1};
    int64_t wOutputInner{1}, wOutputTail{1}, wOutputOuter{1};
    int64_t cOutputInner{1}, cOutputTail{1}, cOutputOuter{1};
    int64_t normalCoreProcessNum{0}, tailCoreProcessNum{0};
    int64_t usedCoreNum{0}, totalBaseBlockNum{0};
    int64_t inputBufferSize{0}, outputBufferSize{0};
    int64_t gradBufferSize{0}, argmaxBufferSize{0};
    int64_t totalBufferSize{0};
};

class Pool3DGradNDHWCSmallKernelCommonTiling {
public:
    Pool3DGradNDHWCSmallKernelCommonTiling(Pool3DGradNDHWCInputInfo* input);
    virtual ~Pool3DGradNDHWCSmallKernelCommonTiling() = default;

    void InitializationVars(gert::TilingContext* ctx, int64_t ubSize, int64_t coreNum);
    ge::graphStatus DoOpTiling(gert::TilingContext* ctx);
    ge::graphStatus PostTiling(gert::TilingContext* ctx, uint64_t key);
    Pool3DGradNDHWCSplitInfo& GetSplitData();
    Pool3DGradNDHWCBaseInfo& GetBaseData();

    virtual void SetTilingData(gert::TilingContext* ctx) = 0;

protected:
    void SearchBestTiling();
    void DoUBTiling();
    void DoBlockTiling();
    bool TrySplitN();
    bool TrySplitAlignD();
    bool TrySplitAlignH();
    bool TrySplitAlignW();
    bool TrySplitAlignC();
    void SplitUnalignDHWC();
    void DynamicAdjustmentDHW();
    virtual bool IsMeetUBSize() = 0;
    bool IsMeetTargetCoreNum() const;

    Pool3DGradNDHWCBaseInfo baseData;
    Pool3DGradNDHWCSplitInfo splitData;
    Pool3DGradNDHWCInputInfo* inputData;
};
```

**方法归属**

| 方法 | 位置 | 说明 |
|------|------|------|
| `InitializationVars` | **common** | 计算 vRegSize/ubBlockSize/inputBytes/indexBytes/availableUb/maxDataNumInOneBlock/proDataNumInOneBeat/moveDataNumCacheLine/proBatchSize/isPad/isOverlap |
| `TrySplitN` | **common** | D/H/W/C=full，二分搜索 N |
| `TrySplitAlignD/H/W` | **common** | N=1，其他轴=full，二分搜索目标轴 stride 对齐倍数 |
| `TrySplitAlignC` | **common** | N=1，D/H/W=stride，二分搜索 C（cache line 对齐） |
| `SplitUnalignDHWC` | **common** | D→H→W 迭代缩减 + C fallback |
| `DynamicAdjustmentDHW` | **common** | D→H→W 缩减顺序 |
| `SearchBestTiling` | **common** | `N → AlignD/H/W/C → UnalignDHWC` 级联 |
| `DoUBTiling` | **common** | SearchBestTiling + 计算 5 轴 outer/tail |
| `DoBlockTiling` | **common** | `totalBaseBlockNum = nOuter × cOuter × dOuter × hOuter × wOuter` |
| `IsMeetTargetCoreNum` | **common** | 5D outer 乘积 ≥ coreNum |
| `IsMeetUBSize` | **算子 override** | `virtual = 0`，子类实现：调用本地 `DoBufferCalculate()` → `totalBufferSize ≤ availableUb` |
| `DoOpTiling` | **common** | 编排：`DoUBTiling → DoBlockTiling → SetTilingData(virtual)` |
| `PostTiling` | **common** | `SetTilingKey + SetBlockDim` |
| `DoBufferCalculate` | **算子类** | 普通方法（非 virtual），MaxPool3DGrad: 分时复用 + argmax + big kernel 分支；AvgPool3DGrad: 简单 ×2 |
| `SetTilingData` | **算子 override** | 写入各自的 tiling data 结构体 |

**max_pool3d_grad 侧改造**

`max_pool3d_grad_tiling.h` 新增 TilingImpl：

```cpp
class MaxPool3DGradNDHWCTilingImpl : public Pool3DGradNDHWCSmallKernelCommonTiling {
public:
    MaxPool3DGradNDHWCTilingImpl(Pool3DGradNDHWCInputInfo* input)
        : Pool3DGradNDHWCSmallKernelCommonTiling(input), inputData(input) {}
    void DoBufferCalculate();
    void SetTilingData(gert::TilingContext* context) override;
    int64_t isBigKernel = 0;
protected:
    bool IsMeetUBSize() override;
private:
    Pool3DGradNDHWCInputInfo* inputData;
};
```

`MaxPool3DGradNDHWCSmallKernelTiling` 简化：
- 删除所有 private 搜索方法（TrySplit\*、SearchBestTiling、SplitUnalignDHWC 等）
- 新增 `MaxPool3DGradNDHWCTilingImpl* ndhwcBase` 成员（类似 NCDHW 的 `base`）
- `IsCapable()` 调用 `ndhwcBase->InitializationVars()` + `ndhwcBase->DoBufferCalculate()`
- `DoOpTiling()` 调用 `ndhwcBase->DoOpTiling()`，再设置算子特有字段（isBigKernel）
- `PostTiling()` 委托给 `ndhwcBase->PostTiling()`

`max_pool3d_grad_ndhwc_small_kernel_tiling.cpp` 变化：
- `DoBufferCalculate` 和 `SetTilingData` 移到 `MaxPool3DGradNDHWCTilingImpl`
- 删除 ~400 行搜索逻辑（已在 common）
- 文件从 564 行缩减到 ~200 行

**文件改动清单**

| 文件 | 操作 | 改动量 |
|------|------|--------|
| `pool_grad_common/op_host/arch35/pool3d_grad_ndhwc_small_kernel_tiling.h` | **新建** | ~120 行 |
| `pool_grad_common/op_host/arch35/pool3d_grad_ndhwc_small_kernel_tiling.cpp` | **新建** | ~400 行 |
| `max_pool3d_grad/op_host/arch35/max_pool3d_grad_tiling.h` | 新增 TilingImpl 类，简化 NDHWC tiling 类 | +20 / -15 行 |
| `max_pool3d_grad/op_host/arch35/max_pool3d_grad_ndhwc_small_kernel_tiling.cpp` | 委托给 TilingImpl | ~200 行（从 564 行） |

**后续复用：AvgPool3DGrad 迁移**

1. `avg_pool3_d_grad/CMakeLists.txt` DEPENDENCIES 添加 `pool_grad_common`
2. 创建 `AvgPool3DGradNDHWCTilingImpl : Pool3DGradNDHWCSmallKernelCommonTiling`
3. Override `DoBufferCalculate()`（简单 ×2 公式）和 `SetTilingData()`（写 `AvgPool3DGradNDHWCTilingData`）
4. 从 `AvgPool3DGradInputInfo` 填充 `Pool3DGradNDHWCInputInfo`
5. 替换 `AvgPool3DGradNDHWCTiling` 中的搜索方法为 TilingImpl 委托

#### 3.2 Tiling 数据结构

##### 3.2.1 复用或扩展 `Pool3DGradNCDHWTilingData`

- 复用字段：DHW 维度的 kernel/stride/pad/dilation、分块参数（Inner/Tail/Outer）、buffer 大小
- 新增字段：`cDim`、`cOutputInner`、`cOutputTail`、`cOutputOuter`、`isBigKernel`

##### 3.2.2 C 维度相关 tiling 字段

- `cDim`：C 维度大小
- `cOutputInner`：C 维度分块大小
- `cOutputTail`：C 维度尾部大小
- `cOutputOuter`：C 维度分块数

#### 3.3 Kernel 入口适配

##### 3.3.1 `max_pool3d_grad.cpp` 新增分支

- 新增 `IS_SIMT=0 && IS_CHANNEL_LAST=1` 的模板分支
- 根据 tiling key 分发到对应的 kernel 类

##### 3.3.2 模板参数组合

- `INDEX_DTYPE`：`TPL_INT32`（固定）
- `IS_CHANNEL_LAST`：1（NDHWC）
- `IS_CHECK_RANGE`：0 / 1
- `USE_INT64_INDEX`：0（固定）

#### 3.4 Binary JSON 与模板注册

##### 3.4.1 `ASCENDC_TPL_SEL` / `ASCENDC_TPL_ARGS_SEL` 扩展

- 在 `max_pool3d_grad_struct.h` 中注册 `IS_CHANNEL_LAST=1` 的模板选择

##### 3.4.2 Binary JSON 配置

- `max_pool3d_grad_binary.json` 中 NDHWC 格式的配置项

### 4. 正向小C（Small Kernel Tiling 内 Gather 路径）

#### 4.1 设计思路

- 小C 场景下 C 维度短（`C * dtypeSize < 64`），单个空间位置的 C 数据不足以填满向量寄存器
- 需要 Gather 跨多个 DHW 位置聚合数据，利用向量寄存器并行处理多个空间位置
- 正向阶段需产出 **argmax（DHW 线性索引）**，写入 `argmaxBuf_` 供反向读取
- 参考两个现有实现：
  - 正向 Gather 框架：`pool_3d_common/op_kernel/arch35/pool_3d_ndhwc_small_kernel.h` — `Pool3dNDHWCSmallKernel`
  - argmax 记录逻辑：`max_pool3d_grad/op_kernel/arch35/max_pool3d_grad_small_kernel_impl_gather.h` — `ProcessW`

#### 4.2 代码结构

```
MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>
│
│  // === 成员 ===
│  TBuf<TPosition::VECCALC> argmaxBuff_;          // 持久化，正反向共享
│  TBuf<TPosition::VECCALC> helpBuf_;
│  TBuf<TPosition::VECCALC> sharedBuf_;           // forward/backward 分时复用
│  GlobalTensor<T> xGm_;
│  GlobalTensor<T> gradGm_;
│  GlobalTensor<T> yGm_;
│  Pool3DGradNDHWCTilingData tilingData_;
│
├── Init(GM_ADDR origX, GM_ADDR origY, GM_ADDR grad, GM_ADDR y,
│        const Pool3DGradNDHWCTilingData& tilingData)
│   tilingData_ = tilingData;
│   xGm_.SetGlobalBuffer((__gm__ T*)origX);
│   yGm_.SetGlobalBuffer((__gm__ T*)y);
│   gradGm_.SetGlobalBuffer((__gm__ T*)grad);
│   argmaxGm_.SetGlobalBuffer((__gm__ INDEX_T*)origY);
│
│   // 1. 持久化 buffer（跨 forward/backward）
│   argmaxBuff_.InitBuffer(tilingData_.base.argmaxBufferSize);
│   helpBuf_.InitBuffer(HELP_BUFFER);
│
│   // 2. 共享可读写 buffer（forward/backward 分时复用，手动分区）
│   int64_t forwardSize = tilingData_.base.inputBufferSize * BUFFER_NUM;
│   bool isPad = tilingData_.base.isPad;
│   if (isPad) {
│       forwardSize += tilingData_.base.inputBufferSize;
│   }
│   int64_t backwardSize = tilingData_.base.gradBufferSize * BUFFER_NUM +
│                          tilingData_.base.outputBufferSize * BUFFER_NUM;
│   int64_t sharedSize = (forwardSize > backwardSize) ? forwardSize : backwardSize;
│   sharedBuf_.InitBuffer(sharedSize);
│
├── Process()
│   // TBuf 手动分区：sharedBuf_ 用于 forward/backward 分时复用
│   __ubuf__ char* sharedBufPtr = (__ubuf__ char*)sharedBuf_.Get<char>().GetPhyAddr();
│   __ubuf__ T* inputAddr = (__ubuf__ T*)sharedBufPtr;
│   __ubuf__ T* gradAddr = (__ubuf__ T*)sharedBufPtr;
│   __ubuf__ T* outputAddr = (__ubuf__ T*)(sharedBufPtr + gradBufferSize * BUFFER_NUM);
│
│   for (loopNum = 0; loopNum < curCoreProcessNum_; ++loopNum) {
│       ScalarCompute(loopNum);
│
│       // --- 正向阶段：sharedBuf_ 用作 input buffer ---
│       ForwardScalarCompute();
│       ForwardCopyIn(inputAddr);
│       Forward(inputAddr);
│
│       // --- 反向阶段：sharedBuf_ 用作 grad + output buffer ---
│       CopyInGrad(gradAddr);
│       Backward(gradAddr, outputAddr);
│       CopyOut(outputAddr);
│   }
│
├── ForwardComputeTile()
│   // 正向核心：加载 orig_x → MaxPool + argmax → 写入 argmaxBuf_
│   //
│   // 1. 初始化 argmax 为 -1
│   argmaxLocal = argmaxBuf_.Get<INDEX_T>();
│   Duplicate(argmaxLocal, INDEX_T(-1), argmaxBufferSize_ / sizeof(INDEX_T));
│   PipeBarrier<PIPE_ALL>();
│
│   // 2. 加载 orig_x 到 UB
│   CopyInForward();
│
│   // 3. 遍历输出空间位置，执行 MaxPool + argmax
│   for (highIdx = 0..highAxisActual):
│       for (dIdx = 0..dArgmaxActual):
│           for (hIdx = 0..hArgmaxActual):
│               ProcessWNDHWC(computeAddr, offset, ...)
│
├── CopyInForward()
│   // NDHWC 数据搬运，参考 pool_3d_ndhwc_small_kernel.h:243-298
│   // 关键：blockLen 和 stride 都含 C 因子
│   LocalTensor<T> xLocal = inputQue_.AllocTensor<T>();
│   DataCopyExtParams extParams = {
│       .blockCount = hInputActual,
│       .blockLen   = wInputActual * C * sizeof(T),           // W×C 连续
│       .srcStride  = (wInput - wInputActual) * C * sizeof(T),
│       .dstStride  = 0
│   };
│   LoopModeParams loopParams = {
│       .loop1Size     = dInputActual,
│       .loop2Size     = highAxisActual,
│       .loop1SrcStride = hInput * wInput * C * sizeof(T),    // 含 C
│       .loop2SrcStride = dInput * hInput * wInput * C * sizeof(T),  // 含 C
│       .loop1DstStride = hInputActual * wInputActualAligned * sizeof(T),
│       .loop2DstStride = dInputActual * hInputActual * wInputActualAligned * sizeof(T)
│   };
│   DataCopyPad(xLocal, xGm_[offset], extParams, padExtParams);
│   inputQue_.EnQue(xLocal);
│
├── ProcessWNDHWC(computeAddr, hOffset, wStrideOffset, hInputActualPad,
│                  indexReg, dKernel, hKernel, wKernel, repeatElem, maxIndexReg)
│   // 正向 kernel 窗口遍历 + Gather + argmax 记录
│   // 参考 NCDHW ProcessW (max_pool3d_grad_small_kernel_impl_gather.h:81-130)
│   // 差异：Gather 索引步长乘 C
│   //
│   DuplicateNegInf(maxReg);
│   Adds(maxIndexReg, indexReg, hOffset);
│
│   for (d = 0..dKernel):
│       for (h = 0..hKernel):
│           for (w = 0..wKernel):
│               // NDHWC 偏移：每个 kernel 位置的实际偏移含 C
│               relIndex = d * hInputActualPad * wStrideOffset * C * dDilation
│                        + h * wStrideOffset * C * hDilation
│                        + w * C * wDilation;
│               Adds(indexWithOffset, indexReg, hOffset + relIndex);
│               DataCopyGather(calcReg, computeAddr, indexWithOffset, gatherMask);
│               Compare<GT>(gtMask, calcReg, maxReg, gatherMask);
│               Compare<NE>(neMask, calcReg, calcReg, gatherMask);  // NaN 处理
│               MaskOr(gtMask, gtMask, neMask);
│               Select(maxIndexReg, indexWithOffset, maxIndexReg, gtMask);
│               Max(maxReg, maxReg, calcReg, gatherMask);
│
│   // maxIndexReg 中存储的是 Gather 索引（UB 内偏移），
│   // 需要 ConvertIndexNDHWC 转换为 DHW 线性索引后写入 argmaxBuf_
│
├── ConvertIndexNDHWC(srcReg, wStrideOffset, hInputActualPad, ...)
│   // 将 Gather 索引转换为 argmax 的 DHW 线性索引
│   // 参考 NCDHW ConvertIndexWithoutPadAlign (impl_gather.h:23-78)
│   // 使用 FastDiv 替代 Reg::Div（参考第一部分 2.1.3）
│   //
│   // Gather 索引 → 线性偏移 → (d, h, w) → d*hInput*wInput + h*wInput + w
│   //
│   // FastDiv 除数：
│   //   magicDhw / shiftDhw → 除数 = wStrideOffset * C * hInputActualPad
│   //   magicW   / shiftW   → 除数 = wStrideOffset * C
│   //
│   // 输出：DHW 线性索引（不含 C），写入 argmaxBuf_
│
├── Gather 索引生成
│   // 参考正向 pool_3d_ndhwc_gather_index_common.h
│   // NDHWC ShapeInfo：C 是最内层维度（stride=1）
│   //
│   ShapeInfo info = {
│       inStride:     {C, wStride*C, hStride*wIn*C, dStride*hIn*wIn*C},
│       gatherSize:   {C, wFactor, hFactor, dFactor, nFactor},
│       gatherStride: {1, sW, sH, sD, 1}
│   };
│   // 四级策略选择（同正向 Pool3dNDHWCSmallKernel）：
│   //   GATHER_SINGLE_ROW  (2D: W×C)
│   //   GATHER_MULTI_ROW   (3D: H×W×C)
│   //   GATHER_MULTI_PLANE (4D: D×H×W×C)
│   //   GATHER_MULTI_BATCH (5D: N×D×H×W×C)
│
└── Padding 处理
    // 参考 pool_3d_ndhwc_small_kernel_pad.h
    // 独立 Pad 变体类：MaxPool3DGradNDHWCSmallKernelPad
    // CopyPad::CopyAndPad<NEG_INF> 填充 D/H/W 维度
    // C 维度不做 padding
```

#### 4.3 与 NCDHW 的差异总结

| 维度 | NCDHW `ProcessW` | NDHWC `ProcessWNDHWC` |
|------|------------------|----------------------|
| Gather 步长 W | `wStride` | `wStride * C` |
| Gather 步长 H | `hStride * wInput` | `hStride * wInput * C` |
| Gather 步长 D | `dStride * hInput * wInput` | `dStride * hInput * wInput * C` |
| kernel 偏移 | `d*h*wStrideOffset + h*wStrideOffset + w` | `(d*h*wStrideOffset + h*wStrideOffset + w) * C` |
| argmax 格式 | DHW 线性索引（相同） | DHW 线性索引（相同） |
| 索引反算 | `ConvertIndexWithoutPadAlign`（Reg::Div） | `ConvertIndexNDHWC`（FastDiv） |
| CopyIn blockLen | `wInputActual * sizeof(T)` | `wInputActual * C * sizeof(T)` |
| CopyIn stride | 不含 C | 含 C |

### 5. 正向大C（Small Kernel Tiling 内 LoadAlign 路径）

#### 5.1 设计思路

- 大C 场景下 C 维度连续内存足够长（`C * dtypeSize >= 64`），不需要 Gather 索引优化
- 按 C 维度分块，每次加载 `repeatElm = V_REG_SIZE / sizeof(T)` 个通道到向量寄存器
- 对每个空间位置 (n, d, h, w)，在 C 分块内做 MaxPool 前向计算并记录 argmax
- 参考两个现有实现：
  - 正向大C 框架：`pool_3d_common/op_kernel/arch35/pool_3d_ndhwc_big_channel.h` — `Pool3dNDHWCBigChannel`
  - MaxPool 计算：`pool_3d_common/op_kernel/arch35/pool_3d_common.h:1393-1435` — `MaxPoolSingleChannel`

**核心新增**：现有 `MaxPoolSingleChannel` 只算 max 不算 argmax，需新增 `MaxPoolSingleChannelWithArgmax`。

#### 5.2 代码结构

```
MaxPool3DGradNDHWCBigChannel<T, INDEX_T>
│
│  // === 成员（与小C 共享 TBuf 手动分区框架） ===
│  TBuf<TPosition::VECCALC> argmaxBuf_;          // 持久化
│  TBuf<TPosition::VECCALC> helpBuf_;
│  TBuf<TPosition::VECCALC> sharedBuf_;          // forward/backward 分时复用
│  GlobalTensor<T> xGm_;
│  GlobalTensor<T> gradGm_;
│  GlobalTensor<T> yGm_;
│  Pool3DGradNDHWCTilingData tilingData_;
│
├── Init(GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y,
│        const Pool3DGradNDHWCTilingData& tilingData)
│   // 与小C Init 完全一致（TBuf 手动分区）
│   xGm_.SetGlobalBuffer(orig_x);
│   gradGm_.SetGlobalBuffer(grads);
│   yGm_.SetGlobalBuffer(y);
│   argmaxBuff_.InitBuffer(argmaxBufferSize_);
│   helpBuf_.InitBuffer(HELP_BUFFER);
│   sharedBuf_.InitBuffer(max(forwardSize, backwardSize));
│
├── Process()
│   // 与小C Process 完全一致（TBuf 手动分区，两阶段流程）
│   __ubuf__ char* sharedBufPtr = ...;
│   for (loopNum):
│       ScalarCompute(loopNum);
│       ForwardScalarCompute();
│       ForwardCopyIn(inputAddr);
│       Forward(inputAddr);
│       CopyInGrad(gradAddr);
│       Backward(gradAddr, outputAddr);
│       CopyOut(outputAddr);
│
├── ForwardComputeTile()
│   // 正向核心：加载 orig_x → MaxPool + argmax → 写入 argmaxBuf_
│   // 参考 pool_3d_ndhwc_big_channel.h:77-148 BaseCompute
│   //
│   // 1. 初始化 argmax 为 -1
│   argmaxLocal = argmaxBuf_.Get<INDEX_T>();
│   Duplicate(argmaxLocal, INDEX_T(-1), argmaxBufferSize_ / sizeof(INDEX_T));
│   PipeBarrier<PIPE_ALL>();
│
│   // 2. C 对齐
│   alignChannels = CeilAlign(C, ubBlockSize / sizeof(T));
│
│   // 3. 加载 orig_x 到 UB（C 对齐加载）
│   CopyInMultiChannels(offset, inputInfo);
│
│   // 4. 四层循环，每个空间位置调用 MaxPoolSingleChannelWithArgmax
│   ComputeSingleChannelsWithArgmax(n, inDeps, inRows, inCols,
│                                    outDeps, outRows, outCols, alignChannels);
│
├── CopyInMultiChannels(offset, inputInfo)
│   // 参考 pool_3d_ndhwc_big_channel.h:150-195
│   // C 对齐加载，blockLen = C * sizeof(T)
│   //
│   LocalTensor<T> xLocal = inputQue_.AllocTensor<T>();
│   DataCopyExtParams extParams = {
│       .blockCount = inCols,
│       .blockLen   = C * sizeof(T),        // C 连续
│       .srcStride  = 0,                     // C 内无间隔
│       .dstStride  = (alignChannels - C) * sizeof(T) / ubBlockSize  // 对齐填充
│   };
│   // LoopMode 按 splitMode 分支：
│   //   SPLIT_COLS:  loop1=inRows, loop2=inDeps
│   //   SPLIT_ROWS:  loop1=inDeps, blockCount=inCols*inRows
│   //   其他:        一次连续加载
│   DataCopyPad(xLocal, xGm_[offset], extParams, padExtParams);
│   inputQue_.EnQue(xLocal);
│
├── ComputeSingleChannelsWithArgmax(n, inDeps, inRows, inCols,
│                                    outDeps, outRows, outCols, alignChannels)
│   // 参考 pool_3d_ndhwc_big_channel.h:197-278 ComputeSingleChannels
│   // 差异：调用 MaxPoolSingleChannelWithArgmax 替代 MaxPoolSingleChannel
│   //
│   LocalTensor<T> xLocal = inputQue_.DeQue<T>();
│   __ubuf__ T* xAddr = xLocal.GetPhyAddr();
│   __ubuf__ INDEX_T* argmaxAddr = argmaxBuf_.Get<INDEX_T>().GetPhyAddr();
│
│   repeatElm = V_REG_SIZE / sizeof(T);
│   cLoop = alignChannels / repeatElm;
│   tailNum = alignChannels - cLoop * repeatElm;
│
│   // stride 计算
│   depStride  = inRows * inCols * alignChannels * dilationD;
│   rowStride = inCols * alignChannels * dilationH;
│   colStride = alignChannels * dilationW;
│
│   for (i = 0..n):
│       for (d = 0..outDeps):
│           for (h = 0..outRows):
│               for (w = 0..outCols):
│                   srcAddr = xAddr + i*batchStride + d*depLoopStride + h*rowLoopStride + w*colLoopStride;
│                   argmaxOffset = i*outDeps*outRows*outCols + d*outRows*outCols + h*outCols + w;
│                   curDHWIndex = (d*strideD)*hInput*wInput + (h*strideH)*wInput + (w*strideW);
│
│                   __VEC_SCOPE__ {
│                       for (m = 0..cLoop):
│                           MaxPoolSingleChannelWithArgmax(
│                               argmaxAddr + argmaxOffset,
│                               srcAddr + m*repeatElm,
│                               kD, kH, kW,
│                               depStride, rowStride, colStride,
│                               repeatElm, curDHWIndex);
│
│                       // tail 处理
│                       MaxPoolSingleChannelWithArgmax(
│                           argmaxAddr + argmaxOffset,
│                           srcAddr + cLoop*repeatElm,
│                           kD, kH, kW,
│                           depStride, rowStride, colStride,
│                           tailNum, curDHWIndex);
│                   }
│
│   inputQue_.FreeTensor(xLocal);
│
├── MaxPoolSingleChannelWithArgmax(argmaxAddr, srcAddr, kD, kH, kW,
│                                   depStride, rowStride, colStride,
│                                   repeatElms, curDHWIndex)
│   // 核心新增函数：MaxPool + argmax 记录
│   // 参考 MaxPoolSingleChannel (pool_3d_common.h:1393-1435)
│   // 差异：增加 argmax 跟踪
│   //
│   RegDstT res;
│   Reg::RegTensor<INDEX_T> argmaxRes;
│   Reg::MaskReg p0 = Reg::UpdateMask<T>(repeatElms);
│
│   // 初始化 max 为 -inf，argmax 为当前位置的 DHW 线性索引
│   Duplicate(res, GetNegInf<T>());
│   Duplicate(argmaxRes, curDHWIndex);
│
│   for (dIdx = 0..kD):
│       for (hIdx = 0..kH):
│           for (wIdx = 0..kW):
│               // 计算 kernel 位置的 DHW 线性索引
│               kernelIndex = (curD + dIdx*dilationD) * hInput * wInput
│                           + (curH + hIdx*dilationH) * wInput
│                           + (curW + wIdx*dilationW);
│               Reg::RegTensor<INDEX_T> curIndexReg;
│               Duplicate(curIndexReg, kernelIndex);
│
│               // 加载数据
│               aReg = CreateAddrReg(dIdx, depStride, hIdx, rowStride, wIdx, colStride);
│               LoadAlign(vd0, srcAddr, aReg);
│
│               // 比较 + 更新 argmax
│               Compare<GT>(gtMask, vd0, res, p0);
│               Compare<NE>(neMask, vd0, vd0, p0);    // NaN 处理
│               MaskOr(gtMask, gtMask, neMask);
│               Select(argmaxRes, curIndexReg, argmaxRes, gtMask);
│               Max(res, vd0, res, p0);
│
│   // 将 argmax 写入 argmaxBuf_
│   StoreAlign(argmaxAddr, argmaxRes, p0);
│
├── argmax 格式
│   DHW 线性索引：d * hInput * wInput + h * wInput + w
│   不含 C（C 维度在反向 scatter 时通过 cIncReg 单独处理）
│   与 NCDHW 的 argmax 格式完全一致
│
└── Padding 处理
    // 独立 Pad 变体类：MaxPool3DGradNDHWCBigChannelPad
    // 参考 pool_3d_ndhwc_big_channel_pad.h
    // CopyPad::CopyAndPad<NEG_INF> 填充 D/H/W 维度
    // C 维度不做 padding
```

#### 5.3 与正向 pool3d BigChannel 的差异

| 维度 | 正向 `Pool3dNDHWCBigChannel` | 反向 `MaxPool3DGradNDHWCBigChannel` |
|------|------------------------------|-------------------------------------|
| 输出 | max 值写入 GM（`maxGm_`） | argmax 写入 UB（`argmaxBuf_`，持久化） |
| 核心函数 | `MaxPoolSingleChannel`（只算 max） | `MaxPoolSingleChannelWithArgmax`（max + argmax） |
| 后续阶段 | 无（正向结束） | 反向 scatter（读 argmaxBuf_ + grads → 写 y） |
| UB 管理 | 普通 TQue/TBuf | TBuf 手动分区（sharedBuf_ 正反向分时复用） |
| GM 输入 | 仅 orig_x | orig_x（正向）+ grads（反向） |
| GM 输出 | max 输出 | y（输入梯度） |

#### 5.4 `MaxPoolSingleChannelWithArgmax` vs `MaxPoolSingleChannel`

```
MaxPoolSingleChannel (现有，pool_3d_common.h:1393-1435)
├── Duplicate(res, -inf)
├── for (d, h, w in kernel):
│   ├── CreateAddrReg(...)
│   ├── LoadAlign(vd0, srcAddr, aReg)
│   └── Max(res, vd0, res)            // 只更新 max
└── StoreAlign(dstAddr, res)          // 写 max 值

MaxPoolSingleChannelWithArgmax (新增)
├── Duplicate(res, -inf)
├── Duplicate(argmaxRes, curDHWIndex)  // 新增：初始化 argmax
├── for (d, h, w in kernel):
│   ├── CreateAddrReg(...)
│   ├── LoadAlign(vd0, srcAddr, aReg)
│   ├── Compare<GT>(gtMask, vd0, res) // 新增：比较
│   ├── Select(argmaxRes, kernelIdx, argmaxRes, gtMask)  // 新增：更新 argmax
│   └── Max(res, vd0, res)
└── StoreAlign(argmaxAddr, argmaxRes)  // 改：写 argmax 而非 max 值
```

新增指令开销：每个 kernel 位置增加 `Compare` + `Select` + `Duplicate`（初始化），约 3 条向量指令。对于小 kernel（如 2×2×2=8 个位置），额外开销约 24 条指令，相对于数据搬运开销可忽略。

### 6. 反向（Backward / Scatter）

#### 6.1 整体流程

反向阶段在正向 `ForwardComputeTile` 完成后执行，argmax 已在 UB 的 `argmaxBuf_` 中（持久化，不经过 GM）。

**Process 流程**（TBuf 手动分区）：

```cpp
// sharedBuf_ 手动分区
__ubuf__ char* sharedBufPtr = (__ubuf__ char*)sharedBuf_.Get<char>().GetPhyAddr();
__ubuf__ T* gradAddr = (__ubuf__ T*)sharedBufPtr;
__ubuf__ T* outputAddr = (__ubuf__ T*)(sharedBufPtr + gradBufferSize * BUFFER_NUM);

for (loopNum) {
    ScalarCompute(loopNum);

    // 正向阶段：sharedBuf_ 用作 input buffer（已完成，argmax 在 argmaxBuff_ 中）
    ForwardScalarCompute();
    ForwardCopyIn(inputAddr);
    Forward(inputAddr);

    // 反向阶段：sharedBuf_ 用作 grad + output buffer
    CopyInGrad(gradAddr);              // 从 GM 加载 grads 到 gradAddr
    Backward(gradAddr, outputAddr);    // 读 argmaxBuff_ + gradAddr → scatter 到 outputAddr
    CopyOut(outputAddr);               // 写出 outputAddr 到 GM
}
```

**Backward**（参考 `max_pool_grad_nchw_big_kernel.h:161-185`）：

```cpp
void Backward(__ubuf__ T* gradAddr, __ubuf__ T* outputAddr)
{
    // 1. 零初始化 output 区域（computeType = float）
    __ubuf__ float* yAddr = (__ubuf__ float*)outputAddr;
    Duplicate(yAddr, 0.0f, calcCount);

    // 2. 从 UB 读取 argmax
    __ubuf__ INDEX_T* argmaxAddr = (__ubuf__ INDEX_T*)argmaxBuff_.Get<INDEX_T>().GetPhyAddr();

    // 3. 核心 scatter 计算
    BackwardCompute(yAddr, gradAddr, argmaxAddr);

    // 4. fp32 → T 类型转换（如果需要）
    if constexpr (!std::is_same<T, float>::value) {
        Cast((__ubuf__ T*)outputAddr, yAddr, RoundMode::CAST_RINT, calcCount);
    }
}
```

#### 6.2 核心 Scatter 模式：Gather-Add-Scatter

所有反向算子（2D/3D、NCHW/NCDHW/NHWC/NDHWC）的 scatter 核心一致，参考 `max_pool_grad_with_argmax_base_common.h:100-108`：

```cpp
template <typename T>
void GradientAcc(__local_mem__ computeType* yAddr, Reg::RegTensor<computeType>& gradReg,
                  Reg::RegTensor<T>& argmaxReg, Reg::MaskReg& pregArgmax)
{
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    DataCopyGather(scatterAccResReg, yAddr, argmaxReg, pregArgmax);   // gather y 当前值
    Add(scatterAccResReg, scatterAccResReg, gradReg, pregArgmax);      // 累加梯度
    DataCopyScatter(yAddr, scatterAccResReg, argmaxReg, pregArgmax);  // scatter 回 y
}
```

**不是**遍历输入元素找匹配，而是：遍历输出位置的 argmax → 转换为 y buffer 内的偏移 → 直接 scatter-add。

#### 6.3 Argmax 格式

正向阶段（`ForwardComputeTile`）产生的 argmax 是 **DHW 线性索引**（与 NCDHW 一致）：

```
argmax[dOut][hOut][wOut] = d * hInput * wInput + h * wInput + w
```

- 不含 C 维度（C 在 scatter 阶段通过 `cIncReg` 单独处理）
- 不含 N 维度（N 是外层循环的 high axis）
- 与 NCDHW Small Kernel 的 `ConvertIndexWithoutPadAlign` 输出格式一致

#### 6.4 索引转换：IndexConvNdhwcFastDiv

**这是 NDHWC 与 NCDHW 的核心差异**。将 argmax（DHW 线性索引）转换为 y buffer 内的偏移。

**NCDHW 版本**（`max_pool3d_grad_small_kernel_scatter.h:118-155`）：

```cpp
// IndexConvNcdhwFastDiv
dTmp = FastDiv(argmax, hwOutput);           // argmax / (hOut * wOut)
rem  = argmax - dTmp * hwOutput;
hTmp = FastDiv(rem, wOutput);               // rem / wOut
wTmp = rem - hTmp * wOutput;
output_offset = dTmp * hwOutputAligned + hTmp * wOutputAligned + wTmp + baseOffset;
```

**NDHWC 版本**（参考 2D `IndexConvNhwc` at `max_pool_grad_with_argmax_nhwc_kernel_common.h:26-81`，扩展到 3D）：

```cpp
// IndexConvNdhwcFastDiv
dTmp = FastDiv(argmax, hwOutput);           // argmax / (hOut * wOut)
rem  = argmax - dTmp * hwOutput;
hTmp = FastDiv(rem, wOutput);               // rem / wOut
wTmp = rem - hTmp * wOutput;

// NDHWC 关键差异：乘 cOutputAligned，加 cInc
output_offset = (dTmp * dhOutputActual + hTmp * wOutputActual + wTmp) * cOutputAligned + cInc + nOffset;
```

**`cInc` 生成**：

```cpp
Reg::Arange(cIncReg, cOffset);   // [cOffset, cOffset+1, ..., cOffset+VRegLen-1]
```

**多空间位置并发时**（`IS_MUL_C == 1`），cInc 需要模运算保证在 `cOutputActual` 范围内：

```cpp
if constexpr (IS_MUL_C == 1) {
    // cInc = cInc % cOutputActual
    Reg::Div(tmpReg, cIncReg, constReg);     // constReg = cOutputActual
    Reg::Mul(tmpReg, tmpReg, constReg);
    Reg::Sub(cIncReg, cIncReg, tmpReg);
}
```

**与 NCDHW 的差异总结**：

| 维度 | NCDHW `IndexConvNcdhwFastDiv` | NDHWC `IndexConvNdhwcFastDiv` |
|------|------------------------------|-------------------------------|
| D/H/W 分解 | FastDiv（相同） | FastDiv（相同） |
| 输出偏移 | `d*hwAligned + h*wAligned + w + baseOffset` | `(d*dhActual + h*wActual + w) * cAligned + cInc + nOffset` |
| C 维度 | 不含（C 是 high axis） | 乘 `cOutputAligned` + `cInc` |
| N 维度 | 含在 `baseOffset` 中 | 通过 `nOffset` 单独加 |
| 多 C 并发 | `IS_MUL_NC` 加 high axis 增量 | `IS_MUL_C` 模运算 cInc |

#### 6.5 BackwardCompute 分发策略

参考 NCDHW `BackwardCompute`（`max_pool_grad_nchw_backward_base.h:256-281`），按 VReg 容量选择并发策略：

```cpp
void BackwardCompute(yAddr, gradAddr, argmaxAddr)
{
    uint32_t wConcurrentCount = wArgmaxActual / curWProBatchSize;
    uint32_t hConcurrentCount = hArgmaxActual / curHProBatchSize;
    uint32_t dConcurrentCount = dArgmaxActual / curDProBatchSize;

    if (wConcurrentCount * 2 * sizeof(int32_t) > V_REG_SIZE) {
        singleLineProcessVF(yAddr, gradAddr, argmaxAddr);
    } else if (wConcurrentCount * hConcurrentCount * 2 * sizeof(int32_t) > V_REG_SIZE) {
        multipleLineHwProcessVF(yAddr, gradAddr, argmaxAddr);
    } else if (wConcurrentCount * hConcurrentCount * dConcurrentCount * 2 * sizeof(int32_t) > V_REG_SIZE) {
        multipleLineDhwProcessVF(yAddr, gradAddr, argmaxAddr);
    } else {
        multipleLineProcessVF2(yAddr, gradAddr, argmaxAddr);
    }
}
```

**四级策略**：

| 策略 | 并发维度 | 外循环 | 索引生成 |
|------|---------|--------|---------|
| `singleLineProcessVF` | W only | high, d, h | `GenInitial1DIndices` |
| `multipleLineHwProcessVF` | W × H | high, d | `GenInitial2DIndicesFast` |
| `multipleLineDhwProcessVF` | W × H × D | high | `GenInitial3DIndicesFast` |
| `multipleLineProcessVF2` | W × H × D × high | 无 | `GenInitial4DIndicesFast` |

NDHWC 下策略选择逻辑与 NCDHW 完全一致，仅索引转换函数不同。

#### 6.6 单批次 Scatter 函数：DoSingleNCNdhwcFastDiv

参考 NCDHW 的 `DoSingleNCNchwFastDiv`（`max_pool3d_grad_small_kernel_scatter.h:193-236`），NDHWC 版本的调用链：

```cpp
void DoSingleNCNdhwcFastDiv(yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad,
                             argmaxMaskCount, magicHWReg, shiftHW, magicWReg, shiftW,
                             dhOutputActual, wOutputActual, cOutputAligned, cOffset, nOffset,
                             cOutputActual, baseOffset, ...)
{
    // 1. 从 UB gather grad 和 argmax
    GetConCurrentInput(argmaxReg, gradReg, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad);

    // 2. NDHWC 索引转换（FastDiv + cOutputAligned + cInc）
    IndexConvNdhwcFastDiv<IS_MUL_C=0>(argmaxReg, magicHWReg, shiftHW, magicWReg, shiftW,
                                       dhOutputActual, wOutputActual, cOutputAligned, cOffset,
                                       nOffset, cOutputActual, baseOffset);

    // 3. D/H/W 边界检查（与 NCDHW 相同）
    if constexpr (IS_CHECK_RANGE == 1) {
        FilterMask3D(pregArgmax, dTmpReg, hTmpReg, wTmpReg, dLowerReg, hLowerReg, wLowerReg,
                     dUpperReg, hUpperReg, wUpperReg);
    }

    // 4. Scatter 累加（与 NCDHW 相同）
    GradientAcc(yAddr, gradReg, argmaxReg, pregArgmax);
}
```

**多空间位置并发版本** `DoMulNCNdhwcFastDiv`：使用 `IS_MUL_C=1`，cInc 带模运算。

#### 6.7 FilterMask3D 适配

NDHWC 下 D/H/W 的边界检查逻辑与 NCDHW **完全一致**（`max_pool3d_grad_small_kernel_scatter.h:172-191`）：

```cpp
void FilterMask3D(preg, dTmpReg, hTmpReg, wTmpReg, dLowerReg, hLowerReg, wLowerReg,
                  dUpperReg, hUpperReg, wUpperReg)
{
    Compare<GE>(hMask, hTmpReg, hLowerReg);     // h >= hLower
    Compare<GE>(wMask, wTmpReg, wLowerReg);     // w >= wLower
    Compare<GE>(dMask, dTmpReg, dLowerReg);     // d >= dLower
    Compare<GT>(hMask, hUpperReg, hTmpReg);     // h < hUpper
    Compare<GT>(wMask, wUpperReg, wTmpReg);     // w < wUpper
    Compare<GT>(dMask, dUpperReg, dTmpReg);     // d < dUpper
    MaskAnd(hMask, hMask, wMask);
    MaskAnd(dMask, dMask, hMask);
    MaskAnd(preg, preg, dMask);
}
```

`IndexConvNdhwcFastDiv` 中 D/H/W 分解后保留 `dTmpReg`/`hTmpReg`/`wTmpReg`，直接传入 `FilterMask3D`，无需额外适配。

#### 6.8 大C vs 小C 反向差异

两者的 scatter 核心（GradientAcc）完全一致，差异仅在 C 维度的处理方式：

| 维度 | 大C 反向 | 小C 反向 |
|------|---------|---------|
| C 处理 | C 分块迭代（外层循环），每块内 `IS_MUL_C=0` | C 整体在 VReg 内，多空间位置并发，`IS_MUL_C=1` |
| `cOutputAligned` | `CeilAlign(cOutputActual, maxDataNumInOneBlock)` | = `cOutputActual`（C 小，无需额外对齐） |
| `cInc` | `Arange(cOffset)`，无模运算 | `Arange(cOffset)` + 模运算（多位置并发时 cInc 需 wrap） |
| 索引生成 | 与 NCDHW 类似的 1D/2D/3D/4D 索引 | 索引步长含 C 因子 |
| 索引转换 | `IndexConvNdhwcFastDiv<IS_MUL_C=0>` | `IndexConvNdhwcFastDiv<IS_MUL_C=1>` |

#### 6.9 CopyIn NDHWC 适配

参考 2D NHWC `CopyIn`（`max_pool_grad_with_argmax_nhwc_kernel_common.h:467-511`），扩展到 3D：

**加载 grads**（从 GM 到 UB）：

```cpp
LoopModeParams loopModeParams;
loopModeParams.loop1Size = dArgmaxActual;
loopModeParams.loop2Size = highAxisActual;
loopModeParams.loop1SrcStride = hArgmax * wArgmax * cOutput * sizeof(T);      // 含 C
loopModeParams.loop2SrcStride = dArgmax * hArgmax * wArgmax * cOutput * sizeof(T);  // 含 C
loopModeParams.loop1DstStride = hArgmaxActual * wArgmaxActual * cOutputAligned * sizeof(T);
loopModeParams.loop2DstStride = dArgmaxActual * hArgmaxActual * wArgmaxActual * cOutputAligned * sizeof(T);

DataCopyExtParams copyParam = {
    .blockCount = hArgmaxActual,
    .blockLen   = wArgmaxActual * cOutputActual * sizeof(T),    // W × C 连续
    .srcStride  = (cOutput - cOutputActual) * sizeof(T),        // C 维度 src padding
    .dstStride  = (cOutputAligned - cOutputActual) * sizeof(T) / BLOCK_SIZE  // C 维度 dst 对齐
};
```

**与 NCDHW CopyIn 的差异**：

| 参数 | NCDHW | NDHWC |
|------|-------|-------|
| `blockLen` | `wArgmaxActual * sizeof(T)` | `wArgmaxActual * cOutputActual * sizeof(T)` |
| `loop1SrcStride` | `hArgmax * wArgmax * sizeof(T)` | `hArgmax * wArgmax * cOutput * sizeof(T)` |
| `loop1DstStride` | `wArgmaxAligned * sizeof(T)` | `wArgmaxActual * cOutputAligned * sizeof(T)` |
| C 对齐 | 无（C 是 high axis） | `cOutputAligned` padding 在 W 行之间 |

#### 6.10 CopyOut NDHWC 适配

参考 2D NHWC `CopyOut`（`max_pool_grad_with_argmax_nhwc_kernel_common.h:513-542`），扩展到 3D：

**GM offset 计算**（NDHWC 布局）：

```cpp
int64_t outputPlaneSize = dOutput * hOutput * wOutput * cOutput;
int64_t ncBase        = highAxisIndex * highAxisInner * outputPlaneSize;
int64_t dBase         = dAxisIndex * dOutputInner * hOutput * wOutput * cOutput;
int64_t hBase         = hAxisIndex * hOutputInner * wOutput * cOutput;
int64_t wBase         = wAxisIndex * wOutputInner * cOutput;
int64_t outputGmOffset = ncBase + dBase + hBase + wBase;
```

**DataCopyPad 参数**：

```cpp
LoopModeParams loopModeParams;
loopModeParams.loop1Size = dOutputActual;
loopModeParams.loop2Size = highAxisActual;
loopModeParams.loop1SrcStride = hOutputActual * wOutputActual * cOutputAligned * sizeof(T);
loopModeParams.loop2SrcStride = dOutputActual * hOutputActual * wOutputActual * cOutputAligned * sizeof(T);
loopModeParams.loop1DstStride = hOutput * wOutput * cOutput * sizeof(T);
loopModeParams.loop2DstStride = outputPlaneSize * sizeof(T);

DataCopyExtParams copyParam = {
    .blockCount = hOutputActual,
    .blockLen   = wOutputActual * cOutputActual * sizeof(T),
    .srcStride  = 0,
    .dstStride  = (cOutput - cOutputActual) * sizeof(T)
};
```

**与 NCDHW CopyOut 的差异**：

| 参数 | NCDHW | NDHWC |
|------|-------|-------|
| GM offset | `ncBase + dBase*hOut*wOut + hBase*wOut + wBase` | `ncBase + dBase*hOut*wOut*C + hBase*wOut*C + wBase*C` |
| `blockLen` | `wOutputActual * sizeof(T)` | `wOutputActual * cOutputActual * sizeof(T)` |
| `loop1DstStride` | `hOutput * wOutput * sizeof(T)` | `hOutput * wOutput * cOutput * sizeof(T)` |

#### 6.11 Padding 处理

- 反向阶段 padding 影响 argmax 索引的有效范围
- `IS_CHECK_RANGE == 1` 时启用 `FilterMask3D`，裁剪越界的 D/H/W 索引
- NDHWC 下 C 维度不做 padding，仅 D/H/W 维度
- 与 NCDHW 的 `FilterMask3D` 完全一致，无需额外适配

### 7. 测试验证

#### 7.1 功能正确性

- NDHWC 各 dtype（float16, bfloat16, float32）× shape × ksize × stride × padding 组合
- 小C (Gather) / 大C (LoadAlign) 两条路径的覆盖

#### 7.2 与 SIMT NDHWC 路径性能对比

- 小 kernel 场景（如 ksize=2×2×2, stride=1）：SIMD 路径预期优于 SIMT
- 大 kernel 场景（如 ksize=5×5×5）：SIMT 路径可能更优

#### 7.3 边界场景

- C=1（极端小C）
- C=128/256/512（大C）
- ksize=1×1×1（最小 kernel）
- 非对齐 shape（D/H/W 不能被 stride 整除）
- padding=SAME/VALID/CALCULATED 三种模式

---

## 第三部分：NCDHW 大小 kernel 统一模板

### 1. 设计目标

当前 NCDHW Small Kernel 路径（`Pool3DGradSmallKernel`）仅支持小 kernel 场景（`kD*kH*kW < 4096`），大 kernel 场景回退到 SIMT 路径。参考 2D `max_pool_grad` 的大小 kernel 统一模板设计，为 NCDHW 实现同一个模板类同时支持小 kernel（Gather 路径）和大 kernel（逐位置路径）。

**核心目标**：

- 同一个 `Pool3DGradSmallKernel` 类同时支持小 kernel 和大 kernel
- UB 统一使用 `sharedBuf_` 手动分区（与 NDHWC 方案一致），forward/backward 分时复用
- 大小 kernel 运行时通过 `isBigKernel_` 分发，共享同一个 tiling key
- 小 kernel 正向采用**别名方案**，最小化现有逻辑改动

**与 2D max_pool_grad 的差异**：

| 维度 | 2D NCHW | 3D NCDHW（本方案） |
|------|---------|-------------------|
| 模板结构 | 独立 `BigKernel` 类 + 独立 `SmallKernel` 类 | 同一个 `Pool3DGradSmallKernel` 类 |
| Buffer 管理 | BufPool alias（forward/backward 共享） | TBuf 手动分区（sharedBuf_） |
| 反向逻辑 | 共享基类 `BackwardBase` | 同一个类的 `Backward()` 方法 |
| 分发方式 | tiling key 区分（不同类） | 运行时 `isBigKernel_` 分发（同一个类） |

### 2. Tiling 层改造

#### 2.1 `Pool3DGradNCDHWSplitInfo` 新增字段

**文件**：`pool_grad_common/op_host/arch35/pool3d_grad_ncdhw_small_kernel_tiling.h`

```cpp
struct Pool3DGradNCDHWSplitInfo {
    // ... 现有字段 ...
    int64_t isBigKernel{0};  // 新增：0=小kernel(Gather), 1=大kernel(逐位置)
};
```

#### 2.2 大小 kernel 判断条件

**文件**：`pool_grad_common/op_host/arch35/pool3d_grad_ncdhw_small_kernel_tiling.cpp`

在 `SearchBestTiling()` 或 `DoOpTiling()` 中判断：

```cpp
static constexpr int64_t KSIZE_THRESHOLD_BIG = 128;  // 与 2D max_pool_grad 一致

int64_t kv = inputData->dKernel * inputData->hKernel * inputData->wKernel;
splitData.isBigKernel = (kv >= KSIZE_THRESHOLD_BIG) ? 1 : 0;
```

**阈值选择依据**：2D `max_pool_grad` 使用 `hKernel * wKernel >= 128` 作为大小 kernel 分界点。3D 场景沿用相同阈值，即 `kD * kH * kW >= 128` 时走大 kernel 路径。

#### 2.3 `DoBufferCalculate()` 分支

**文件**：`max_pool3d_grad/op_host/arch35/max_pool3d_grad_small_kernel_tiling.cpp`（已从基类移至子类）

`DoBufferCalculate()` 和 `IsMeetUBSize()` 已从 `Pool3DGradNCDHWSmallKernelCommonTiling` 基类移至 `MaxPool3DGradNCDHWTilingHelper` 子类。基类通过 `virtual bool IsMeetUBSize() = 0` 桥接搜索逻辑和子类的 buffer 计算。

```cpp
// MaxPool3DGradNCDHWTilingHelper 子类实现
void MaxPool3DGradNCDHWTilingHelper::DoBufferCalculate()
{
    Pool3DGradNCDHWSplitInfo& splitData = GetSplitData();
    Pool3DGradNCDHWBaseInfo& baseData = GetBaseData();
    
    // ... 现有 inputBuf/gradBuf/outputBuf/argmaxBuf 计算逻辑不变 ...
    
    if (isBigKernel) {
        // === 大 kernel buffer 计算 ===
        // inputBuf 只需容纳单个输出位置的 kernel 窗口
        int64_t kernelVolume = inputData->dKernel * inputData->hKernel * inputData->wKernel;
        int64_t kernelBytes = kernelVolume * wInputAligned * baseData.inputBytes;
        int64_t maxInputBytes = baseData.availableUb - splitData.argmaxBufferSize - MERGE_BUF_ALIGN;
        splitData.inputBufferSize = std::min(kernelBytes, maxInputBytes);
        
        // 分时复用公式
        int64_t forwardSize = splitData.inputBufferSize * DOUBLE_BUFFER + MERGE_BUF_ALIGN;
        int64_t backwardSize = splitData.gradBufferSize * DOUBLE_BUFFER + 
                               splitData.outputBufferSize * DOUBLE_BUFFER;
        int64_t sharedSize = std::max(forwardSize, backwardSize);
        splitData.totalBufferSize = splitData.argmaxBufferSize + sharedSize;
    } else {
        // === 小 kernel buffer 计算（改为分时复用公式） ===
        // inputBuf 计算不变（整体加载 input tile）
        int64_t forwardSize = splitData.inputBufferSize * DOUBLE_BUFFER;
        if (baseData.isPad) {
            forwardSize += splitData.inputBufferSize;  // padding 时额外一个 inputBuf
        }
        int64_t backwardSize = splitData.gradBufferSize * DOUBLE_BUFFER + 
                               splitData.outputBufferSize * DOUBLE_BUFFER;
        int64_t sharedSize = std::max(forwardSize, backwardSize);
        splitData.totalBufferSize = splitData.argmaxBufferSize + sharedSize;
    }
}

bool MaxPool3DGradNCDHWTilingHelper::IsMeetUBSize()
{
    DoBufferCalculate();
    Pool3DGradNCDHWSplitInfo& splitData = GetSplitData();
    Pool3DGradNCDHWBaseInfo& baseData = GetBaseData();
    
    if (baseData.inputBytes == FLOAT16_SIZE) {
        return splitData.totalBufferSize <= baseData.availableUb &&
               splitData.gradBufferSize <= MAX_INPUT_ELEMENTS * baseData.inputBytes;
    }
    return splitData.totalBufferSize <= baseData.availableUb;
}
```

**与现有公式的差异**：

| 维度 | 现有公式 | 新公式（小 kernel） | 新公式（大 kernel） |
|------|---------|-------------------|-------------------|
| inputBuf | 整体 input tile | 不变 | 单个 kernel 窗口 |
| totalBuf | `(input+grad+output+argmax) × 2` | `argmax + max(input×2, grad×2+output×2)` | `argmax + max(input×2+merge, grad×2+output×2)` |
| padding | `+ inputBuf` | `forwardSize += inputBuf` | 无（大 kernel 逐位置处理） |

#### 2.4 `IsCapable()` 改造

**文件**：`max_pool3d_grad/op_host/arch35/max_pool3d_grad_small_kernel_tiling.cpp`

```cpp
bool MaxPool3DGradNCDHWSmallKernelTiling::IsCapable()
{
    // ... 现有校验不变（format、dilation、int32） ...
    
    // 删除 ksizeCheck（原 kv < 4096 限制），大小 kernel 都接受
    // int64_t kv = inputData.dKernel * inputData.hKernel * inputData.wKernel;
    // bool ksizeCheck = kv < KSIZE_THRESHOLD;  // 删除
    
    // UB 校验：根据 isBigKernel 使用对应的 buffer 公式
    base->GetSplitData().isBigKernel = (kv >= KSIZE_THRESHOLD_BIG) ? 1 : 0;
    base->DoBufferCalculate();
    
    return base->GetSplitData().totalBufferSize <= base->GetBaseData().availableUb;
}
```

#### 2.5 `GetTilingKey()` 不变

大小 kernel 共用同一个 tiling key（由 `isCheckRange` 区分），运行时通过 `isBigKernel_` 分发。

#### 2.6 `SetTilingData()` 新增写入

**文件**：`pool_grad_common/op_host/arch35/pool3d_grad_ncdhw_small_kernel_tiling.cpp`

```cpp
void Pool3DGradNCDHWSmallKernelCommonTiling::SetTilingData(gert::TilingContext* context)
{
    // ... 现有字段写入不变 ...
    tilingData->isBigKernel = splitData.isBigKernel;  // 新增
}
```

**`Pool3DGradNCDHWTilingData` 结构体新增字段**：

```cpp
struct Pool3DGradNCDHWTilingData {
    // ... 现有字段 ...
    int64_t isBigKernel = 0;  // 新增
};
```

### 3. Kernel 层改造

#### 3.1 成员变量变更

**文件**：`max_pool3d_grad/op_kernel/arch35/max_pool3d_grad_small_kernel.h`

| 删除 | 新增 |
|------|------|
| `TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_` | `TBuf<TPosition::VECCALC> sharedBuf_` |
| `TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_` | `bool isBigKernel_ = false` |
| `TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_` | `int64_t maxCount_ = 0` |
| `TBuf<TPosition::VECCALC> inputCalcBuff_` | |

保留：`argmaxBuff_`、`helpBuf_`、`pipe_`、所有 tiling 参数成员

#### 3.2 Init() 改造

```cpp
__aicore__ inline void Init(GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y)
{
    ParseTilingData(tilingData_);  // 不变
    blockIdx_ = GetBlockIdx();
    // ... 现有校验和 GlobalTensor 设置不变 ...
    
    // 持久化 buffer（跨 forward/backward）
    pipe_.InitBuffer(argmaxBuff_, argmaxBufferSize_);
    pipe_.InitBuffer(helpBuf_, HELP_BUFFER);
    
    // sharedBuf_ 分时复用
    int64_t forwardSize = inputBufferSize_ * BUFFER_NUM;
    if (IS_PAD) {
        forwardSize += inputBufferSize_;
    }
    int64_t backwardSize = gradBufferSize_ * BUFFER_NUM + outputBufferSize_ * BUFFER_NUM;
    int64_t sharedSize = (forwardSize > backwardSize) ? forwardSize : backwardSize;
    pipe_.InitBuffer(sharedBuf_, sharedSize);
    
    // 大 kernel 专属变量
    isBigKernel_ = tilingData_.isBigKernel;
    if (isBigKernel_) {
        maxCount_ = inputBufferSize_ / sizeof(TYPE_ORIG_X);
    }
}
```

#### 3.3 Process() 改造（别名方案）

```cpp
__aicore__ inline void Process()
{
    if (blockIdx_ >= usedCoreNum_) return;
    
    __ubuf__ char* sharedPtr = (__ubuf__ char*)sharedBuf_.Get<char>().GetPhyAddr();
    __ubuf__ TYPE_ARGMAX* argmaxAddr = (__ubuf__ TYPE_ARGMAX*)argmaxBuff_.Get<TYPE_ARGMAX>().GetPhyAddr();
    
    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; loopNum++) {
        ScalarCompute(loopNum);  // 完全不变
        
        if (hArgmaxActual_ <= 0 || wArgmaxActual_ <= 0 || dArgmaxActual_ <= 0) {
            ProcessNoArgmaxBlock_SharedBuf(sharedPtr);
            continue;
        }
        
        // === 正向阶段 ===
        if (isBigKernel_) {
            // 大 kernel 正向：逐位置 MaxPool + argmax
            ForwardBigKernel((__ubuf__ TYPE_ORIG_X*)sharedPtr, argmaxAddr);
        } else {
            // 小 kernel 正向：整体加载 + Gather（别名方案）
            __ubuf__ TYPE_ORIG_X* inputAddr = (__ubuf__ TYPE_ORIG_X*)sharedPtr;
            __ubuf__ TYPE_ORIG_X* calcAddr = nullptr;
            if (IS_PAD) {
                calcAddr = (__ubuf__ TYPE_ORIG_X*)(sharedPtr + inputBufferSize_ * BUFFER_NUM);
            }
            CopyInInput_SharedBuf(inputAddr);
            ForwardSmallKernel(inputAddr, calcAddr, argmaxAddr);
        }
        
        // === 反向阶段（大小 kernel 共享） ===
        __ubuf__ TYPE_ORIG_X* gradAddr = (__ubuf__ TYPE_ORIG_X*)sharedPtr;
        __ubuf__ TYPE_ORIG_X* outputAddr = (__ubuf__ TYPE_ORIG_X*)(sharedPtr + gradBufferSize_ * BUFFER_NUM);
        
        CopyInGrad_SharedBuf(gradAddr);
        Backward_SharedBuf(gradAddr, outputAddr, argmaxAddr);
        CopyOut_SharedBuf(outputAddr);
    }
}
```

#### 3.4 小 kernel 正向改造（别名方案，改动最小化）

**核心思路**：保留现有方法签名和内部逻辑，仅将 TQue 操作替换为 sharedBuf_ 指针操作。

**`CopyInInput_SharedBuf(inputAddr)`**：从原 `CopyIn()` 提取 input 加载部分

```cpp
__aicore__ inline void CopyInInput_SharedBuf(__ubuf__ TYPE_ORIG_X* inputAddr)
{
    // 原 CopyIn() 中 inputQue_.AllocTensor() 改为直接使用 inputAddr
    // DataCopyPad 参数完全不变
    // 删除 inputQue_.EnQue()
    
    int64_t xGmOffset = highInputOffset_ + forwarddInputOffset_ + forwardhInputOffset_ + forwardwInputOffset_;
    LoopModeParams loopModeParams;
    // ... 现有 loopModeParams 设置不变 ...
    DataCopyExtParams copyParams;
    // ... 现有 copyParams 设置不变 ...
    
    DataCopyPad(inputAddr, xGm_[xGmOffset], copyParams, loopModeParams);
}
```

**`ForwardSmallKernel(inputAddr, calcAddr, argmaxAddr)`**：从原 `Compute()` 提取 gather 部分

```cpp
__aicore__ inline void ForwardSmallKernel(__ubuf__ TYPE_ORIG_X* inputAddr,
                                          __ubuf__ TYPE_ORIG_X* calcAddr,
                                          __ubuf__ TYPE_ARGMAX* argmaxAddr)
{
    __ubuf__ TYPE_ORIG_X* computeAddr = inputAddr;
    
    // padding 处理：calcAddr 替代 inputCalcBuff_
    if (IS_PAD) {
        DupAndCopyToCalcBuffer(calcAddr, inputAddr);  // 现有逻辑不变
        computeAddr = calcAddr;
    }
    
    // 零初始化 argmax
    Duplicate(argmaxAddr, TYPE_ARGMAX(0), argmaxBufferSize_ / sizeof(TYPE_ARGMAX));
    
    // 四级 Gather 策略选择（现有逻辑不变）
    if (wOutputActual_ * RATIO > vlT2_) {
        SingleRowGather(computeAddr, argmaxAddr);
    } else if (hOutputActual_ * wOutputActual_ * RATIO > vlT2_) {
        MultiRowGather(computeAddr, argmaxAddr);
    } else if (dOutputActual_ * hOutputActual_ * wOutputActual_ * RATIO > vlT2_) {
        MultiDepGather(computeAddr, argmaxAddr);
    } else {
        MultiNcGather(computeAddr, argmaxAddr);
    }
}
```

**完全不变的现有逻辑**：
- `ScalarCompute()` — 所有索引计算
- `ParseTilingData()` — tiling 数据解析
- `SingleRowGather()` / `MultiRowGather()` / `MultiDepGather()` / `MultiNcGather()` — 四级 Gather 策略
- `ProcessW()` — 核心 Gather + Max + argmax 记录
- `ConvertIndexWithoutPadAlign()` / `ConvertIndexWithoutPadAlignNc()` — 索引反算
- `DupAndCopyToCalcBuffer()` / `CopyToCalcBuffer()` — padding 处理
- `PStart()` / `PEnd()` — 输入范围计算

#### 3.5 反向改造（大小 kernel 共享）

**`CopyInGrad_SharedBuf(gradAddr)`**：从原 `CopyIn()` 提取 grad 加载部分

```cpp
__aicore__ inline void CopyInGrad_SharedBuf(__ubuf__ TYPE_ORIG_X* gradAddr)
{
    // 原 CopyIn() 中 gradQue_.AllocTensor() 改为直接使用 gradAddr
    // DataCopyPad 参数完全不变
    
    int64_t argmaxGmOffset = highAxisArgmaxOffset_ + dAxisArgmaxOffset_ + 
                             hAxisArgmaxOffset_ + wAxisArgmaxOffset_;
    LoopModeParams loopModeParams;
    // ... 现有 loopModeParams 设置不变 ...
    DataCopyExtParams copyParams;
    // ... 现有 copyParams 设置不变 ...
    
    DataCopyPad(gradAddr, gradGm_[argmaxGmOffset], copyParams, loopModeParams);
}
```

**`Backward_SharedBuf(gradAddr, outputAddr, argmaxAddr)`**：从原 `Compute()` 提取 scatter 部分

```cpp
__aicore__ inline void Backward_SharedBuf(__ubuf__ TYPE_ORIG_X* gradAddr,
                                          __ubuf__ TYPE_ORIG_X* outputAddr,
                                          __ubuf__ TYPE_ARGMAX* argmaxAddr)
{
    // 零初始化 output（原 outputQue_.AllocTensor() + Duplicate）
    uint32_t calCount = outputBufferSize_ / sizeof(computeType);
    __ubuf__ computeType* yAddr = (__ubuf__ computeType*)outputAddr;
    Duplicate(yAddr, computeType(0), calCount);
    
    // 四级 Scatter 策略选择（现有逻辑不变）
    uint32_t wConcurrentCount = wArgmaxActual_ / curWProBatchSize_;
    uint32_t hConcurrentCount = hArgmaxActual_ / curHProBatchSize_;
    uint32_t dConcurrentCount = dArgmaxActual_ / curDProBatchSize_;
    
    if (wConcurrentCount * DOUBLE * sizeof(TYPE_ARGMAX) > V_REG_SIZE) {
        singleLineProcessVF(yAddr, gradAddr, argmaxAddr);
    } else if (wConcurrentCount * hConcurrentCount * DOUBLE * sizeof(TYPE_ARGMAX) > V_REG_SIZE) {
        __ubuf__ uint32_t* helpAddr = (__ubuf__ uint32_t*)helpBuf_.Get<uint32_t>().GetPhyAddr();
        multipleLineHwProcessVF(yAddr, gradAddr, argmaxAddr, helpAddr);
    } else if (wConcurrentCount * hConcurrentCount * dConcurrentCount * DOUBLE * sizeof(TYPE_ARGMAX) > V_REG_SIZE) {
        multipleLineDhwProcessVF(yAddr, gradAddr, argmaxAddr);
    } else {
        multipleLineProcessVF2(yAddr, gradAddr, argmaxAddr);
    }
    
    // fp32 → TYPE_ORIG_X 类型转换（现有逻辑不变）
    if constexpr (!std::is_same<TYPE_ORIG_X, float>::value) {
        Cast((__ubuf__ TYPE_ORIG_X*)outputAddr, yAddr, RoundMode::CAST_RINT, calCount);
    }
}
```

**`CopyOut_SharedBuf(outputAddr)`**：

```cpp
__aicore__ inline void CopyOut_SharedBuf(__ubuf__ TYPE_ORIG_X* outputAddr)
{
    // 原 CopyOut() 中 outputQue_.DeQue() 改为直接使用 outputAddr
    // DataCopyPad 参数完全不变
    
    int64_t outputGmOffset = /* ... 现有计算不变 ... */;
    LoopModeParams loopModeParams;
    // ... 现有 loopModeParams 设置不变 ...
    DataCopyExtParams copyParams;
    // ... 现有 copyParams 设置不变 ...
    
    DataCopyPad(yGm_[outputGmOffset], outputAddr, copyParams, loopModeParams);
}
```

**完全不变的现有逻辑**：
- `singleLineProcessVF()` / `multipleLineHwProcessVF()` / `multipleLineDhwProcessVF()` / `multipleLineProcessVF2()` — 四级 Scatter 策略
- `DoSingleNCNchwFastDiv()` / `DoMulNCNcdhwFastDiv()` — 核心 Scatter + GradientAcc
- `IndexConvNcdhwFastDiv()` — 索引转换
- `FilterMask3D()` — 边界检查
- 所有 `GenInitial*Indices*()` / `Gen*IndexOne*()` — 索引生成

### 4. 大 kernel 正向实现

#### 4.1 整体流程

**新文件**：`max_pool3d_grad/op_kernel/arch35/max_pool3d_grad_ncdhw_impl_big_kernel.h`

```cpp
__aicore__ inline void ForwardBigKernel(__ubuf__ TYPE_ORIG_X* inputAddr,
                                        __ubuf__ TYPE_ARGMAX* argmaxAddr)
{
    // 1. 初始化 argmax 为 -1
    Duplicate(argmaxAddr, TYPE_ARGMAX(-1), argmaxBufferSize_ / sizeof(TYPE_ARGMAX));
    PipeBarrier<PIPE_ALL>();
    
    // 2. 遍历每个输出位置
    const int64_t tileDHW = dArgmaxActual_ * hArgmaxActual_ * wArgmaxActual_;
    const int64_t tileHW = hArgmaxActual_ * wArgmaxActual_;
    
    for (int64_t highIdx = 0; highIdx < highAxisActual_; ++highIdx) {
        for (int64_t dIdx = 0; dIdx < dArgmaxActual_; ++dIdx) {
            for (int64_t hIdx = 0; hIdx < hArgmaxActual_; ++hIdx) {
                for (int64_t wIdx = 0; wIdx < wArgmaxActual_; ++wIdx) {
                    // 3. 计算有效 kernel 窗口
                    int64_t curKD = 0, curKH = 0, curKW = 0;
                    int64_t curInOffset = 0, curOriginIndex = 0;
                    CalcKernelSize(highIdx, dIdx, hIdx, wIdx,
                                   curKD, curKH, curKW, curInOffset, curOriginIndex);
                    
                    if (curKD <= 0 || curKH <= 0 || curKW <= 0) continue;
                    
                    // 4. argmax 写入位置
                    int64_t bufferOffset = highIdx * tileDHW + dIdx * tileHW + 
                                           hIdx * wArgmaxActual_ + wIdx;
                    
                    // 5. 分发到 NoSplit 或 Split 路径
                    int64_t windowSize = curKD * curKH * curKW;
                    if (windowSize <= maxCount_) {
                        NoSplitKernelProcess(curKD, curKH, curKW, curInOffset,
                                             curOriginIndex, bufferOffset, inputAddr);
                    } else {
                        SplitKernelProcess(curKD, curKH, curKW, curInOffset,
                                           curOriginIndex, bufferOffset, inputAddr);
                    }
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }
}
```

#### 4.2 CalcKernelSize()

**核心逻辑**：对每个输出位置，根据 stride/pad 计算其对应的输入窗口范围，裁剪到输入边界。

```cpp
__aicore__ inline void CalcKernelSize(int64_t highIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx,
                                       int64_t& curKD, int64_t& curKH, int64_t& curKW,
                                       int64_t& curInOffset, int64_t& curOriginIndex)
{
    // NC 偏移
    int64_t ncOffset = highAxisIndex_ * highAxisInner_ + highIdx;
    
    // 绝对输出位置
    int64_t do_ = dArgmaxActualStart_ + dIdx;
    int64_t ho = hArgmaxActualStart_ + hIdx;
    int64_t wo = wArgmaxActualStart_ + wIdx;
    
    // 输入空间起始位置
    int64_t curOriginD = do_ * strideD_ - padD_;
    int64_t curOriginH = ho * strideH_ - padH_;
    int64_t curOriginW = wo * strideW_ - padW_;
    
    // 初始 kernel 大小
    curKD = kernelD_;
    curKH = kernelH_;
    curKW = kernelW_;
    
    // D 维度裁剪
    if (curOriginD < 0) {
        curKD += curOriginD;
        curOriginD = 0;
    }
    if (curOriginD + curKD > dOutput_) {
        curKD = dOutput_ - curOriginD;
    }
    
    // H 维度裁剪
    if (curOriginH < 0) {
        curKH += curOriginH;
        curOriginH = 0;
    }
    if (curOriginH + curKH > hOutput_) {
        curKH = hOutput_ - curOriginH;
    }
    
    // W 维度裁剪
    if (curOriginW < 0) {
        curKW += curOriginW;
        curOriginW = 0;
    }
    if (curOriginW + curKW > wOutput_) {
        curKW = wOutput_ - curOriginW;
    }
    
    // 3D 线性索引（输入空间）
    curOriginIndex = curOriginD * hOutput_ * wOutput_ + curOriginH * wOutput_ + curOriginW;
    
    // GM 偏移
    int64_t inDHW = dOutput_ * hOutput_ * wOutput_;
    curInOffset = ncOffset * inDHW + curOriginIndex;
}
```

#### 4.3 NoSplitKernelProcess()

**场景**：整个 kernel 窗口可以一次性加载到 inputAddr。

```cpp
__aicore__ inline void NoSplitKernelProcess(int64_t curKD, int64_t curKH, int64_t curKW,
                                             int64_t curInOffset, int64_t curOriginIndex,
                                             int64_t bufferOffset, __ubuf__ TYPE_ORIG_X* inputAddr)
{
    // 加载 3D kernel 窗口到 inputAddr
    CopyInMultiRows_3D(curInOffset, curKD, curKH, curKW, inputAddr);
    
    // 计算 Max + argmax
    ComputeSingleArgmax<false, false>(curKD * curKH * curKW, curKW, curOriginIndex, 
                                       bufferOffset, inputAddr);
}
```

**`CopyInMultiRows_3D()`**：3D DataCopyPad 加载

```cpp
__aicore__ inline void CopyInMultiRows_3D(int64_t offset, int64_t curKD, int64_t curKH, int64_t curKW,
                                           __ubuf__ TYPE_ORIG_X* inputAddr)
{
    // DataCopyPad 参数：
    //   blockCount = curKH
    //   blockLen = curKW * sizeof(TYPE_ORIG_X)
    //   srcStride = (wOutput_ - curKW) * sizeof(TYPE_ORIG_X)
    // LoopMode 参数：
    //   loop1Size = curKD
    //   loop1SrcStride = hOutput_ * wOutput_ * sizeof(TYPE_ORIG_X)
    
    DataCopyExtParams copyParams = {
        static_cast<uint16_t>(curKH),
        static_cast<uint32_t>(curKW * sizeof(TYPE_ORIG_X)),
        static_cast<uint32_t>((wOutput_ - curKW) * sizeof(TYPE_ORIG_X)),
        0, 0
    };
    LoopModeParams loopParams;
    loopParams.loop1Size = curKD;
    loopParams.loop1SrcStride = hOutput_ * wOutput_ * sizeof(TYPE_ORIG_X);
    // ... loop2Size, loop2SrcStride 根据实际场景设置 ...
    
    DataCopyPad(inputAddr, xGm_[offset], copyParams, loopParams);
}
```

#### 4.4 SplitKernelProcess()

**场景**：kernel 窗口过大，需要分块加载。分块优先级：D → H → W。

```cpp
__aicore__ inline void SplitKernelProcess(int64_t curKD, int64_t curKH, int64_t curKW,
                                           int64_t curInOffset, int64_t curOriginIndex,
                                           int64_t bufferOffset, __ubuf__ TYPE_ORIG_X* inputAddr)
{
    // 初始化 merge buffer（maxValBuf_）
    InitMergeBuffer(bufferOffset, curOriginIndex);
    
    if (curKW <= 0 || curKH <= 0 || curKD <= 0 || maxCount_ <= 0) return;
    
    if (curKH * curKW <= maxCount_) {
        // === CASE A: 沿 D 分块 ===
        int64_t dFactor = maxCount_ / (curKH * curKW);
        int64_t dLoops = (curKD + dFactor - 1) / dFactor;
        int64_t dTail = curKD - (dLoops - 1) * dFactor;
        
        int64_t inputOffset = curInOffset;
        int64_t kernelOffset = curOriginIndex;
        for (int64_t dLoop = 0; dLoop < dLoops; ++dLoop) {
            int64_t curDFactor = (dLoop == dLoops - 1) ? dTail : dFactor;
            CopyInMultiRows_3D(inputOffset, curDFactor, curKH, curKW, inputAddr);
            ComputeSingleArgmax<true, false>(curDFactor * curKH * curKW, curKW, 
                                              kernelOffset, bufferOffset, inputAddr);
            inputOffset += curDFactor * hOutput_ * wOutput_;
            kernelOffset += curDFactor * hOutput_ * wOutput_;
        }
    } else if (curKW <= maxCount_) {
        // === CASE B: 沿 H 分块 ===
        int64_t hFactor = maxCount_ / curKW;
        int64_t hLoops = (curKH + hFactor - 1) / hFactor;
        int64_t hTail = curKH - (hLoops - 1) * hFactor;
        
        for (int64_t dLoop = 0; dLoop < curKD; ++dLoop) {
            int64_t inputOffset = curInOffset + dLoop * hOutput_ * wOutput_;
            int64_t kernelOffset = curOriginIndex + dLoop * hOutput_ * wOutput_;
            for (int64_t hLoop = 0; hLoop < hLoops; ++hLoop) {
                int64_t curHFactor = (hLoop == hLoops - 1) ? hTail : hFactor;
                CopyInMultiRows_3D(inputOffset, 1, curHFactor, curKW, inputAddr);
                ComputeSingleArgmax<true, false>(curHFactor * curKW, curKW, 
                                                  kernelOffset, bufferOffset, inputAddr);
                inputOffset += curHFactor * wOutput_;
                kernelOffset += curHFactor * wOutput_;
            }
        }
    } else {
        // === CASE C: 沿 W 分块（逐行加载） ===
        int64_t wFactor = maxCount_;
        int64_t wLoops = (curKW + wFactor - 1) / wFactor;
        int64_t wTail = curKW - (wLoops - 1) * wFactor;
        
        for (int64_t dLoop = 0; dLoop < curKD; ++dLoop) {
            for (int64_t hLoop = 0; hLoop < curKH; ++hLoop) {
                int64_t inputOffset = curInOffset + dLoop * hOutput_ * wOutput_ + hLoop * wOutput_;
                int64_t kernelOffset = curOriginIndex + dLoop * hOutput_ * wOutput_ + hLoop * wOutput_;
                for (int64_t wLoop = 0; wLoop < wLoops; ++wLoop) {
                    int64_t curWFactor = (wLoop == wLoops - 1) ? wTail : wFactor;
                    CopyInSingleRow(inputOffset, curWFactor, inputAddr);
                    ComputeSingleArgmax<true, true>(curWFactor, curKW, 
                                                     kernelOffset, bufferOffset, inputAddr);
                    inputOffset += curWFactor;
                    kernelOffset += curWFactor;
                }
            }
        }
    }
}
```

#### 4.5 ComputeSingleArgmax\<MERGE, SPLITKW\>()

**核心逻辑**：向量化 Max + argmax 跟踪，参考 2D `max_pool_grad_nchw_big_kernel.h:328-416`。

```cpp
template <bool MERGE, bool SPLITKW>
__aicore__ inline void ComputeSingleArgmax(int64_t dataCount, int64_t curKW,
                                            int64_t curOriginIndex, int64_t bufferOffset,
                                            __ubuf__ TYPE_ORIG_X* inputAddr)
{
    __ubuf__ TYPE_ORIG_X* xLocalAddr = inputAddr;
    __ubuf__ TYPE_ARGMAX* argmaxLocalAddr = (__ubuf__ TYPE_ARGMAX*)argmaxBuff_.Get<TYPE_ARGMAX>().GetPhyAddr();
    __ubuf__ float* maxValAddr = (__ubuf__ float*)maxValBuf_.Get<float>().GetPhyAddr();
    
    const float negInf = AscendC::NumericLimits<float>::NegativeInfinity();
    constexpr uint32_t repeatElm = V_REG_SIZE / sizeof(float);
    const uint16_t repeatTimes = (dataCount + repeatElm - 1) / repeatElm;
    uint32_t num = repeatTimes * repeatElm;
    const uint32_t padNum = num - dataCount;
    constexpr int32_t padIndex = -1;
    
    __VEC_SCOPE__
    {
        // 1. 填充尾部为 -inf
        DuplicateNegInf<TYPE_ORIG_X>(xLocalAddr, padNum, dataCount);
        
        Reg::RegTensor<float> res;        // 当前最大值
        Reg::RegTensor<int32_t> resIndex; // 当前最大值索引
        Reg::RegTensor<int32_t> index;    // 顺序索引 [0, 1, 2, ...]
        Reg::RegTensor<float> vd0;       // 加载的数据
        
        Reg::MaskReg nanMaskReg, cmpMaskReg;
        Reg::MaskReg maskAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        
        Reg::Duplicate(resIndex, padIndex);
        Reg::Duplicate(res, negInf);
        Reg::Arange(index, 0);
        
        // 2. VReg 分块循环
        for (uint16_t i = 0; i < repeatTimes; ++i) {
            uint32_t maskNum = num;
            Reg::MaskReg p0 = Reg::UpdateMask<float>(maskNum);
            Reg::AddrReg offset = Reg::CreateAddrReg<TYPE_ORIG_X>(i, repeatElm);
            LoadOneTensor<TYPE_ORIG_X>(xLocalAddr, vd0, p0, offset);
            
            // NaN 感知比较
            Reg::Compare<float, CMPMODE::NE>(nanMaskReg, vd0, vd0, maskAll);
            Reg::Compare<float, CMPMODE::GT>(cmpMaskReg, vd0, res, maskAll);
            Reg::MaskXor(cmpMaskReg, cmpMaskReg, nanMaskReg, maskAll);
            Reg::Select(res, vd0, res, cmpMaskReg);
            Reg::Select(resIndex, index, resIndex, cmpMaskReg);
            Reg::Adds(index, index, repeatElm, maskAll);
        }
        
        // 3. Reduce 找到全局最大
        ReduceMaxWithIndex<float>(res, index, res, resIndex, padIndex);
        
        // 4. 3D 索引反算
        Reg::MaskReg pregOne = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
        Reg::RegTensor<int32_t> realResIndex;
        CalcRealIndex_3D<int32_t, SPLITKW>(realResIndex, index, curKW, hOutput_, wOutput_, curOriginIndex);
        
        // 5. MERGE：与前一轮结果比较
        if constexpr (MERGE) {
            Reg::RegTensor<int32_t> lastResIndex;
            LoadOneElement<int32_t, int32_t>(argmaxLocalAddr, lastResIndex, pregOne, bufferOffset);
            Reg::RegTensor<float> lastRes;
            LoadOneElement<float, float>(maxValAddr, lastRes, pregOne, 0);
            
            Reg::MaskReg curNanMaskReg, selReg;
            Reg::Compare<float, CMPMODE::NE>(curNanMaskReg, res, res, maskAll);
            Reg::Compare<float, CMPMODE::GT>(selReg, res, lastRes, maskAll);
            Reg::MaskXor(selReg, selReg, curNanMaskReg, maskAll);
            Reg::Select(res, res, lastRes, selReg);
            Reg::Select(realResIndex, realResIndex, lastResIndex, selReg);
            Reg::LocalMemBar<Reg::MemType::VEC_LOAD, Reg::MemType::VEC_STORE>();
        }
        
        // 6. 写入 argmax
        StoreOneElement<int32_t, int32_t>(argmaxLocalAddr, realResIndex, pregOne, bufferOffset);
        if constexpr (MERGE) {
            StoreOneElement<float, float>(maxValAddr, res, pregOne, 0);
        }
    }
    
    PipeBarrier<PIPE_ALL>();
}
```

#### 4.6 CalcRealIndex_3D()

**3D 索引反算**：将 flat index 转换为 3D 空间索引。

```cpp
template <typename T, bool SPLITKW>
__aicore__ inline void CalcRealIndex_3D(Reg::RegTensor<T>& resIndex, 
                                         Reg::RegTensor<int32_t>& index,
                                         int64_t curKW, int64_t inputH, int64_t inputW,
                                         int64_t offset)
{
    Reg::RegTensor<T> indexCast;
    Reg::Cast<T>(indexCast, index);
    
    Reg::MaskReg pregOneIndex = Reg::CreateMask<T, Reg::MaskPattern::VL1>();
    
    if constexpr (SPLITKW) {
        // 简单偏移：resIndex = index + offset
        Reg::Adds(resIndex, indexCast, static_cast<T>(offset), pregOneIndex);
    } else {
        // 3D 分解：depth = index / (curKH * curKW), row = ..., col = ...
        // resIndex = depth * (inputH * inputW) + row * inputW + col + offset
        
        int64_t curKHW = curKH * curKW;  // 需要作为参数传入或在调用时计算
        Reg::RegTensor<T> v0, v1, v2;
        Reg::RegTensor<T> hwLen, wLen;
        Reg::Duplicate(hwLen, static_cast<T>(curKHW));
        Reg::Duplicate(wLen, static_cast<T>(curKW));
        
        // depth = index / curKHW
        Reg::Div(v0, indexCast, hwLen, pregOneIndex);
        // row = (index % curKHW) / curKW
        Reg::Mul(v1, v0, hwLen, pregOneIndex);
        Reg::Sub(v1, indexCast, v1, pregOneIndex);  // index % curKHW
        Reg::Div(v2, v1, wLen, pregOneIndex);
        // col = index % curKW
        Reg::Mul(v1, v2, wLen, pregOneIndex);
        Reg::Sub(v1, v1, v1, pregOneIndex);  // index % curKW
        
        // resIndex = depth * (inputH * inputW) + row * inputW + col + offset
        Reg::Muls(resIndex, v0, static_cast<T>(inputH * inputW), pregOneIndex);
        Reg::Adds(resIndex, resIndex, static_cast<T>(offset), pregOneIndex);
        Reg::Muls(v2, v2, static_cast<T>(inputW), pregOneIndex);
        Reg::Add(resIndex, resIndex, v2, pregOneIndex);
        Reg::Add(resIndex, resIndex, v1, pregOneIndex);
    }
}
```

#### 4.7 InitMergeBuffer()

**初始化 merge buffer**：用于 SplitKernelProcess 中跨块比较。

```cpp
__aicore__ inline void InitMergeBuffer(int64_t bufferOffset, int64_t curOriginIndex)
{
    __ubuf__ TYPE_ARGMAX* argmaxAddr = (__ubuf__ TYPE_ARGMAX*)argmaxBuff_.Get<TYPE_ARGMAX>().GetPhyAddr();
    __ubuf__ float* maxValAddr = (__ubuf__ float*)maxValBuf_.Get<float>().GetPhyAddr();
    
    const float negInf = AscendC::NumericLimits<float>::NegativeInfinity();
    
    // 初始化 maxVal 为 -inf
    maxValAddr[0] = negInf;
    
    // 初始化 argmax 为 curOriginIndex（第一个块的起始索引）
    argmaxAddr[bufferOffset] = static_cast<TYPE_ARGMAX>(curOriginIndex);
    
    PipeBarrier<PIPE_ALL>();
}
```

### 5. 文件改动清单

| 文件 | 操作 | 改动量 |
|------|------|--------|
| `pool_grad_common/op_host/arch35/pool3d_grad_ncdhw_small_kernel_tiling.h` | `SplitInfo` 加 `isBigKernel` | 小 |
| `pool_grad_common/op_host/arch35/pool3d_grad_ncdhw_small_kernel_tiling.cpp` | `DoBufferCalculate` 分支 + `SetTilingData` 写 `isBigKernel` | 中 |
| `max_pool3d_grad/op_host/arch35/max_pool3d_grad_small_kernel_tiling.cpp` | `IsCapable` 删除 ksize 限制 | 小 |
| `max_pool3d_grad/op_kernel/arch35/max_pool3d_grad_struct.h` | `Pool3DGradNCDHWTilingData` 加 `isBigKernel` | 小 |
| `max_pool3d_grad/op_kernel/arch35/max_pool3d_grad_small_kernel.h` | 成员变量替换 + 新方法声明 | 中 |
| `max_pool3d_grad/op_kernel/arch35/max_pool3d_grad_small_kernel_impl_gather.h` | 小 kernel 正向改为 sharedBuf_ | 中（别名方案） |
| `max_pool3d_grad/op_kernel/arch35/max_pool3d_grad_small_kernel_impl_scatter.h` | 反向改为 sharedBuf_ | 中（别名方案） |
| `max_pool3d_grad/op_kernel/arch35/max_pool3d_grad_ncdhw_impl_big_kernel.h` | **新建**：大 kernel 正向实现 | 大 |
| `max_pool3d_grad/op_kernel/max_pool3d_grad.cpp` | include 新文件 | 小 |

### 6. 实施顺序

1. **Tiling 层**：`isBigKernel` 字段 + `DoBufferCalculate` 分支 + `IsCapable` 改造 + `SetTilingData` 写入
2. **Kernel UB 改造**：成员变量替换（删 TQue/inputCalcBuff_，加 sharedBuf_）+ Init/Process 改为 sharedBuf_
3. **小 kernel 正向**：别名方案改造 CopyIn/Compute → CopyInInput_SharedBuf/ForwardSmallKernel
4. **反向共享**：CopyInGrad_SharedBuf/Backward_SharedBuf/CopyOut_SharedBuf
5. **大 kernel 正向**：ForwardBigKernel + CalcKernelSize + NoSplit/Split + ComputeSingleArgmax + CalcRealIndex_3D
6. **测试验证**：小 kernel 场景回归 + 大 kernel 场景新增测试

### 7. 测试验证

#### 7.1 小 kernel 场景（回归测试）

- ksize=2×2×2, 3×3×3（`kD*kH*kW < 128`）
- 验证 UB 改造后功能正确性
- 对比性能（预期持平或略优，因分时复用节省 UB）

#### 7.2 大 kernel 场景（新增测试）

- ksize=5×5×5（`kD*kH*kW = 125 < 128`，仍走小 kernel）
- ksize=6×6×6（`kD*kH*kW = 216 >= 128`，走大 kernel）
- ksize=8×8×8（`kD*kH*kW = 512`，大 kernel + SplitKernelProcess）
- 验证 NoSplit/Split 路径正确性
- 对比 SIMT 路径性能（预期大 kernel SIMD 优于 SIMT）

#### 7.3 边界场景

- padding=SAME/VALID/CALCULATED 三种模式
- 非对齐 shape（D/H/W 不能被 stride 整除）
- dilation=1（大 kernel 不支持 dilation > 1）
- 极端大 kernel（如 16×16×16 = 4096）

#### 7.4 性能对比

| 场景 | 基线 | 预期 |
|------|------|------|
| 小 kernel（ksize=2×2×2） | 现有 NCDHW Small Kernel | 持平（UB 改造无性能影响） |
| 大 kernel（ksize=6×6×6） | SIMT 路径 | SIMD 大 kernel 优于 SIMT |
| 极端大 kernel（ksize=16×16×16） | SIMT 路径 | SIMD 大 kernel 优于 SIMT |
