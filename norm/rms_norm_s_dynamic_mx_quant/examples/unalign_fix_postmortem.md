# Unalign Kernel Fix Postmortem

`rms_norm_s_dynamic_mx_quant` 在 `headDim=33` 等非 32 字节对齐的 shape 上，远端 Ascend950PR_957c 真卡直调时抛 `507035 vector core exception`。最终修复后 17/17 用例全 PASS，最低 cos_sim 0.9997。

## 目录
1. [Bug 背景](#1-bug-背景)
2. [整体数据流回顾](#2-整体数据流回顾)
3. [根因分析](#3-根因分析)
4. [修复全貌](#4-修复全貌)
5. [踩坑时间线](#5-踩坑时间线)
6. [替代设计 Trade-off](#6-替代设计-trade-off)
7. [经验教训](#7-经验教训)

---

## 1. Bug 背景

### 表象

对所有 `headDim=33` 的 unalign 测试用例（CSV 里 5 个）：

```
aclrtSynchronizeStreamImpl: runtime result = 507035
retCode=0x31 [vector core exception]
fault kernel_name=RmsNormSDynamicMxQuant_fp16_fp16_e4m3_high_performance_100
device_id=0, stream_id=59, task_id=0
```

对齐用例（`headDim=32`、`headDim=64`）正常 PASS，cos_sim 0.9997+。

### 复现条件

| 参数 | 值 |
|---|---|
| SoC | Ascend950PR_957c（真卡，非仿真器） |
| `headDim` | 33 |
| `headDim * sizeof(DX)` | 66（bf16/fp16）/ 132（fp32） |
| 模数 | `66 mod 32 = 2`（非 0） |
| shape 举例 | `[1, 3, 33]`（cublas_unalign、ocp_unalign、smooth_ocp_unalign 等） |

### 关键观察

TTK 仿真器下 `--1982model` 能 PASS（rnsdmq 版的 TODO 里记录仿真器会报 31 条 `check_addr_aligned` assertion 但精度凑巧对），**真卡严格**，直接抛硬件异常。说明这个 bug 在仿真器上是被"蒙过去"的。

---

## 2. 整体数据流回顾

### 原始 kernel 的 pipeline（仅 FullLoad 路径）

```
┌─── Phase A: CopyIn ───┐
│  x    (GM → UB)       │  per-head aligned stride（headDimAligned），
│  gamma(GM → UB)       │  CopyInX 对 unalign 用 DataCopyPad
│  smooth(GM → UB)       │  CopyInSmoothScale 原本是**单块 tight load**
└───────────────────────┘

┌─── Phase B: ComputeNorm ───┐
│  ComputeSquareReduceSum     │  逐 head 读 x（每 head 32B-aligned 起点）
│    → sum(x²) per head       │  输出到 xTmpBuf → rstd
│  ComputeRstd                │
│                             │
│  ComputeY                   │  for (i = 0..headNum):
│    y = x*rstd*gamma*smooth  │    for (j = 0..nloops):
│    在 fp32 reg 做全部乘法    │      yElemOffset = i*yStride + j*VL_FP32
│                             │      store yReg → normOutBuf (DX)
└─────────────────────────────┘

┌─── Phase C: PrepareQuantInputTailPad ───┐
│  normOutLocal[quantRowLen..              │
│               quantRowFp32Aligned) = 0    │
└───────────────────────────────────────────┘

┌─── Phase D: MxQuantize ───┐
│  读 normOutLocal[0..quantRowFp32Aligned) 当 tight-pack quant row │
│  按 32 元素切 MX block，per-block amax + scale + quant           │
│  输出 y (DY=fp8) + mxscale (DS=fp8_e8m0)                          │
└────────────────────────────┘

┌─── Phase E: CopyOut ───┐
│  y_out, mxscale_out (UB → GM)  │
└────────────────────────────────┘
```

### 关键约束（硬件层）

Ascend950 AI Core 向量 Load/Store 指令对 **UB base 地址** 有严格要求：

> **必须是 32 字节的倍数**（一个向量寄存器宽度 = 16 fp16 lane × 2 字节）

这个约束对 Load 和 Store 都生效，不管 mask 是否屏蔽了大部分 lane。

### 关键约束（算法层）

MxQuantize 要求输入是**"tight-packed 并 pad 到 MX_BLOCK_SIZE(=32)"**：
- `[0..quantRowLen)` = 真数据（`headNum * headDim`）
- `[quantRowLen..quantRowFp32Aligned)` = 零填充
- MX block 边界跨 head 是允许的（甚至必然，quantRowLen 不是 headDim 的整数倍）

---

## 3. 根因分析

### 原始 ComputeY 的 `yOutputStride` 设置

```cpp
// 原始代码，ComputeNorm 里
int64_t yOutputStride = static_cast<int64_t>(headDim);  // 注释："tight pack"
```

作者的意图：让 `normOutLocal[0..quantRowLen)` 直接就是 tight pack 布局，quant 可以无缝接收。

这对 `headDim * sizeof(DX)` 是 32 字节倍数的情况（`headDim % 16 == 0` for fp16）**完全 work**：
- `[1,2,32]`：i=0 写到 byte 0，i=1 写到 byte 64，都 32B 对齐 ✓
- `[1,4,32]`：byte 0/64/128/192，都对齐 ✓

### Bug 的触发

对 `headDim=33` fp16：
- yStride = 33 elements
- ComputeY 循环里 `yElemOffset = i * 33`（elements）
- i=0 → byte 0，对齐 ✓
- **i=1 → byte 66，66 mod 32 = 2，非对齐 ❌**
- **i=2 → byte 132，132 mod 32 = 4，非对齐 ❌**

ComputeY 的 `StoreTensorForDtypeTOut` 底层是 `DataCopy<DX, StoreDist::DIST_PACK_B32>(dst + offset, ...)`，硬件执行向量 store 指令时检查到 base 地址不对齐 → **retCode=0x31 vector core exception**。

### 为什么仿真器宽容

TTK 仿真器（`--1982model`）对非对齐访问只打 warning assertion，继续执行；真卡严格，直接 fault。这解释了为什么历史 TTK 测试全 PASS 但真卡翻车。

---

## 4. 修复全貌

### 修复策略

**"让 ComputeY 的 UB 写走对齐布局，再用 scalar compact 把数据搬成 tight pack 给 quant 用"**

具体 3 文件、6 类改动、约 60 行代码：

### 改动清单

#### 文件 1：`op_host/arch35/rms_norm_s_dynamic_mx_quant_base_tiling.cpp`

**改动 1a：957c 平台兼容 fallback**
```cpp
ge::graphStatus RmsNormSDmqRegbaseTilingBase::GetPlatformInfo()
{
    // ... 原有 compile info 读取 ...
    
    // Fallback when runtime platform info is missing (Ascend950PR_957c variant)
    if (tilingParams.maxUbSize == 0) { tilingParams.maxUbSize = 192 * 1024; }
    if (tilingParams.totalCoreNum == 0) { tilingParams.totalCoreNum = 48; }
}
```

**为什么需要**：某些 950 变体（957c）的 `platform_ascendc::PlatformAscendC::GetCoreMemSize(UB, ...)` 返回 0，导致 `IsCapable()` 的 UB 预算检查 `(maxUbSize - fixedUbSize) <= 0` 返回 false，tiling 直接 "no valid template" 失败（561002）。

**改动 1b：workspace 动态计算**
```cpp
ge::graphStatus RmsNormSDmqRegbaseTilingBase::GetWorkspaceSize()
{
    size_t* ws = context_->GetWorkspaceSizes(1);
    if (ws != nullptr) {
        int64_t quantRowFp32Aligned = tilingParams.nMxBlock * 32;
        size_t perBlockBytes = static_cast<size_t>(quantRowFp32Aligned) * tilingParams.xElemSize;
        perBlockBytes = (perBlockBytes + 31) / 32 * 32;
        int64_t cores = tilingParams.usedCoreNum > 0 ? tilingParams.usedCoreNum : 1;
        ws[0] = perBlockBytes * (static_cast<size_t>(cores) + 1);  // +1 safety
    }
    return ge::GRAPH_SUCCESS;
}
```

**为什么需要**：原来硬编码 16MB（浪费且将来大 shape 可能还不够），改成按实际需要计算。本次修复里 workspace 最后没真正被用（scalar compact 在 UB 内完成），但这个改动保留是为了关掉 REVIEW_REPORT 里的 P2 问题 "workspace 16MB 分配但未使用"。

#### 文件 2：`op_kernel/rms_norm_s_dynamic_mx_quant_apt.cpp`

**改动 2：传 workspace 指针给 Init**
```cpp
op.Init(x, gamma, smooth_scale, y, mxscale, workspace, &tilingData);
//                                          ↑ 新增
```

#### 文件 3：`op_kernel/arch35/rms_norm_s_dynamic_mx_quant_full_load.h`（主要战场）

**改动 3a：类成员 + Init 签名**
```cpp
// 成员变量新增
GlobalTensor<DX> workspaceGm;

// Init 签名
__aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR smooth_scale,
                            GM_ADDR y, GM_ADDR mxscale, GM_ADDR workspace,
                            const RmsNormSDmqFullLoadTilingData* tiling);
```

**改动 3b：Init 里注册 workspaceGm（per-block 分片）**
```cpp
uint64_t wsPerBlockBytes = quantRowFp32Aligned * sizeof(DX);
wsPerBlockBytes = (wsPerBlockBytes + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;
uint64_t wsOffset = static_cast<uint64_t>(blockIdx) * wsPerBlockBytes;
workspaceGm.SetGlobalBuffer((__gm__ DX*)(workspace + wsOffset), quantRowFp32Aligned);
```

**改动 3c：normOutBuf 扩容**

核心公式变化：
```cpp
// 原公式：仅考虑 tight-pack 后的量化行
normOutBufSize = quantRowFp32Aligned * sizeof(DX);

// 新公式：考虑 ComputeY 向量写的完整 reach
uint64_t nloopsMax = (headDim + VL_FP32 - 1) / VL_FP32;
uint64_t unalignReach = (headDim == headDimAligned)
    ? quantRowFp32Aligned
    : ((headNum - 1) * headDimAligned + nloopsMax * VL_FP32);
uint64_t normOutElems = max(unalignReach, quantRowFp32Aligned);
normOutBufSize = normOutElems * sizeof(DX);
```

**为什么需要**：`StoreTensorForDtypeTOut` 向量 store 一次覆盖 `VL_FP32=64` lanes 的地址范围（即使 mask 只让 33 lane 真正写入）。对 `[1,3,33]` fp16：
- 最后一个 store base = 2 × 48 = 96 elements
- 地址跨度 = 96 ~ 96 + 64 = 160 elements = 320 bytes
- 老的 `normOutBufSize = 128 * 2 = 256 bytes` → 向量指令地址范围越界 → vector core exception

新公式保证 buffer >= 向量指令 reach 的上界，避免越界。

**改动 3d：CopyInSmoothScale 分支**
```cpp
__aicore__ inline void CopyInSmoothScale()
{
    if (!hasSmoothScale) return;
    LocalTensor<DX> smoothLocal = inQueueSmooth.AllocTensor<DX>();
    if (headDim == headDimAligned) {
        // aligned: 原逻辑（单块 tight load）
        uint32_t totalBytes = quantRowLen * sizeof(DX);
        uint32_t alignedBytes = (totalBytes + 31) / 32 * 32;
        DataCopyExtParams extParams{1, alignedBytes, 0, 0, 0};
        DataCopyPadExtParams<DX> padParams{false, 0, 0, static_cast<DX>(0)};
        DataCopyPad(smoothLocal, smoothScaleGm, extParams, padParams);
    } else {
        // unalign: blockCount=headNum, rightPad per head to headDimAligned
        uint32_t rowBytes = headDim * sizeof(DX);
        uint32_t padElems = headDimAligned - headDim;
        DataCopyExtParams extParams{headNum, rowBytes, 0, 0, 0};
        DataCopyPadExtParams<DX> padParams{true, 0, padElems, static_cast<DX>(0)};
        DataCopyPad(smoothLocal, smoothScaleGm, extParams, padParams);
    }
    inQueueSmooth.EnQue(smoothLocal);
}
```

**为什么需要**：ComputeY 里 smooth 的读偏移复用 `yElemOffset = i * yStride + j * VL_FP32`。yStride 被改成了 `numColAlign`（见 3f），所以 smooth UB 布局必须同步改成 per-head aligned，否则 `smoothLocal[48]` 读出来就不是 h1 的第 0 个元素。

**改动 3e：inQueueSmooth 的 buffer 扩容**
```cpp
uint64_t smoothElems = (headDim == headDimAligned)
    ? quantRowLen                         // aligned: 原来的 99
    : (headNum * headDimAligned);         // unalign: 144 (对齐槽总容量)
uint64_t smoothBufSize = smoothElems * sizeof(DX);
```

**改动 3f：ComputeNorm 里 yOutputStride（关键修复）**
```cpp
// 旧：
int64_t yOutputStride = static_cast<int64_t>(headDim);  // tight pack
// 新：
int64_t yOutputStride = numColAlign;  // aligned for vector store
```

**为什么需要**：见第 3 节根因。这是 bug 修复的**核心一行**。

**改动 3g：ComputeNorm 尾部 compact**
```cpp
// Phase 4: prepare tight-packed + tail-padded quant input for MxQuantize.
if (headDim != headDimAligned) {
    // Unalign: scalar forward copy h1/h2 from aligned slots to tight positions.
    // Overlap-safe because dst < src for h >= 1.
    PipeBarrier<PIPE_ALL>();
    
    if constexpr (IsSameType<DX, float>::value) {
        auto u32Tensor = normOutLocal.template ReinterpretCast<uint32_t>();
        for (uint32_t h = 1; h < headNum; h++) {
            uint32_t srcBase = h * headDimAligned;
            uint32_t dstBase = h * headDim;
            for (uint32_t j = 0; j < headDim; j++) {
                u32Tensor.SetValue(dstBase + j, u32Tensor.GetValue(srcBase + j));
            }
        }
        for (uint32_t j = quantRowLen; j < quantRowFp32Aligned; j++) {
            u32Tensor.SetValue(j, static_cast<uint32_t>(0));
        }
    } else {
        auto u16Tensor = normOutLocal.template ReinterpretCast<uint16_t>();
        for (uint32_t h = 1; h < headNum; h++) {
            uint32_t srcBase = h * headDimAligned;
            uint32_t dstBase = h * headDim;
            for (uint32_t j = 0; j < headDim; j++) {
                u16Tensor.SetValue(dstBase + j, u16Tensor.GetValue(srcBase + j));
            }
        }
        for (uint32_t j = quantRowLen; j < quantRowFp32Aligned; j++) {
            u16Tensor.SetValue(j, static_cast<uint16_t>(0));
        }
    }
    
    PipeBarrier<PIPE_ALL>();
} else {
    // Aligned: ComputeY already tight; just zero the tail.
    PrepareQuantInputTailPad(normOutLocal);
}
```

**为什么这么写**：
- **标量 `SetValue`**：避开 bisheng 编译器"不支持 scalar fp32→bf16 cast"的限制（rnsdmq TODO 记录过），改用 `ReinterpretCast<uint16_t/uint32_t>` 做 bit-level 拷贝，和 `PrepareQuantInputTailPad` 的 scalar tail-zero 风格一致
- **正向 for 循环**：`dst < src`（h 从 1 开始，dst=h\*33，src=h\*48，dst<src），正向标量拷贝不会踩重叠——每次读 `src[k]` 前 `src[k]` 永远没被覆写过
- **tail pad 合并进同一 scope**：省掉对 `PrepareQuantInputTailPad` 的单独调用
- **fp32 / b16 分派**：DX=float 用 u32，DX=bf16/fp16 用 u16

### 最终精度结果

```
CASE                                     Y_COS      MX_COS     Y_MAXERR     RESULT
------------------------------------------------------------------------------
bf16_bf16_e4m3_cublas                    0.999694   0.0        16           PASS
bf16_bf16_e4m3_cublas_unalign            0.999907   0.0        16           PASS  ← fixed
bf16_bf16_e4m3_ocp                       0.999997   0.0        4            PASS
bf16_bf16_e4m3_smooth_ocp                0.999783   0.0        16           PASS
bf16_bf16_e4m3_smooth_ocp_unalign        0.999883   0.0        16           PASS  ← fixed
bf16_bf16_e5m2_ocp                       0.999992   0.0        512          PASS
bf16_fp32_e4m3_ocp                       1.000000   0.0        0            PASS
bf16_fp32_e5m2_ocp                       0.999893   0.0        2048         PASS
fp16_fp16_e4m3_cublas                    1.000000   0.0        0            PASS
fp16_fp16_e4m3_cublas_unalign            0.999901   0.0        16           PASS  ← fixed
fp16_fp16_e4m3_ocp                       0.999971   0.0        8            PASS
fp16_fp16_e4m3_ocp_unalign               0.999930   0.0        16           PASS  ← fixed
fp16_fp16_e4m3_smooth_ocp                0.999998   0.0        2            PASS
fp16_fp16_e4m3_smooth_ocp_unalign        0.999734   0.0        32           PASS  ← fixed
fp16_fp16_e5m2_ocp                       1.000000   0.0        0            PASS
fp16_fp32_e4m3_ocp                       0.999986   0.0        8            PASS
fp16_fp32_e5m2_ocp                       1.000000   0.0        0            PASS
```

5 个 unalign 用例从 `507035` 硬件异常 → cos_sim ≥ 0.9997 全 PASS。

---

## 5. 踩坑时间线

共 6 轮定位，每轮推进一层：

### Round 1：对齐用例全挂，tiling 直接报错

**症状**：17/17 全部 `GetWorkspaceSize failed: 561002`，连对齐用例都挂

**定位**：打开 `ASCEND_GLOBAL_LOG_LEVEL=1`，发现日志里
```
[ERROR] DoTilingImpl: no valid template is found
[INFO] IsCapable: FullLoad not capable: fixed UB 2304 > maxUb 0
```

`maxUbSize = 0`！本地 CANN 里 `PlatformAscendC::GetCoreMemSize(UB, ...)` 对 Ascend950PR_957c 返回 0，导致 tiling IsCapable 的 `avail = maxUbSize - fixedUbSize <= 0` 检查直接 false。

**修复**：在 `GetPlatformInfo` 里加 fallback（改动 1a）

### Round 2：对齐 12 PASS，unalign 5 个 vector exception

**症状**：对齐用例正常了，但所有 unalign 用例 `aclrtSynchronizeStreamImpl: runtime result = 507035, [vector core exception]`

**定位**：开 `ASCEND_SLOG_PRINT_TO_STDOUT=1`，完整 log 里找到：
```
[ERROR] PreCheckTaskErr: Kernel task happen error, retCode=0x31
fault kernel_name=RmsNormSDynamicMxQuant_fp16_fp16_e4m3_high_performance_100
```

kernel 成功 launch 后 AI Core 抛异常。对比 ComputeY 的 `yElemOffset = i * yStride = i * 33`，发现 i≥1 时 byte offset (66, 132) 非 32B 对齐——这是 bug 根因。

**修复尝试 A（失败）**：改 `yOutputStride = numColAlign(=48)` + DataCopyPad UB→GM 带 srcStride 做 compact
```cpp
DataCopyExtParams toWsParams{headNum, headDim*2, (headDimAligned-headDim)*2, 0, 0};
DataCopyPad(workspaceGm, normOutLocal, toWsParams);  // 期望一次 DMA 压缩
```
**仍然 exception**。推测 `DataCopyPad` UB→GM 在 `blockLen=66` 非 32B 对齐 + `srcStride=30` 非 32B 对齐时不工作。

### Round 3：改 per-head 单块 DataCopyPad 仍失败

**修复尝试 B（失败）**：避开 srcStride，改成 headNum 次独立单块 DataCopyPad
```cpp
for (uint32_t h = 0; h < headNum; h++) {
    DataCopyExtParams one{1, headBytes, 0, 0, 0};
    DataCopyPad(workspaceGm[h*headDim], normOutLocal[h*headDimAligned], one);
}
```

**仍然 exception**。即使消除了 srcStride，`blockLen=66` 本身就是 UB→GM DataCopyPad 的禁区。

### Round 4：Isolation test 确认 crash 点

为了搞清楚 crash 是 ComputeY 还是 DataCopyPad 的锅，做隔离测试：**保留 `yStride=48` 的改动，注释掉所有 DataCopyPad compact 代码**，只用 `PrepareQuantInputTailPad`。

**结果**：unalign 用例不再 crash，RC=0，NZ 70-90（非零但不是 99，因为没 compact，带空洞）。

**结论**：ComputeY 的对齐 stride 改动**本身是安全的**，crash 来源于 DataCopyPad UB→GM 的 `blockLen=66` 场景。DataCopyPad 这条路走不通。

### Round 5：切 scalar compact，除 smooth+unalign 全通过

**修复尝试 C**：放弃 DataCopyPad，改用 scalar `ReinterpretCast<u16>+SetValue` 的 compact（改动 3g）

**结果**：
```
15 PASS + 2 FAIL:
  bf16_bf16_e4m3_smooth_ocp_unalign  cos=0.78  ← smooth+unalign
  fp16_fp16_e4m3_smooth_ocp_unalign  cos=0.67  ← smooth+unalign
```

非 smooth unalign 全 PASS（0.9999），只剩 smooth+unalign 精度不对。

### Round 6：发现 smooth 读偏移和 y stride 的耦合

**定位**：
- ComputeY 里 smooth 用 `smoothLocalUbAddr + yElemOffset` 读
- `yElemOffset = i * yStride`，yStride 被我改成了 `numColAlign=48`
- 但 smooth UB 布局还是**老的 tight pack**（CopyInSmoothScale 没改）
- 所以 `smoothLocal[48]` 实际是 h1 的**第 15 个**元素（因为 h1 在 tight pack 里从 index 33 开始），和 kernel 期望的 "h1 第 0 个" 错位

**修复**：把 `CopyInSmoothScale` 在 unalign 时也改成 per-head aligned load（改动 3d），同步扩 smoothBuf（改动 3e）

**结果**：**17/17 全 PASS**，两个 smooth unalign 从 0.78/0.67 → 0.9998/0.9997。

### 每轮踩过的表

| 轮次 | 修复动作 | 结果 | 教训 |
|---|---|---|---|
| 1 | 加 957c fallback | tiling 通了 | 平台变体的 compile info 不稳定，需防御性 fallback |
| 2 | 改 yStride + DataCopyPad strided compact | 仍 exception | DataCopyPad UB→GM 对非 32B blockLen 不友好 |
| 3 | DataCopyPad per-head 单块 | 仍 exception | blockLen 本身就是瓶颈 |
| 4 | 隔离测试（去掉 DataCopyPad） | 确认 ComputeY 改动安全 | 永远先隔离证明再叠改动 |
| 5 | 换 scalar compact | 15 PASS + 2 smooth fail | smooth 和 y 的 offset 语义是耦合的 |
| 6 | CopyInSmoothScale 同步对齐 | 17 PASS | 牵一发动全身，要查所有复用 offset 变量的地方 |

---

## 6. 替代设计 Trade-off

这次修复选的是"改动最小"路径，保留了原 kernel 的设计骨架。在讨论中浮现出一个**数学等价但更解耦**的替代方案：

### 当前（最小改动）

```
ComputeY (fp32 reg): x * rstd * gamma * smooth → cast DX → normOutBuf
compact (scalar u16 SetValue)
quant
```

- smooth 乘法**合并在 ComputeY 内**（一条 pipe）
- smooth UB 必须 per-head aligned（和 y stride 耦合）
- normOutBuf 用 DX（2 字节/元素）
- 代码改动 ~60 行

### 替代（更解耦，未实现）

```
ComputeY (fp32 reg): x * rstd * gamma → store fp32 → normOutBuf(fp32)
compact (scalar u32 SetValue, fp32)
smooth_phase: load fp32 y → * smooth_fp32 → cast DX → quant_input_buf
quant
```

- smooth 乘法**独立成 phase**
- smooth UB 完全不用改（保留原单块 tight load）
- normOutBuf 用 fp32（4 字节/元素，UB 占用翻倍）
- 需要新增 smooth_phase 函数
- 代码改动估 ~100 行

### 两种方案的精度等价性

两者**数学上完全等价**，都符合 "y 从 x 一路到 smooth 乘完都在 fp32，只在最后 cast 一次 DX" 的链路：

| 版本 | 精度类别 |
|---|---|
| 当前 kernel | fp32 reg 连乘 + 1 次 cast |
| 替代版本 | fp32 reg → fp32 UB store → fp32 UB load → fp32 reg → 1 次 cast |

`fp32 UB store + fp32 UB load` 是 bitwise identity，没有任何精度损失，所以两个方案在 smooth 场景下产生**完全相同**的 bit 结果。

### Trade-off 一览

| 维度 | 当前（紧凑） | 替代（解耦） |
|---|---|---|
| UB 占用（normOutBuf） | × 1 | × 2 |
| workspace 占用 | × 1 | × 2 |
| smooth 布局约束 | per-head aligned（耦合 yStride） | 原始单块 tight pack（完全独立） |
| phase 数量 | 少一个 smooth phase | 多一个 smooth phase |
| 代码改动量 | 小 | 中 |
| 未来改 yStride 的成本 | smooth 也要跟着改 | smooth 不用动 |

### 选当前方案的理由

1. **改动面小**：保留 ComputeY 原结构，只改 stride 参数 + 加 compact 兜底
2. **UB 省一半**：normOutBuf 用 DX 而非 fp32
3. 当前 bug 已经修好，收益和替代方案差一个 ULP 都不到

### 选替代方案的理由（如果重构）

1. **解耦彻底**：smooth 处理完全独立于 ComputeY 的 stride 策略，未来任何 yStride 调整都不会波及 smooth
2. **概念清晰**：norm / compact / smooth_mul / quant 四个 phase 职责单一
3. **适合将来加 split-load 等更大 shape 路径时的扩展**

**结论**：两种方案都正确、都 PASS，选择取决于 "改动最小" vs "结构清晰" 的权衡。本次修复选了前者，下次重构（比如引入 split-load tiling）时值得翻出来重选一次。

---

## 7. 经验教训

### 硬件层

1. **Ascend AI Core 向量 Load/Store 指令 base 地址 32B 对齐是硬约束**
   - 对 Load 和 Store 同样严格
   - mask 屏蔽 lane 不能绕过 base 对齐检查
   - 仿真器可能宽容，真卡一定严格

2. **向量指令的 "reach" 和 "mask" 是两个概念**
   - `StoreTensor(ptr, reg, mask)` 的地址范围是 `ptr .. ptr + VL*sizeof(T)`
   - mask 只控制"哪些 lane 的值被写入"，不改变指令的地址覆盖范围
   - **Buffer 大小必须 >= `最后一次 store base + VL`，否则可能越界**

3. **`DataCopyPad` UB→GM 在 `blockLen` 非 32B 倍数时不可靠**
   - 即使单块（blockCount=1）也不行
   - 即使 srcStride/dstStride 都是 0 也不行
   - **Ascend C 的"Pad"名字容易误导**：它只对 GM→UB 方向友好（pad 到 UB 对齐），UB→GM 方向对 blockLen 敏感

### 软件层

4. **bisheng 编译器限制**
   - 不支持 scalar `fp32 → bf16 cast`
   - 不支持 scalar `fp32 → fp16 cast`
   - **解决方案**：用 `ReinterpretCast<uint16_t/uint32_t>` + bit-level `SetValue` 绕开类型转换，只做 bit 拷贝

5. **多变量耦合要一起改**
   - `yElemOffset` 被 y 写、smooth 读、（以及可能的其它消费者）共用
   - 改一个地方时要 `grep` 整个函数的 offset 变量所有出处
   - 本次 smooth 漏改就是这个教训

6. **定位时要 isolation test**
   - 不要在 "一堆改动 + 仍然失败" 的状态下盲目再加改动
   - 先去掉所有可疑的新代码，确认哪个子改动是安全的
   - 再从安全基线开始逐个添加

### 流程层

7. **隧道限时环境下的耐心**
   - 每次 curl <100s，build/run 必须后台化
   - 脑子要时刻记得"主流程只做状态轮询，真正的工作在后台跑"
   - 调试周期被拉长到 "修改 → 重编 → 安装 → 重跑 → 下载 → 对比" 每次 5-10 分钟
   - 这种环境下，**一次性把假设都想清楚再动手**比快速迭代更重要

8. **相邻算子的参考实现不一定对**
   - rnsdmq 的 `_s_` 版本也有 31 条未修的 unalign 访问 assertion
   - rnsdmq 的 非-s 版本（reference）不适用我们的多 head 结构
   - **参考代码帮助理解问题，但不能直接抄——要先判断语义相同**

9. **golden 脚本也要审视**
   - ascendc-agent 的 golden 在 smooth 场景下和 kernel 不一致（精度路径不同）
   - TTK 的 golden（Torino 分支）和 kernel 也不完全一致（有 cast roundtrip）
   - **kernel 可以比 golden 更精确或更不精确，两边偏差 <1 ULP 时要看 kernel 意图**

---

## 附：核心改动的代码位置速查

| 文件 | 行号（修复后） | 改动点 |
|---|---|---|
| `op_host/arch35/rms_norm_s_dynamic_mx_quant_base_tiling.cpp` | ~60 | GetPlatformInfo 957c fallback |
| `op_host/arch35/rms_norm_s_dynamic_mx_quant_base_tiling.cpp` | ~138 | GetWorkspaceSize 动态计算 |
| `op_kernel/rms_norm_s_dynamic_mx_quant_apt.cpp` | 50 | op.Init 传 workspace |
| `op_kernel/arch35/rms_norm_s_dynamic_mx_quant_full_load.h` | 类成员 | `GlobalTensor<DX> workspaceGm` |
| 同 | ~254 | Init 里 workspaceGm 注册 |
| 同 | ~262 | normOutBufSize 公式 |
| 同 | ~315 CopyInSmoothScale | unalign 分支 |
| 同 | ~300 InitBuffer | smoothBufSize 公式 |
| 同 | ~415 ComputeNorm | `yOutputStride = numColAlign` |
| 同 | ~425-470 ComputeNorm | scalar compact + tail pad |

## 附：测试入口

```bash
# 远端重建+重跑 17 用例
cd /mnt/workspace/w00947675
# 1. 打包 3 个改动文件
tar -czf /tmp/patch.tar.gz \
    ops-nn_410/norm/rms_norm_s_dynamic_mx_quant/op_host/arch35/rms_norm_s_dynamic_mx_quant_base_tiling.cpp \
    ops-nn_410/norm/rms_norm_s_dynamic_mx_quant/op_kernel/rms_norm_s_dynamic_mx_quant_apt.cpp \
    ops-nn_410/norm/rms_norm_s_dynamic_mx_quant/op_kernel/arch35/rms_norm_s_dynamic_mx_quant_full_load.h
# 2. 按 examples/remote_validation_guide.md 的"端到端最短命令序列"上传、重建、跑
```

精度结果汇总：`/mnt/workspace/w00947675/ttk_logs/precision_report_v3.txt`
