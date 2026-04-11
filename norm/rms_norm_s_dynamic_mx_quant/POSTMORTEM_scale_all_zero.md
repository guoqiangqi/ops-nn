# 复盘：`rms_norm_s_dynamic_mx_quant` 精度问题系列（tail=32 scale 全 0 + unaligned y 全 NaN）

本次会话修复了两个独立的 bug，并发现了一组尚未修复的仿真器告警（非对齐 vector 访问）。

## 修复的 Bug 概览

| # | 触发条件 | 症状 | 根因 | 修复 |
|---|---|---|---|---|
| 1 | `nMxBlock` 小（例 `[1,2,32]`，`nMxBlock=2`） | `mxscale` 输出恒为 `0x00`，golden 是 `0x77`；`y` 正确 | `InitBuffer` 顺序错误，`outQueueScale` 在大 TBuf 之前 init，UB 物理地址落在 V 指令写入失效的区段 | 把 `pipe.InitBuffer(outQueueScale, ...)` 挪到 `normedFp32Buf/xFp32Buf/workLocalBuf` 之后、紧挨 `maxExpBuf/invScaleBuf` |
| 2 | `headDim != headDimAligned`（例 `[1,3,33]`） | `y` 输出 9 个位置为 NaN，golden 是 ±448（FP8_E4M3FN 的 max finite） | `ComputeNorm` 里对 `xLocal[sr*headDimAligned + headDim]` 做 `Duplicate` 补 0，dst UB 地址非 32B 对齐，SIMD 向量写覆盖相邻 32B block 的有效数据，norm 计算结果偏大 → `Cast<fp32, fp8_e4m3fn, SAT>` 上溢 → NaN | 删掉冗余的 sub-row 尾部 `Duplicate` 循环；`CopyInX` 的 `DataCopyPadExtParams::rightPadding` 已经填 0 |

---

## Bug #1：`InitBuffer` 顺序导致 scale 全 0

### 症状

- 失败用例：`RmsNormSDmq_bf16_bf16_e4m3_ocp`，shape `[1, 2, 32]`，`nMxBlock=2`
- 通过用例：同算子 shape `[1, 2, 64]`，`nMxBlock=4`
- 表现：
  - `y`（FP8 量化数据）在两种 shape 下都 bit-exact 匹配 golden
  - `mxscale`（E8M0 每块 scale）在 `nMxBlock=2` 时恒为 `0x00 0x00`，golden 是 `0x77 0x77`
  - 精度 100% fail（scale 全错）

### 根因

`Init()` 里 `InitBuffer` 顺序错误：

```cpp
// 错：
pipe.InitBuffer(inQueueX, DB_NUM, xBufSize);
pipe.InitBuffer(inQueueGamma, 1, gammaBufSize);
pipe.InitBuffer(outQueueY, DB_NUM, yBufSize);
pipe.InitBuffer(outQueueScale, DB_NUM, scaleBufSize);   // ← 早早 init
pipe.InitBuffer(normedFp32Buf, normedBufSize);          //   后面才是大 TBuf
pipe.InitBuffer(xFp32Buf, xFp32BufSize);
pipe.InitBuffer(workLocalBuf, workBufSize);
pipe.InitBuffer(maxExpBuf, maxExpBufSize);
pipe.InitBuffer(invScaleBuf, invScaleBufSize);
```

这种顺序下 UB allocator 给 `outQueueScale`（小 TQue，64B）分到的物理地址落在某个区段，**所有 V 指令写入都不生效**（`Duplicate`、`DataCopy`、`DIST_PACK_B16`），而 scalar 路径（`SetValue`）能正常写入同一 LocalTensor。

为什么 `nMxBlock=4` 凑巧能通过：`DIST_PACK_B16` 在 mask=4 时输出 4 字节恰好跨过某个硬件粒度边界被接受；`nMxBlock=2` 时输出 2 字节不够跨过。**两种情况其实都写到了"坏"地址，大 buffer 凑巧成功掩盖了问题**。

### 修复

把 `outQueueScale` 的 `InitBuffer` 挪到 `normedFp32Buf/xFp32Buf/workLocalBuf` **之后**、紧挨 `maxExpBuf/invScaleBuf`：

```cpp
// 对：
pipe.InitBuffer(inQueueX, DB_NUM, xBufSize);
pipe.InitBuffer(inQueueGamma, 1, gammaBufSize);
pipe.InitBuffer(outQueueY, DB_NUM, yBufSize);
pipe.InitBuffer(normedFp32Buf, normedBufSize);
pipe.InitBuffer(xFp32Buf, xFp32BufSize);
pipe.InitBuffer(workLocalBuf, workBufSize);
pipe.InitBuffer(outQueueScale, DB_NUM, scaleBufSize);   // ← 挪到这里
pipe.InitBuffer(maxExpBuf, maxExpBufSize);
pipe.InitBuffer(invScaleBuf, invScaleBufSize);
```

其他代码一行未改。

### 二分验证

同一 commit，只改 `InitBuffer` 顺序：

| 状态 | `outQueueScale` init 位置 | tail=32 scale | 精度 |
|---|---|---|---|
| v1 | 第 4 位（大 TBuf 之前） | `[0x00, 0x00]` | FAIL |
| v2 | 第 7 位（大 TBuf 之后） | `[0x77, 0x77]` | **PASS** |
| v3（回滚验证） | 第 4 位 | `[0x00, 0x00]` | FAIL |
| v4（最终） | 第 7 位 | `[0x77, 0x77]` | PASS |

### 难定位原因（5 个障眼法）

1. **V 指令写入静默失败**：不报错、不崩溃，就是没效果，无任何诊断输出
2. **Scalar 路径正常**：`SetValue` 写入同一 LocalTensor 成功，误以为是特定 API 问题
3. **大小相关（最大障眼法）**：`nMxBlock=4` 能过、`nMxBlock=2` 不能，让人误以为是 `DIST_PACK_B16` 的 pack atom / mask 宽度问题，而实际是同一个"坏"地址上、写入尺寸凑巧影响硬件粒度命中
4. **`halfScale` 分支完全正常**：`invScaleBuf` 是 TBuf、物理地址落在另一个区段，V 写入正常；`ComputeScaleOCP` 的计算对、`ComputeData` 用 halfScale 算的 y 也对，**y 100% 正确**进一步强化"计算逻辑是对的"错觉
5. **逐指令对比参考算子找不到差异**：`DIST_PACK_B16`、`DataCopyPad<uint8_t>`、`ComputeMaxExpOCP`/`ComputeScaleOCP` 所有 API 调用逐字相同

### 走过的死胡同（时间浪费大头）

| 方向 | 结论 |
|---|---|
| 怀疑 `DIST_PACK_B16` 的 pack atom 大于 mask=2 | 错 |
| 改用 `Cast<uint8_t, uint16_t, TRUNC>` 绕开 PACK | 错 + API 签名也写错 |
| `scaleBufSize` 从 32B 扩到 128B | 无效 |
| 加 `Duplicate(0xABAB)` marker 探测 | 间接证实"V 写都不生效"但没意识到 |
| `CopyOutMxScale` blockLen 向上 32B 对齐 | 无效 |
| 把 `totalScaleInUB` padding 到 16 + 预清零 maxExpBuf | 无效 |
| **系统对比 `Init()` 里 `InitBuffer` 顺序** | **命中根因** |

---

## Bug #2：unaligned sub-row `Duplicate` 破坏有效数据导致 y NaN

### 症状

- 失败用例：`RmsNormSDmq_fp16_fp16_e4m3_ocp_unalign`（ti=13），shape `[1, 3, 33]`
- 表现：`y` 输出 9 个位置为 `0x7F`（NaN），golden 是 `0x7E`（+448）或 `0xFE`（-448）—— 全是 FP8_E4M3FN 的 max finite 值
- 其他 unaligned 用例（ti=14..17）全过

错位位置：`[2, 7, 15, 25, 27, 37, 66, 93, 94]`（全是 `±448 → NaN`）。

### 根因

`ComputeNorm` 的 sub-row 尾部清零循环（line 355-361 of `rms_norm_s_dynamic_mx_quant_full_load.h`）：

```cpp
if (headDim < headDimAligned) {
    uint64_t dupLen = headDimAligned - headDim;
    for (uint32_t sr = 0; sr < static_cast<uint32_t>(headNum); sr++) {
        Duplicate(xLocal[sr * headDimAligned + headDim], static_cast<DX>(0), dupLen);
    }
}
```

对 `headDim=33, headDimAligned=48, fp16`：
- dst 偏移（字节）= `(sr * 48 + 33) * 2 = sr*96 + 66`
- 66 mod 32 = 2，**永远非 32B 对齐**
- 仿真器 `rvec_dec.cc:1086 check_addr_aligned` 报 assertion：`RV_VST Address 0x42/0xA2/0x102`
- 硬件 undefined behavior：SIMD 向量写把低位地址 mask 掉，**写到 offset 64 开始的那个 32B block**，覆盖了 sub_row0 最后 2 字节有效数据
- 被覆盖的位置在后续 rmsnorm 计算中被用作 `x[32]` 参与 reduce，值变大 → normed 结果变大 → mx quant scaled 结果超过 `FP8_E4M3FN` 的 max 448 → `Cast<fp32, fp8_e4m3fn, SatMode::SAT>` 对 FN 类型（无 infinity）上溢输出 **NaN**（0x7F）而不是 saturation 到 0x7E

### 修复

删掉这段循环。原因是**它本身就是冗余的**：`CopyInX` 的 unaligned 分支已经设置了 `DataCopyPadExtParams{true, 0, padElems, 0}` —— `DataCopyPad` 用 `rightPadding + padValue=0` 已经自动把每 sub-row 尾部填 0 了。

```cpp
// 删除的代码
if (headDim < headDimAligned) {
    uint64_t dupLen = headDimAligned - headDim;
    for (uint32_t sr = 0; sr < headNum; sr++) {
        Duplicate(xLocal[sr * headDimAligned + headDim], static_cast<DX>(0), dupLen);
    }
    PipeBarrier<PIPE_V>();
}
```

### 验证

修复前：ti=13 `y mismatch = 9 (all NaN vs ±448)`，`BIN_GOLD 96.97%, 100%` → FAIL
修复后：ti=13 `y mismatch = 0`，`BIN_GOLD 100%, 100%` → **PASS**

5 条 unaligned 用例全过：ti=13/14/15/16/17 全部 `PRECISION_STATUS: PASS`。

### 难定位原因

1. **precision 指标的误导**：`BIN_GOLD 96.97%, 100%` 看起来像只差一点（其实是 TTK 的 NaN 比对语义把大部分 NaN 算作"未比对"而不是"比对失败"，数字上掩盖了 9 个硬错位）
2. **全是 NaN、全在 `±448`**：错误集中在 FP8_E4M3FN 类型的最大有限值附近，一开始误以为是 `Cast<SAT>` 对 FN 类型饱和语义的 bug
3. **和 Bug #1 看起来完全无关**：scale 对了以后才暴露，两个 bug 需要分别排查

真正定位靠的是 **仿真器日志里 68 条 `check_addr_aligned` assertion**。地址规律（`0x42 + sr*96`）一看就是 `Duplicate` 这个循环的 dst 公式，直接反推到源码。

---

## 遗留问题：ComputeNorm 内 31 条其他非对齐 vector 访问

见 `TODO_unaligned_access_refactor.md`。

精度目前 PASS，但仿真器仍然在 unaligned shape 下报 31 条独立的 `check_addr_aligned` assertion，分两类根因：

- **类型 A**：`xLocal + xSubRowOffset + halfDim` 访问（line 373, 537）—— `halfDim * sizeof(DX)` 不是 32B 的倍数时破对齐
- **类型 B**：`normedFp32Buf` 的 sub-row stride 用 tight `headDim`（line 369+ 多处）—— `headDim * sizeof(fp32)` 不是 32B 的倍数时每 sub-row 起点非对齐

参考算子（`rms_norm_dynamic_mx_quant`）**没有这两个问题**：
- 不拆 halfDim，用整行 `ReduceSum` + mask
- sub-row stride 始终用 aligned 值（`numColAlign`），放弃 tight-pack 换对齐

这是当前实现的**原始设计缺陷**，当初假设 `headDimAligned` 总是 32 的倍数、`headDim * sizeof(fp32)` 总是 32 的倍数，对奇数尾轴（如 33）没覆盖到。

---

## 教训

1. **"API 调用完全一致但结果不同"时，第一步查 buffer 布局和 `InitBuffer` 顺序**，而不是钻进计算逻辑里推理
2. **scalar 写能通、vector 写不通** → 直接怀疑 UB 物理地址/对齐/banking，不要再推理 mask/count/pack 参数
3. **`InitBuffer` 的声明顺序不是无关紧要的**，它直接决定 UB 物理布局。小 buffer 在大 buffer 之前 init 时容易踩硬件粒度边界
4. **系统 diff 比基于症状的推理更高效**。让我"逐行对比"时一次就命中了 `InitBuffer` 顺序差异
5. **仿真器 assertion 要当第一手线索**，`check_addr_aligned` 直接指出代码哪行在往非 32B 地址做 vector 写
6. **V 指令写 UB 失败是静默的**，小 buffer + 错 init 顺序在测试用例够大时完全看不出来，边界用例才暴雷
7. **奇数尾轴（unaligned）是重要的测试覆盖点**：aligned 场景下所有 sub-row 索引凑巧对齐，隐藏了大量非对齐访问 bug；只要有一个 `headDim * sizeof(T)` 非 32 整数倍的 shape，整堆问题就同时暴露

## Init 布局规则（供以后 Init 顺序参考）

- quant 相关的小 TQue/TBuf（`outQueueScale`、`maxExpBuf`、`invScaleBuf` 等）**紧挨在一起 init**，放在大 TBuf（normed fp32、工作区）**之后**
- 不要在大 TBuf 之前声明 32B 级别的小 TQue
- 遇到某个 TQue 的 V 写入不生效，**优先调整 `InitBuffer` 顺序**
