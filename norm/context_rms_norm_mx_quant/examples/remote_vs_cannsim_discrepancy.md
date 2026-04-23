# 远程真卡 vs 本地 cannsim 结果差异总结

## 背景

在 `context_rms_norm_mx_quant` 的 10 个失败用例调试过程中，本地 cannsim 和远程真卡 Ascend950PR 的跑通结果出现了**明显差异**：
- **本地 cannsim**：所有用例 PASS
- **远程真卡 device 1**：固定 10 个用例 VEC_ERROR 崩溃

这一度误导了排查方向（以为只是精度偏差），后来才意识到是两边平台配置不同导致 bug 在仿真环境里被掩盖。

---

## 关键差异：平台型号 / 核数

| 环境 | 平台型号 | AIV 核数 | `GetCoreMemSize(UB)` | 能否复现 bug |
|---|---|---|---|---|
| 本地 cannsim | Ascend950PR_**9599** | **32** | 正常返回 | ❌ 不能 |
| 远程真卡 | Ascend950PR_**957c** | **56** | 早期返回 0（后有 fallback） | ✅ 必现 |

- 本地 CANN 里 `PlatformAscendC::GetCoreMemSize(UB, ...)` 对 957c 返回 0，tiling 里加了 `if (maxUbSize == 0) maxUbSize = 192*1024` 作为 fallback。真卡上实际拿到的 `maxUbSize = 253952`（~248 KB）。
- 9599 是 32-core 变体，957c 是 56-core 变体。**核数不同直接影响 `blockFactor = ceil(batchSize / coreNum)`，进而影响 `mUbFactor`**，这是 bug 能否触发的关键。

## 为什么核数影响 bug 触发

tiling 里：
```cpp
blockFactor  = ceil(batchSize / coreNum);
usedCoreNum  = ceil(batchSize / blockFactor);
rf (mUbFactor) = min(blockFactor, rowFactorMaxByUb);
rf 对齐到 blockFactor 的因子
```

- **32 核**：`blockFactor = batchSize/32`，数值较大，`mUbFactor` 趋向于取 `rowFactorMaxByUb`（tiling 估算的上限）
- **56 核**：`blockFactor = batchSize/56`，数值较小，`mUbFactor` 同样吃满上限但**每 core 上的总体批次节奏不同**，UB 占用模式在高并发下更容易暴露估算偏差

更重要的一点：
- cannsim 的 UB 地址检查是基于 tiling 传入的 `maxUbSize`（或 fallback 的 192 KB），估算值和实际访问范围一致时不会报错
- 真卡 _957c 的硬件 UB 地址检查是**严格**的，只要某条向量指令的 `addr + full_lane_bytes` 越过 `pipe.InitBuffer` 的实际分配边界，立即 `errcode 341 UB access address overflow`

---

## 具体观察到的差异现象

### 1. cannsim 侧（32 核，192 KB fallback UB）

运行同一批非对齐用例（`headDim != headDimAligned`）：
- `GetWorkspaceSize` OK
- Launch OK
- 输出与 golden 余弦相似度 ≈ 0.999
- 所有用例 PASS

**cannsim 看不到问题**，因为：
1. fallback 的 192 KB UB 比真卡的 248 KB **更紧**，tiling 被迫挑更小的 `mUbFactor`（数值上偏保守，歪打正着绕开了 bug）
2. cannsim 的 UB 模型不对指令 full-lane reach 做严格边界检查

### 2. 远程真卡 _957c 侧（56 核，248 KB UB）

同一批用例：
```
[ERROR] VEC_ERROR encountered
error code: 341 (UB access address overflow)
kernel: ContextRmsNormMxQuant_*_e4m3/e5m2_*
```
- `GetWorkspaceSize` OK
- Launch 后 kernel 执行中崩
- 全部 10 个非对齐用例必挂

真卡严格检查下，tiling 公式漏算 per-row 批量化 buffer（见下文根因）暴露无遗。

---

## 根因（定位过程中确认）

tiling 的 UB 估算模型（v5 线性版）把 `normOutBuf` / `xTmpBuf` / `yBuf` / `scaleBuf` / `maxExpBuf` / `invScaleBuf` 这些**本该按 `curMMax = mUbFactor` 缩放的 buffer** 错误地当成 "1 行量" 塞进 `fixedUbSize`，只有 `xBuf` 正确放进了 `perRowUbSize`。

结果：
- tiling 模型：`UB = fixed(含 1 行量的 normOut) + rf × perRow(不含 normOut)`
- kernel 实际：`UB = fixed(只含 gamma/work/smooth) + rf × perRow(含所有批量 buffer)`

对于 headNum=12, headDim=70, mUb=30 的场景，kernel 比 tiling 多分配约 **70 KB**，直接撑爆 248 KB UB，后续某条向量指令 full-lane reach 就落到其他 TBuf 的区域外，触发 341。

**非对齐用例**（`headDim != headDimAligned`）集中爆发的原因：normOutBuf 取 `max(headNum*hdA, qrFp32Aligned) * xElem`，非对齐时 layoutA 占优，每行的"漏算量"更大，10 个挂的用例全都在这个条件下。

---

## 教训

1. **本地 cannsim 过了不代表真卡能过** — 核数、平台型号、UB 严格检查行为不一致时，仿真环境会掩盖真实 bug
2. **真卡验证优先** — 只要条件允许，带 UB/内存越界类的问题必须上真卡跑，仿真只能作补充
3. **errcode 341 ≠ 单纯内存总量不足** — 它是"某条指令访问越界"，往往根因在 tiling 的 buffer 估算 vs kernel 实际分配的偏差
4. **核数会间接触发 bug** — 不是仅 UB 大小或编译 flag，`coreNum` 通过 `blockFactor → mUbFactor` 的传导会让不同硬件上同一份代码走不同的 tiling 路径

---

## 验证矩阵建议

后续类似问题排查建议覆盖以下组合：

| 环境 | 平台 | 核数 | UB 大小 | 用途 |
|---|---|---|---|---|
| 本地 cannsim | 9599 | 32 | 192 KB (fallback) | 快速跑精度，不代表真卡 |
| 远程 cannsim | 957c 模型 | 56 | 248 KB | 更接近真卡，但仍非必现 |
| 远程真卡 | 957c 硬件 | 56 | 248 KB | **最终判定依据** |

对于 UB / 内存越界 / 精度类问题，**任何修复都必须在远程真卡复跑验证**，仅 cannsim 通过不能作为结论。
