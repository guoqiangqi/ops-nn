# 复盘：tail=32 用例 scale 输出恒为 0 的调试

## 症状

- 算子：`rms_norm_s_dynamic_mx_quant`（Ascend950 regbase）
- 失败用例：`RmsNormSDmq_bf16_bf16_e4m3_ocp`，shape `[1, 2, 32]`，即 `nMxBlock=2`
- 通过用例：同算子 shape `[1, 2, 64]`，即 `nMxBlock=4`
- 表现：
  - `y`（FP8 量化数据）在两种 shape 下都 **bit-exact 匹配 golden**
  - `mxscale`（E8M0 每块 scale）在 `nMxBlock=2` 时恒为 `0x00 0x00`，golden 是 `0x77 0x77`
  - 精度 100% fail（scale 全错）

## 真正的根因

**`Init()` 里 `InitBuffer` 顺序错误。**

原代码把 `outQueueScale`（小 TQue，`DB_NUM * 32B = 64B`）初始化在一堆大 TBuf 之前：

```cpp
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

这种顺序下 UB allocator 给 `outQueueScale` 分到的物理地址落在某个区段，**所有 V 指令写入都不生效**（`Duplicate`、`DataCopy`、`DIST_PACK_B16`），而 scalar 路径（`SetValue`）能正常写入同一 LocalTensor。

## 修复

只改一处——把 `outQueueScale` 的 `InitBuffer` 挪到 `maxExpBuf`/`invScaleBuf` 之前、紧邻它们：

```cpp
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

其他代码一行未改。修复前：
- tail=32：scale `[0x00, 0x00]` → **FAIL**
- tail=64：scale `[0x77]×4` → PASS

修复后：
- tail=32：scale `[0x77, 0x77]` → **PASS**
- tail=64：scale `[0x77]×4` → PASS（无回归）

## 为什么这个 bug 极其难定位

1. **写入静默失败**：V 指令写 `mxScaleLocal` 不报错、不崩溃，就是没效果。无日志、无异常。
2. **Scalar 路径正常**：`SetValue` 能写入同一 LocalTensor，让人误以为是特定 API/pack mode 的问题。
3. **跟 nMxBlock 大小相关（障眼法）**：`nMxBlock=4` 时 `DIST_PACK_B16` 输出 4 字节能写进 UB；`nMxBlock=2` 时 2 字节写不进。让人误以为是 pack atom 大小/mask 宽度的问题。**实际两者都写到了"坏"地址，只是 4 字节的 pack 输出刚好跨过某个硬件粒度边界被接受，2 字节不够跨过**。
4. **`halfScale` 分支完全正常**：`invScaleBuf` 是 TBuf、物理地址落在另一个区段，V 写入一切正常。`ComputeScaleOCP` 的 `sharedExp`/`halfScale` 计算对，`ComputeData` 用 `halfScale` 做 quant 也对，所以 y 输出 **100% 正确**。这进一步强化了"计算逻辑是对的"的错觉，把注意力引到 `mxScale` 的 pack 和 CopyOut 路径上。
5. **逐指令对比找不到差异**：跟已知能跑通的类似算子，`DIST_PACK_B16`、`DataCopyPad<uint8_t>`、`ComputeMaxExpOCP`/`ComputeScaleOCP` 所有 API 调用、参数、mask、repeat count **完全一模一样**，看代码找不出任何差别。

## 走过的死胡同

| 方向 | 结论 |
|---|---|
| 清 TTK model_results 缓存、清 `.pyc` | 无关，环境问题排除 |
| 假设 `DIST_PACK_B16` 的 pack atom 大于 mask=2 | 方向错了，写入失败跟 mask 大小无关 |
| 改用 `Cast<uint8_t, uint16_t, TRUNC>` 绕开 PACK_B16 | API 签名/语义不对，白改 |
| 把 `scaleBufSize` 从 32B 扩到 128B | 没用，Duplicate 仍然写不进 |
| 加 `Duplicate(0xABAB)` marker 探测写入 | 间接证实"V 写都不生效"，但当时没意识到这已经点到了要害 |
| 把 `CopyOutMxScale` 的 `blockLen` 向上 32B 对齐 | 没用，根本写不到 UB，读几字节都无意义 |
| 把 `totalScaleInUB` padding 到 16、预清零 `maxExpBuf` | 没用，PACK_B16 仍然写不进 |
| **系统对比 `Init()` 里 `InitBuffer` 顺序** | **命中根因** |

## 教训

1. **"API 调用完全一致但结果不同"时，第一步应该查 buffer 布局和 `InitBuffer` 顺序**，而不是钻进计算逻辑里推理。
2. **当 scalar 写能通、vector 写不通** 时，停止怀疑 mask/count/pack 参数，**直接怀疑 UB 物理地址/对齐/banking**。
3. **`InitBuffer` 的声明顺序不是无关紧要的**，它直接决定 UB 物理布局。小 buffer（几十到一百多字节）在被大 buffer 之前初始化时，分到的地址特别容易踩到硬件粒度边界，导致 V 指令写入失效。
4. **系统的机械 diff 比基于症状的推理更高效**。用户让我"逐行对比"时一次就命中了 `InitBuffer` 顺序这一差异；而之前我基于症状推理（"PACK_B16 pack atom 必须 ≥ X 字节"）绕了一大圈。
5. **V 指令写 UB 失败是静默的**，Ascend C 不会在编译或运行时报错提示。小 buffer + 错误 init 顺序的组合在测试用例够大时可能完全看不出来，一旦遇到小 shape 边界用例就暴雷。

## 规则（供以后 Init 布局参考）

- 所有 quant 相关的小 TQue/TBuf（`outQueueScale`、`maxExpBuf`、`invScaleBuf` 等）**挨在一起 init**，放在大 TBuf（normed fp32、工作区）**之后**。
- 不要在大 TBuf 之前声明 32B 级别的小 TQue。
- 如果遇到类似症状（某个 TQue 的 V 写入不生效），**优先调整 `InitBuffer` 顺序**，而不是去改计算逻辑。

## 时间成本

从发现 tail=32 失败到最终定位，大约进行了 15+ 轮编译 + ESL 仿真循环（每轮 2-3 分钟）。本质上 **1 行代码能解决** 的问题。浪费集中在"相信 `DIST_PACK_B16` mask/pack atom 是根因"这条推理链上。
