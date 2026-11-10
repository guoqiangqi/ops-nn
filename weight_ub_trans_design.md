# Conv2DV2 Weight 内置 Transpose（5HD）详细代码方案

> 关联需求：`weight_ub_trans.md`（ascend960dt/9201、ascend960pr/9202 的 Conv2DV2 weight 内置 transpose）
> 本文为代码设计方案，经确认后再实施修改。

## 1. 已确认的设计决策

| 决策点 | 结论 |
| --- | --- |
| CV 同步协议 | **方案 B：按 chunk 同步**。vec 只循环 KB 次（每轮真实转换一个 kBL1 chunk），cube 仅在「首次装载某 chunk」时 Wait + 回执；重访装载不同步 |
| dtype 范围 | fp16 / bf16 / fp32 / hif8 四种全做（hif8、fp32 的 TransDataTo5HD 适配标注为重点回归验证项） |
| N 轴分摊 | **ceil 均分**：`singleN = CeilDiv(cout, aivNum)`，前面的核满额、最后一个有效核拿余数、多余核空闲 |
| outputOrder | M-mode 与 HW-mode 都支持 |
| tilingkey | kernel 侧新增 WeightUbTrans=OPEN 的模板组合（见 §7） |

## 2. 总体架构与数据流

```
[AIV]（全部 aivNum = blockDim * VEC_NUM 个核参与，按 cout 轴 ceil 均分）
  weight_NCHW(GM, 全量基址) --DataCopyPad(MTE2)--> ndTensor(UB, [cin][alignedHW] 行 padded)
                            --TransDataTo5HD(V)--> nzTensor(UB, [c1][alignedHW][k0] tile)
                            --DataCopyPad(MTE3)--> weight_5HD(GM workspace, [cout][C1total][hw][k0])
  每个 chunk（kBL1 粒度）转换完成后：全 AIV mode-0 barrier → mode-2 Set 通知配对 AIC

[AIC]（每 cube 核）
  每次真实 BL1 装载（loadBL1Flag 触发）：
    若为该 chunk 的首次装载：mode-2 Wait(就绪) → Nd2Nz(MTE2) GM 5HD → L1 BL1 → mode-2 Set(回执)
    若为重访装载：直接 Nd2Nz，不同步（该 chunk 区域只被 vec 写一次，数据必然已落盘）
```

关键布局契约（经 950 `LoadUB2L1`/NHWC `Nd2Nz` 路径与官方 API 文档交叉验证）：

- **GM 5HD 区域**（workspace 用户区起始，`WEIGHT_5HD_WS_OFFSET = 0`）：
  `addr(n, c1, r, c0) = ((n * C1total + c1) * hw + r) * k0 + c0`，其中 `C1total = CeilDiv(cin, k0)`、`hw = kh*kw`
- **L1 BL1**（FZ 契约，与 950 一致）：
  `addr(n, c, r, c0) = ((c/k0) * hw + r) * nBL1 + n` 号 32B 块的第 `c0` 元素，即 `[k1=(c1,r)][cout][c0]`
- **UB ndTensor**：`[cin 行][alignedHW]`，行宽 = `AlignB(hw, k0)`（MTE2 32B 超读/填充语义）
- **UB nzTensor**：`[c1 tile][alignedHW * k0]` 连续排布，tile = `[alignedHW][k0]`

## 3. Host 侧 tiling 方案

### 3.1 已完成项（现有两次提交 + 未提交代码，保持不动）

- `GetBandWidthCof()`：9201/9202 返回 1（weight 带宽系数）✓
- `GetWorkspaceSize()`：追加 5HD 空间 `co * AlignB(cin, k0) * hw * dtypeSize` ✓
- `SetUbTiling()` 9201/9202 分支：`isWeight5HD = groups==1 && NCHW && khkw>1 && ci>64 && co>64` 时调 `GetWeight5HDTiling()` ✓
- `GetWeightUbTrans()`：`bUbNStep>0 && bUbKStep>0` → tilingkey 置 OPEN ✓

### 3.2 核数口径（tiling aicoreNum vs kernel aivNum，已核实无需修改）

- `conv_util.h:137`：9201/9202 上 `VEC_NUM = 1`（950 为 2），即 kernel 侧 `aivNum = blockDim × VEC_NUM = blockDim`，与 md「mix_1_1 即 cube:vec = 1:1」一致；host 侧 `aivPerAic = aivNum/aicoreNum = 1`（`conv2d_v2_base_tiling.cpp:56`）同样印证。
- **满核**时 `blockDim = aicoreNum`，tiling 的 `CeilDiv(orgCo, aicoreNum)` 与 kernel 的 `nOwn_ = CeilDiv(cout_total, aivNum)` 完全一致，`bUbNStep` 初值即单核份额，无需修改 tiling 核数。
- **不满核**（`blockDim < aicoreNum`，小 shape）时 `nOwn_ > bUbNStep 初值`：正确性不受影响——`bUbNStep` 语义为「单批的 UB 上限」（削减循环保证 `bUbNStep × 单段量 ≤ ubSize/2`），方案 B 批循环 `nLoops = CeilDiv(nOwn_, bUbNStep)` 兜底，nd 分配恒不溢出；代价仅批间串行次数增多，不满核场景可接受。md 的「每核处理 AlignB(cout, aicoreNum)」亦为满核口径。
- 可选优化（本期不做）：`SetUbTiling` 若能取得实际 `blockDim`（numBlocksRes），可替代 `aicoreNum` 使 `bUbNStep` 初值更贴近 `nOwn_`、削减更少；涉及 `ConvWeight5HDParams` 扩参与三条 tiling 路径（api/repo/cache）传参，收益小。

### 3.2 GetWeight5HDTiling() 修复项

现实现（`conv2d_v2_api_tiling.cpp:177`）逻辑方向正确，补三处：

1. **kStep 对齐 k0**：`kStep = min(kBL1/hw, AlignB(ci, k0))` 之后，先向下取整到 k0 的倍数再进循环：
   `kStep = kStep / k0 * k0;`
   原因：`kBL1/hw` 不保证是 k0 倍数（如 hw=8、k0=16 时 kBL1 为 16 与 8 的公倍数即可，kStep 可能取到 2t 这类非 k0 倍数值），而后续 c1 tile 切分要求按 k0 粒度。
2. **nStep 下界防御**：`while (nStep * needUbSize > ubSize/2) nStep--;` 存在减到 0 的风险（此时 kernel 侧 `singleN / bUbNStep` 除零）。改为：`nStep` 减到 1 时若仍不满足则返回失败（走 `SetUbTiling` 的不支持路径，bUbNStep/bUbKStep 置 0）。
3. **场景守卫补全**（`SetUbTiling` 的 isWeight5HD 条件，实施采用收敛版）：
   - **`AlignB(cin, k0) * hw * k0 <= 65535`**（Nd2Nz `srcDValue` 上限为 65535 元素，见 §6.2；超限时不开 5HD，自动回落到 NCHW 直读 `LoadBL1Data` 原路径）——已确认接受，已实施（`WEIGHT_5HD_MAX_SRC_DVALUE`）
   - DisContinuous / InnerBatch / SmallKernel / ASWT 不在 tiling 侧排除：5HD 的 vec 转换与 fmap 布局、batch 复用均独立，tilingkey 的 5HD 模板对这些参数**通配**（见 §7），共存正确性列入上机验证清单（§10.2）

### 3.3 workspace 与 GM tensor 偏移

- kernel 收到的 `workspace` 参数即用户区起始（16MB 系统保留区已由 runtime 剥离，现有注释 E20~E23 边界探测确证），5HD 区从参数起始写入，`WEIGHT_5HD_WS_OFFSET = 0` 保持。
- AIC 侧 5HD tensor 按块偏移：`InitBufferCommon()` 中 `convOps->weight5HDGm.SetGlobalBuffer(workspace + weight5HDStartAddr * sizeof(WEIGHT_T))`（现有未提交代码已实现，`weight5HDStartAddr = nIdxStart * C1total * hw * k0`）。
- AIV 侧需要**全量 weight 基址**（AIV 按 cout 全局分摊，不能复用按块偏移的 `bgm`）：`InitBufferCommon()` 的 IS_WEIGHT_5HD 分支新增
  `convOps->weight5HDSrcGm.SetGlobalBuffer(reinterpret_cast<__gm__ WEIGHT_T*>(filter))`（无偏移），
  AIV 转换统一使用 `weight5HDSrcGm`；AIC 侧不使用该 tensor。

## 4. Kernel AIV 侧方案（conv2d_v2_weight_5hd_impl.h 重写）

删除现有 `Weight5HDConvertChunk1()`、`Weight5HDConvertChunk()`、`Weight5HDTransBatch()`、`Weight5HDIterUpdate()`、`Weight5HDCalcLoopTimes()`、`Weight5HDChunkRange()`，重写为下述结构（同步协议改为方案 B 后，骨架镜像代码全部不再需要）。

### 4.1 初始化（Weight5HDVecInit，仅 Init 阶段调用一次）

```
aivIdx  = GetBlockIdx()                        // 0 .. aivNum-1
aivNum  = batchDim * hoDim * nDim * groupDim * VEC_NUM
                                                 // 9201/9202 上 VEC_NUM=1（conv_util.h:137），aivNum=blockDim，
                                                 // 满核时 = tiling 的 aicoreNum（核数口径见 §3.2）
singleN = CeilDiv(cout_total, aivNum)          // cout_total 取 tiling 的 orgCo（全局量，不随 tile 变）
nBegin  = aivIdx * singleN                     // ceil 均分：本核 cout 起始
nOwn_    = (nBegin >= cout_total) ? 0 : min(singleN, cout_total - nBegin)
KB      = CeilDiv(AlignB(singleCoreCi, k0) * hw, kBL1)   // chunk 总数 = vec 循环轮数
alignedHW = AlignB(hw, k0)
segTileNum = CeilDiv(bUbKStep, k0)             // 一个 cin 段的 c1 tile 数
ndSlotSize  = bUbKStep * alignedHW * sizeOfWeight            // 单 cout 单段
nzSlotSize  = segTileNum * alignedHW * k0 * sizeOfWeight

InitBuffer(ndUbBuf, bUbNStep * ndSlotSize)     // 整批驻留：bUbNStep 个 cout 槽位（md 容量公式原样）
InitBuffer(nzUbBuf, 2 * (nzSlotSize + (fp32 ? alignedHW*k0*sizeOfWeight : 0)))
                                               // nz 双槽 ping-pong（+1 scratch tile 仅供 fp32 拆分，两份各含一个）
// 事件 ID（Init 时取一次存 ctx；V_MTE2/MTE2_V 批级各 1，V_MTE3/MTE3_V 槽级各 2）
evV2M  = FetchEventID(HardEvent::V_MTE2);   evM2V = FetchEventID(HardEvent::MTE2_V)
evV2M3[2] = { FetchEventID(HardEvent::V_MTE3), ... };  evM3V[2] = { FetchEventID(HardEvent::MTE3_V), ... }
// 事件预置：Init 末尾对 evV2M、evM3V[0..1] 各 SetFlag 一次（标记“槽空闲”），避免首轮 Wait 死等
```

说明：
- nd 按整批驻留分配（`bUbNStep` 个 cout 槽位，与 md 容量公式 `bUbNStep*bUbKStep*alignedHW*size ≤ ubSize/2` 一致）；nz 双槽使 V（下一 cout 转置）与 MTE3（当前 cout 写出）重叠。
- MTE2 批与 V/MTE3 批之间为批级同步（批间串行）；若上机后评估 MTE2/V 重叠收益，可演进为 nd 双缓冲 ping-pong（需重新复核 UB 预算），本期不做。
- 空闲核（`nOwn_==0`）不走数据通路，但**必须**参与每轮 barrier 与 Set（mode-0 全核同步语义）。

### 4.2 主循环（Weight5HDVecImpl，挂入 Iterate 的 AIV 分支）

```
for (c = 0; c < KB; c++) {
    if (c >= 2)  CrossCoreWaitFlag<2>(SYNC_ID(c & 1));     // 等 cube 消费完 chunk c-2 的 ready（信用量 2）
    if (nOwn_ > 0) Weight5HDConvertChunk(c);                 // 空闲核跳过
    CrossCoreSetFlag<0, PIPE_MTE3>(WEIGHT_5HD_BARRIER_ID);  // 全 AIV barrier（本 chunk MTE3 全部落盘）
    CrossCoreWaitFlag<0>(WEIGHT_5HD_BARRIER_ID);
    CrossCoreSetFlag<2, PIPE_MTE3>(SYNC_ID(c & 1));         // 通知配对 AIC：chunk c 就绪
}
return false;                                               // AIV 提前结束，cube 继续计算
```

### 4.3 单 chunk 转换（Weight5HDConvertChunk，ceil 均分 + 两级尾块）

```
cinPerChunk = kBL1 / hw
c1PerChunk  = kBL1 / (hw * k0)
chunkCin    = min(cinPerChunk, AlignB(cin, k0) - c * cinPerChunk)   // 尾 chunk 的 cin 余量
c1Base      = c * c1PerChunk

nLoops = CeilDiv(nOwn_, bUbNStep)                        // 盒内 N 维尾块：nOwn_ 按 bUbNStep 切
ciLoops = CeilDiv(chunkCin, bUbKStep)                   // 盒内 cin 维尾块：chunkCin 按 bUbKStep 切
for (ci = 0; ci < ciLoops; ci++) {                      // cin 段外层
    curCin   = min(bUbKStep, chunkCin - ci * bUbKStep)   // 尾段 cin 数
    curTiles = CeilDiv(curCin, k0)                       // 本段 c1 tile 数
    c1Local  = c1Base + ci * (bUbKStep / k0)
    for (nl = 0; nl < nLoops; nl++) {                    // N 批内层
        curN = min(bUbNStep, nOwn_ - nl * bUbNStep)        // 尾批 cout 数（盒内 N 尾块）
        nCur = nBegin + nl * bUbNStep
        Weight5HDConvertBatch(nCur, curN, c1Local, curTiles, curCin)
    }
}
```

`Weight5HDConvertBatch(nBase, nCnt, c1Local, tileCnt, cinCnt)` —— nd 整批驻留（nCnt 个 cout 槽位）+ nz 双槽流水：

```
// ① MTE2 批发射：逐 cout 搬入各自槽位（nd 槽 i = 本批第 i 个 cout 的 cin 段）
//    每块 = 一个 cin 通道的 hw 元素，Normal 模式补齐 32B → UB 行宽 alignedHW
WaitFlag<HardEvent::V_MTE2>(evV2M)                       // 上一批 V 已全部读走 nd，才能整批复写（批级）
for (i = 0; i < nCnt; i++) {
    srcBase = (nBase + i) * cin * hw + c1Local * k0 * hw      // NCHW：该 cout、本段基址（weight5HDSrcGm）
    copyIn  = { blockCount = cinCnt（cin 行数）, blockLen = hw * sizeof(T),
                srcStride = 0（NCHW 内 cin 行连续）, dstStride = 0（UB 行紧密 → 行宽 alignedHW） }
    DataCopyPad(ndTensor[i * ndSlotSize], weight5HDSrcGm[srcBase], copyIn, {isPad=false, 0, 0, 0})
}
SetFlag<HardEvent::MTE2_V>(evM2V);  WaitFlag<HardEvent::MTE2_V>(evM2V)   // 批级：整批 MTE2 完成后 V 才启动

// ② V + MTE3 逐 cout：nz 双槽 ping-pong（V 转置 cout i+1 与 MTE3 写出 cout i 重叠）
for (i = 0; i < nCnt; i++) {
    nzSlot = i & 1
    WaitFlag<HardEvent::MTE3_V>(evM3V[nzSlot])                // 该 nz 槽已被上轮 MTE3 读空，可覆写
    dstBase = (nBase + i) * C1total * hw * k0 + c1Local * hw * k0   // 5HD：该 cout、本段 GM 基址
    Weight5HDTransTile(nzTensor[nzSlot*nzSlotSize], ndTensor[i*ndSlotSize], c1Local, tileCnt)  // §4.4
    SetFlag<HardEvent::V_MTE3>(evV2M3[nzSlot]);  WaitFlag<HardEvent::V_MTE3>(evV2M3[nzSlot])
    copyOut = { blockCount = tileCnt, blockLen = hw * k0 * sizeof(T),
                srcStride = (alignedHW - hw) * k0 * sizeof(T) / 32   // 单位 DataBlock，跳过 tile 内 pad 行
                dstStride = 0 }                                       // 单位字节，GM 侧 tile 紧凑
    DataCopyPad(weight5HDGm[dstBase], nzTensor[nzSlot*nzSlotSize], copyOut)
    SetFlag<HardEvent::MTE3_V>(evM3V[nzSlot])                 // nz 槽释放
}
SetFlag<HardEvent::V_MTE2>(evV2M)                             // 本批 V 已全部读走 nd，槽位释放给下一批
```

注意：
- `srcStride`（UB 侧）单位为 DataBlock（32B）；`dstStride`（GM 侧）单位为字节（官方文档表 3/表 4）。
- MTE2 超读风险：NCHW 末行超读会越过 weight GM 末尾，最多 `(32 - (hw*sizeof(T))%32) % 32` 字节；weight 后为其它 tensor/workspace，风险低，列入验证清单（§10）。
- hif8（k0=32）时尾 tile 有效列可能 < k0，MTE3 仍整 tile 写出（pad 列为 UB 垃圾 → BL1 pad 通道 → fmap 零填充使其无害，与现有 NCHW 直读路径行为一致）。
- 空闲核（nCnt=0 不会进入本函数；nOwn_=0 的核在 §4.2 层面跳过整个数据通路）。

### 4.4 TransDataTo5HD 三形态（统一：rt = alignedHW/k0，srcRepStride = 1，dstRepStride = 16，rt==1 时两个 stride 置 0）

地址列表**固定 16 个**（`NCHW_CONV_ADDR_LIST_SIZE`，与 dtype 无关）。

**(a) fp16 / bf16（k0=16，C0=16）**：每 (cout, c1) 一次调用（`srcList` 指向该 cout 的 nd 槽位，`dstList` 指向该 c1 在 nz 槽内的 tile）

```
srcList[i] = ndSlot  + (i) * alignedHW            // 16 个 cin 通道的 HW 平面起点
dstList[i] = nzTile(c1) + i * k0                  // 连续 DataBlock
repeatTimes = alignedHW / k0
```

**(b) hif8（k0=32，C0=32）**：每 (cout, c1) **两次**调用（b8 单次仅转 16 通道，组成半个 DataBlock）

```
call1: srcList[i] = ndSlot + (c1*32 + i)     * alignedHW;  srcHighHalf=false, dstHighHalf=false
call2: srcList[i] = ndSlot + (c1*32 + 16 + i)* alignedHW;  srcHighHalf=false, dstHighHalf=true
dstList[i] = nzTile(c1) + i * k0                // 两 call 共用，分别写 tile 行的低/高 16 元素
repeatTimes = alignedHW / k0
```

**(c) fp32（k0=8，指令 b32 输出 C0=16 = 2 个 conv-c1）**：每 (cout, c1 对) **一次**调用，`dstList` 拆分指向相邻两个 c1 的 tile（地址列表允许不连续）

```
srcList[i] = ndSlot + (c1*16 + i) * alignedHW           // 16 通道 = conv c1 与 c1+1
dstList[2j]     = nzTile(c1)     + j * k0               // j = 0..7
dstList[2j+1]   = nzTile(c1+1)   + j * k0
repeatTimes = alignedHW / k0
```

- c1 对不完整（尾段 c1Cnt 为奇数）时，`dstList` 奇数位指向当前 nz 槽位末尾预留的 scratch tile（每个 nz 槽各含 1 个，见 §4.1），MTE3 输出时跳过（`blockCount` 不含 scratch）。
- 三个形态均已按官方文档复核：b16 每重复转出一个 16×16 DataBlock 组、b8 高/低半部由 `srcHighHalf/dstHighHalf` 控制、b32 每重复组成 2 个 DataBlock；`repeatTimes ∈ [0,255]`（alignedHW/k0 最大约 64/8=8、49→7×k0 对齐后 ≤ 8，安全）。

## 5. CV 同步协议（方案 B：按 chunk 同步）

### 5.1 通道与 ID

- `WEIGHT_5HD_SYNC_ID_BASE = 9`（避开本地事件池 0–7 与框架保留 11–14），CV 双向共用 `BASE + (chunkIdx & 1)`，即 md 的「eventId_0/eventId_1 交替、同 id 双向」。
- 全 AIV barrier（mode 0）固定 `WEIGHT_5HD_BARRIER_ID = 8`。
- 现有代码 `WEIGHT_5HD_READY_ID=9 / WEIGHT_5HD_RECEIPT_ID=10` 固定不交替的设计**废弃**（vec 领先 ≥2 轮时同 id 两次 Set 无 Wait，会丢通知）。

### 5.2 时序（单通道 p = c&1 严格交替）

```
vec:  [c≥2] Wait(RECEIPT, p)  ← 等 chunk c-2 的回执（保证同 id 上一次 Set 已被消费）
      转换 chunk c（MTE2→V→MTE3）
      mode-0 barrier（全部 AIV 的 MTE3 落盘）
      Set(READY, p) ──────────→ cube: 首次装载 chunk c：
                                      Wait(READY, p) → Nd2Nz → Set(RECEIPT, p)
vec:  [c+2] Wait(RECEIPT, p) ←──┘
```

通道 p 上的操作序列：`vecSet → cubeWait → cubeSet → vecWait → vecSet → ...`，严格 1:1 配对，无残留 pending。KB ≤ 2 时 vec 无回执等待，cube 对应不发回执（`c + 2 < KB` 才发）。

### 5.3 cube 首访判定（IsFirstChunkVisit）

chunk `c` 的首次装载 = 骨架**第一遍 pass** 内 k-loop 中 `kBL1Iter == c` 的那次装载。判定为「所有外层迭代器均为 0」（首次 ReduceK 执行时全部迭代器必然为 0）：

- M-mode：`batchIter==0 && mAL1Iter==0 && nBL1Iter==0 && mL0Iter==0 && nL0Iter==0`
- HW-mode：`batchIter==0 && hoAL1Iter==0 && woAL1Iter==0 && nBL1Iter==0 &&（L0 层迭代器）==0`（字段以 `conv_iterate_hw_mode_impl.h` 实际为准）

实现验收要求：逐一路径核对三条 reduce 路径的装载点均满足「首访判定成立 ⇔ 该 chunk 数据首次被需要」：
- `ReduceKPreload`（非 fullload）：每 L0 tile 的 k-loop 内每个 `multiKBL1` 边界装载，首遍 pass 的装载即首访 ✓
- `ReduceKFmapPreload`（kAL1fullload 且非 kBL1fullload）：同上 ✓
- `ReduceOneK` / kBL1fullload：BL1 常驻 L1，仅 `loadBL1Flag` 时装载，KB=1，chunk 0 首访 = 首轮装载 ✓

重访装载安全性论证：5HD 区域每个 chunk 只被 vec 写一次（c 单调递增、区域互不相交、写后不复写），重访装载必然发生在首访装载之后，GM 数据已落盘，故无需同步。

## 6. AIC 侧方案

### 6.1 LoadBL1From5HD() 修正（conv2d_v2_instr_base_impl.h）

现实现的 BL1 布局契约**正确**（已对照官方 Nd2Nz 文档验证：`dstNzC0Stride/dstNzNStride` 单位 C0_SIZE=32B、`dstNzMatrixStride` 单位元素且 ndNum=1 时置 0 规避歧义），修四处：

1. `c1Total = td->cin / k0` → `CeilDiv(td->cin, k0)`（cin 非 k0 整数倍时不能丢尾块 c1）。
2. 删除 `weight5hdNStart`（`ctx.weight5HDGm` 已在 `InitBufferCommon` 按 `weight5HDStartAddr` 做了块级偏移，再加 nStart 会双重偏移）；`nBase = nBL1Iter * td->nBL1 * c1Total * hw * k0`。
3. `self_->ctx.weight5hdGM` → `self_->ctx.weight5HDGM`（与 config.h 成员命名统一；`weight5hdFilterGM` 不存在，删除）。
4. 参数范围断言（编译期/调试期）：`srcDValue = c1Total*hw*k0 ≤ 65535`、`nValue = curNBL1 ≤ 16384`、`dValue = hw*k0 ≤ 65535`、`dstNzC0Stride = nBL1 ≤ 16384`（§3.2 已在 tiling 侧守卫 srcDValue）。

可选优化（本期不做）：c1Cnt 次逐 c1 调用可合并为 `ndNum=c1Cnt`、`srcNdMatrixStride = hw*k0`、`dstNzMatrixStride = hw*nBL1*k0` 的单次调用，减少指令数；因 `dstNzMatrixStride` 单位（元素）与上限需上机确认，保留逐 c1 循环。

### 6.2 Nd2Nz 调用（保持现有参数，修正后）

```
per c1 in [c1Base, c1Base+c1Cnt):
  DataCopy<WeightT>(
    bl1[c * hw * nBL1 * k0],
    weight5HDGM[nBase + c * hw * k0],
    { ndNum=1, nValue=curNBL1, dValue=hw*k0, srcNdMatrixStride=0,
      srcDValue=c1Total*hw*k0, dstNzC0Stride=nBL1, dstNzNStride=1, dstNzMatrixStride=0 })
```

注意：950 系产品该接口存在 `DataCopy<T, enableSmallC0>` 原型且文档要求必须配置该参数；9201/9202 是否强制走该原型需编译期确认（列入 §10）。

### 6.3 接入点（全部为编译期分支，`Intf::weight5HDFlag` 在前）

| 位置 | 改动 |
| --- | --- |
| `conv2d_v2_intf.h` | 核查确认：`weight5HDFlag` 的 arch 门控（`#if 9201\|\|9202` 分支内 `= weightUbTrans`，950 走 `#else` 为 false）**原实现已正确**，无需修改；仅删除 `SetWeight5HD` 分发方法 |
| `conv_iterate_impl.h` Iterate AIV 分支 | `else if constexpr (Intf::weight5HDFlag) return Weight5HDVecImpl(self);`（插在 weightUbTrans 之前） |
| `conv_iterate_base_impl.h` `LoadBL1BaseModule`（两个重载） | 新增 5HD 分支：`AllocTensor(queueBL1)` → 首访判定 → `Wait` → `LoadBL1From5HD` → `Set`（回执）→ `EnQue`；非首访免 Wait/Set |
| `conv_iterate_base_impl.h` `FreeL1Tensor` | BL1 free 条件改 `(!Intf::weightUbTrans \|\| Intf::weight5HDFlag)`（5HD 走 TQue 必须配对 Free；950 路径维持跳过） |
| `conv2d_v2_common_func.h` `Init` AIC 分支 | 5HD 时跳过 `WeightUbTransCalcBL1LoadTimes`（方案 B 无需镜像 S） |
| `conv2d_v2_common_func.h` `Init` AIV 分支 | 5HD 时调 `Weight5HDVecInit`（替代 `WeightUbTransVecInit`） |
| `conv2d_v2_common_func.h` `SetSingleOutputShape` | 5HD 时 AIC/AIV 分支均为空操作（vec 分摊/KB 只依赖全局 cout/cin/kBL1，不随输出 tile 变化） |
| `conv2d_v2.h` | `IS_WEIGHT_5HD` 保持现有 arch 守卫；删除 `conv.SetWeight5HD(weight5HDGm)` 调用链（`Conv2dBase::weight5HDGm` 未做过 SetGlobalBuffer，当前会把 `InitBufferCommon` 已设置好的正确 tensor 覆盖为空）及 `SetWeight5HD` 注册 |
| `conv2d_v2_api_impl.h` | `Conv2dFunc::Weight5HDProcessTools` 命名空间改为与新文件一致；删除 `weight5hdLoopTimes/weight5hdNextChunk`（方案 B 不再需要），保留 `weight5hdAivIdx/AivNum` |

## 7. Tilingkey 模板新增（conv2d_v2_tilingkey.h）

背景：`GetWeightUbTrans()` 在 9201 5HD 场景已自动置 OPEN，但现有 `ASCENDC_TPL_SEL` 中覆盖 `WeightUbTrans=OPEN` 的仅 950 特化的 5 个 `CONV2D_WEIGHT_UB_XXX_SEL()`（其 FmapTiling/WeightTiling/L1PingPong/L0PingPong 组合是 950 vec 直写 L1 的特化值，9201 走 TQue + MTE2 的组合与通用模板一致），9201 的实际 tilingkey 匹配不到模板。

新增一组与**通用模板组合空间对齐**的 OPEN 模板（复用 `CONV_COMMON_XXX_SEL()` 的 L1/L0/fullload 组合 + 场景固定宏）：

```cpp
// 场景固定宏（实施收敛版）：仅固定与 5HD 数据通路强相关的 4 项；
// InnerBatch/DisContinuous/IsASWT/SmallKernel 通配（不设 UINT_SEL，组合不匹配即失败暴露）
#define CONV2D_COMMON_WEIGHT_5HD_SEL()                                                                  \
    ASCENDC_TPL_UINT_SEL(GroupType, ASCENDC_TPL_UI_LIST, CONV_GROUP_TYPE_NORMAL_CONV),                  \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE), \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_OPEN),            \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE)

#define CONV2D_WEIGHT_5HD_ONLY_MN_FULLLOAD_SEL() \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO), CONV_COMMON_ONLY_MN_FULLLOAD_SEL(), CONV2D_COMMON_WEIGHT_5HD_SEL()
#define CONV2D_WEIGHT_5HD_NO_FULLLOAD_AL0_OPEN_SEL() ...
#define CONV2D_WEIGHT_5HD_NO_FULLLOAD_BL0_OPEN_SEL() ...
#define CONV2D_WEIGHT_5HD_NO_FULLLOAD_ALL_OPEN_SEL() ...
#define CONV2D_WEIGHT_5HD_ONLY_AL1_FULLLOAD_SEL() ...
#define CONV2D_WEIGHT_5HD_ONLY_BL1_FULLLOAD_SEL() ...
#define CONV2D_WEIGHT_5HD_ABL1_FULLLOAD_M_FIRST_SEL() ...
#define CONV2D_WEIGHT_5HD_ABL1_FULLLOAD_N_FIRST_SEL() ...
```

- 守卫见下文「互斥守卫」（新增模板仅在 9201/9202 上定义）。
- 与 950 的 `CONV2D_COMMON_WEIGHT_UB_SEL()` 差异（实施收敛版）：仅固定 GroupType/EnableSmallChannel/WeightUbTrans/FmapCopyMode 四项；`InnerBatch`/`DisContinuous`/`IsASWT`（经 `CONV_ASWT_SEL()`）/**SmallKernel**（显式三值 `UINT_SEL`，因非 FZ 场景 `CONV2D_SCALAR_OPT_SEL` 会把 SmallKernel 固定为 0）均通配。BatchOne/NoPad/SmallWeight 固定 0（非 NZ weight 格式下 tiling 恒传 0，与 `SetTilingKey` 一致）。
- 新模板全部加入末尾 `ASCENDC_TPL_SEL(...)` 列表。

### 7.1 模板互斥守卫（必须，详细说明）

**问题 1：组合空间交集。** 在共同前缀（`WeightUbTrans=OPEN、GroupType=NORMAL、EnableSmallChannel=CLOSE、FmapCopyMode=LOAD3D、InnerBatch=SINGLE`）下，950 现有 5 个 OPEN 模板与新增 5HD 模板的差异位（FmapTiling/WeightTiling/L1PingPong/L0PingPong/OutputOrder/IterOrder）存在**非空交集**：

| 950 模板（差异位取值） | 相交的 5HD 模板 | 交集示例（Fmap,Wt,L1,L0,Order,Iter） |
| --- | --- | --- |
| #1 ONLY_MN_FULLLOAD：Fmap=1,Wt=1,L1∈{2,3},L0=3,Order=M | #1 ONLY_MN_FULLLOAD（L1∈{0..3}） | (1,1,2,3,M,*)、(1,1,3,3,M,*) |
| #2 ONLY_AL1_FULLLOAD：Fmap=0,Wt=2,L1=2,L0∈{2,3},Iter=N | #5 ONLY_AL1_FULLLOAD（L1∈{0,2}） | (0,2,2,2,*,N)、(0,2,2,3,*,N) |
| #3 NO_FULLLOAD_AL0_OPEN：Fmap=2,Wt=2,L1∈{2,3},L0=1,Iter=M | #2 NO_FULLLOAD_AL0_OPEN | (2,2,2,1,*,M)、(2,2,3,1,*,M) |
| #4 NO_FULLLOAD_BL0_OPEN：Fmap=2,Wt=2,L1∈{2,3},L0=2,Iter=N | #3 NO_FULLLOAD_BL0_OPEN | (2,2,2,2,*,N)、(2,2,3,2,*,N) |
| #5 NO_FULLLOAD_ALL_OPEN：Fmap=2,Wt=2,L1∈{2,3},L0=3 | #4 NO_FULLLOAD_ALL_OPEN | (2,2,2,3,*,*)、(2,2,3,3,*,*) |

950 模板还允许 `DisContinuous=INPUT_HWNC`、（9201 展开时）`IsASWT=ENABLE`，5HD 模板均固定 CLOSE/DISABLE，交集仅在 `DisContinuous=CLOSE && IsASWT=DISABLE` 处，但该处交集如上表所示**必然存在**。

落入交集的现实性：`GetL1PingPongVal()` 由 L1 tiling 决定，5HD 场景 kBL1 为 cin 切分、BL1 开 DB 时 `L1PingPong=BL1_OPEN(2)/ALL_OPEN(3)`——恰在交集内。即 9201 的 5HD 运行场景**会**产出同时命中两套模板的 tilingkey。

**问题 2：误命中的后果是双重的。**
1. *运行错误*：同一 tilingkey 双匹配时按 `ASCENDC_TPL_SEL` 的注册顺序取第一个命中项；950 的 5 个模板注册在前，9201 会误选 950 的 kernel 实例——其 AIV 路径是「vec 直写 L1」的 `WeightUbTransVecImpl`，与 9201 的「vec 写 GM → cube Nd2Nz」数据流完全不同，结果错误。
2. *编译错误*：950 模板实例化出的 kernel 引用 950 专属工具类（`WeightUbProcessTools`/`WeightND2NZTools` 等，`conv2d_v2_api_impl.h` 中被 `#if !defined(__DAV_35_FAMILY__)` 排除；9201 属于 arch35 家族，这些成员不存在）→ 9201 binary 生成直接编译失败。因此即使不发生运行期歧义，950 模板在 9201 上的展开本身就不成立。

**方案（双向 arch 守卫，两个改动）：**

改动 A —— 950 的 5 个 `CONV2D_WEIGHT_UB_XXX_SEL` 排除 9201/9202（`conv2d_v2_tilingkey.h:247` 现有守卫追加一个条件）：

```cpp
// Weight Ub Trans Mode TilingKey SEL（950 专用，9201/9202 走 5HD 模板）
#if (!defined(ASCENDC_TPL_PRE) && !defined(ASCENDC_TPL_KERNEL)) ||                                             \
    (defined(FORMAT_X) && FORMAT_X == FORMAT_NCHW && defined(FORMAT_FILTER) && FORMAT_FILTER == FORMAT_NCHW && \
     ((defined(FORMAT_Y) && FORMAT_Y == FORMAT_NCHW) || (defined(FORMAT_Y0) && FORMAT_Y0 == FORMAT_NCHW)) &&  \
     !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)))
// ... 5 个宏定义不变 ...
#else
// ... 5 个空定义不变 ...
#endif
```

改动 B —— 新增的 5HD 宏组仅在 9201/9202 上定义：

```cpp
// Weight 5HD Mode TilingKey SEL（9201/9202 专用）
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202) &&                                  \
    defined(FORMAT_X) && FORMAT_X == FORMAT_NCHW && defined(FORMAT_FILTER) && FORMAT_FILTER == FORMAT_NCHW &&  \
    ((defined(FORMAT_Y) && FORMAT_Y == FORMAT_NCHW) || (defined(FORMAT_Y0) && FORMAT_Y0 == FORMAT_NCHW))
#define CONV2D_WEIGHT_5HD_ONLY_MN_FULLLOAD_SEL() ...
// ... 其余 7 个 ...
#else
#define CONV2D_WEIGHT_5HD_ONLY_MN_FULLLOAD_SEL()
// ... 其余 7 个空定义 ...
#endif
```

效果：`WeightUbTrans=OPEN` 的组合空间被按架构完全切分——9201/9202 上仅由 5HD 模板覆盖、950 上仅由 950 模板覆盖，交集清零；`WeightUbTrans=CLOSE` 的组合仍由通用模板覆盖，不受影响。

**可行性依据**：`__NPU_ARCH__` 宏在 binary 生成（`ASCENDC_TPL_PRE`/`ASCENDC_TPL_KERNEL`）与 kernel 编译阶段均可用，仓库已有同型先例——`conv/common/op_kernel/arch35/conv_tilingkey.h:21-25` 用 `__NPU_ARCH__==9201||9202` 把 `ASCENDC_TPL_MIX_AIC_AUTO` 分派为 `MIX_AIC_1_1`，`:80-85` 的 `CONV_ASWT_SEL()` 用同一守卫改变 IsASWT 取值列表。因此改动 A/B 的守卫在模板展开阶段必然生效。

**备选（不推荐单独使用）**：仅调整 `ASCENDC_TPL_SEL` 注册顺序（5HD 组置于 950 组之前）。它只能缓解问题 1（且依赖框架「顺序优先」的选择算法），无法消除问题 2 的编译错误，故仅作为改动 A/B 之外的双保险，不作为替代。

## 8. 逐文件修改清单

| 文件 | 改动摘要 |
| --- | --- |
| `conv/conv2d_v2/op_host/op_tiling/arch35/conv2d_v2_api_tiling.cpp` | `GetWeight5HDTiling`：kStep 对齐 k0、nStep 下界防御；`SetUbTiling`：isWeight5HD 守卫补全（§3.2） |
| `conv/conv2d_v2/op_kernel/arch35/conv2d_v2_weight_5hd_impl.h` | 重写：Weight5HDVecInit / Weight5HDVecImpl / Weight5HDConvertChunk(Seg) / Weight5HDTransTile（三形态）；删除骨架镜像与 Chunk1/Chunk 旧实现；命名空间与 `Conv2dFunc` 统一 |
| `conv/conv2d_v2/op_kernel/arch35/conv2d_v2_instr_base_impl.h` | `LoadBL1From5HD` 四处修正（§6.1） |
| `conv/conv2d_v2/op_kernel/arch35/conv2d_v2_intf.h` | 删除 `SetWeight5HD` 分发方法；`weight5HDFlag` arch 门控核查确认原实现已正确 |
| `conv/conv2d_v2/op_kernel/arch35/conv2d_v2_api_impl.h` | ctx 成员增删（§6.3） |
| `conv/conv2d_v2/op_kernel/arch35/conv2d_v2_common_func.h` | Init / SetSingleOutputShape 的 5HD 分支（§6.3） |
| `conv/common/op_kernel/arch35/conv_iterate_base_impl.h` | LoadBL1BaseModule 5HD 分支、FreeL1Tensor 条件 |
| `conv/common/op_kernel/arch35/conv_iterate_impl.h` | Iterate AIV 分支接入；**master 新版 ReduceK 适配**：`ReduceK` 的首轮装载/`loadBkIter` 修正/两处装载点 Free-DeQue 共 6 处条件改为 `weightUbTrans && !weight5HDFlag`（或取反），`IterateK` 的 `kPreLoadFlag` 分派让 5HD 走 `ReduceKPreload`（`ReduceKFmapPreload` 为 950 专用、无 TQue 配对）；L0 装载四分支的 `WeightUbTransSyncSet` 排除 5HD |
| `conv/common/op_kernel/arch35/conv_common_func_arch35.h` | `InitBuffer` 的 bL1DB 分支：950 专用 bL1TBuf 条件改为 `(weightUbTrans && !weight5HDFlag) \|\| groupOptPreloadFlag`，5HD 走 queueBL1（DOUBLE_BUF） |
| `conv/common/op_kernel/arch35/conv_config.h` | ctx 增 `weight5HDSrcGm`（全量 weight 基址） |
| `conv/common/op_kernel/arch35/conv_common.h` | `InitBufferCommon` 设置 `weight5HDSrcGm`（无偏移） |
| `conv/conv2d_v2/op_kernel/arch35/conv2d_v2.h` | 删除 `SetWeight5HD` 调用链与未初始化的 `weight5HDGm` 实参问题（§6.3） |
| `conv/conv2d_v2/op_kernel/arch35/conv2d_v2_tilingkey.h` | 新增 `CONV2D_WEIGHT_5HD_XXX_SEL()` 系列（仅 9201/9202 定义）并注册；950 的 5 个 `CONV2D_WEIGHT_UB_XXX_SEL` 追加 9201/9202 排除守卫（§7.1） |

Host 侧清理（md 第 4 节）：前三项（op_api 目录、binary.json、conv2d_v2_def.cpp）已在提交 30969e8f0 完成，且经核查 `convolution_forward/op_host/op_api/` 与 `CheckGroupsLegal()` 已无 weight NHWC 残留；第 4 项「weight NHWC 校验白名单」已随上述提交删净。`CheckFormat()` 中 9201/9202 的 `{NHWC fmap, HWCN weight}` 白名单为 **fmap NHWC** 组合，按确认结论**保留**（fmap NHWC 支持不收敛）。

## 9. 现有未提交代码问题修复对照

| # | 位置 | 问题 | 处理 |
| --- | --- | --- | --- |
| 1 | `Weight5HDConvertChunk1` | `for (...; n++)` 引用未定义变量；缺 AIV 的 N 窗口基址（`aivIdx*singleN*cin*hw`）；`copyInParams.blockCount = curKStep/k0` 应为 cin 行数；把字节数当 batchCnt 传 `Weight5HDTransBatch`；每轮仅处理 1 个 cout | 整函数废弃，按 §4.3 重写 |
| 2 | `Weight5HDTransBatch` | 地址列表长度用 `Intf::k0`（hif8 时 32 > 固定 16）；「每 repeat 一个 16×16 tile」的私有用法仅 hw≤16 成立，hw>16 时 ND 行宽为 alignedHW，寻址与 `copyOut.srcStride=(k0-hw)` 全错 | 按 §4.4 三形态重写 |
| 3 | 同步常量 | `READY_ID=9/RECEIPT_ID=10` 固定不交替，违背 md 双 eventId 设计 | §5 方案 B 重写 |
| 4 | `Weight5HDVecImpl/BL1SyncLoadQueued` | 无人调用（骨架仍走 950 分支） | §6.3 接入点接入 |
| 5 | 命名空间/成员 | 新文件在 `ConvFunc`，引用处为 `Conv2dFunc`；`weight5hdNStart/weight5hdGM/weight5hdFilterGM` 不存在 | 统一命名，删除不存在成员 |
| 6 | `c1Total = cin/k0` | cin 非 k0 倍数时丢尾块 c1 | `CeilDiv` |
| 7 | `Weight5HDFullLoad` | `kBL1 >= singleCoreCi*hw` 与 `kBL1fullload`（AlignB 语义）不一致 | 方案 B 下该函数整体删除 |
| 8 | `Weight5HDVecInit` | InitBuffer 若在 SetSingleOutputShape 后重入会 double-InitBuffer | 仅 Init 阶段调用一次，SetSingleOutputShape 空操作 |
| 9 | `SetWeight5HD` 链路 | 实参 `Conv2dBase::weight5HDGm` 未 SetGlobalBuffer，会把正确 tensor 覆盖为空 | 删除该链路 |
| 10 | `LoadBL1From5HD` | nStart 与 `weight5HDStartAddr` 双重偏移 | §6.1 |

## 10. 风险与验证清单（910B3 无法运行，需 9201/9202 实测）

### 10.1 已确认设计项（结论）

1. **srcDValue 硬约束**：`AlignB(cin,k0)*hw*k0 ≤ 65535` 超限场景不开 5HD（tiling 守卫，自动回落 NCHW 直读）——已确认接受，落入 §3.2 场景守卫。
2. **weight NHWC 校验白名单**：经核查已随提交 30969e8f0 删净（op_api 目录、binary.json、def.cpp 格式表、`CheckGroupsLegal()`）；`CheckFormat()` 的 `{NHWC fmap, HWCN weight}` 为 fmap NHWC 组合，**保留**（fmap NHWC 支持不收敛）。无剩余清理项。
3. **模板互斥守卫**：确认采用 §7.1 方案——950 的 5 个 `CONV2D_WEIGHT_UB_XXX_SEL` 追加 9201/9202 排除条件、新增 5HD 宏组仅 9201/9202 定义；`__NPU_ARCH__` 在模板展开阶段可用（`conv_tilingkey.h` 已有先例）。详细分析见 §7.1。

### 10.2 实测验证项

1. 同步协议压力：KB=1/2/3、fullload、`cout=130` 类核间/盒内尾块组合、三条 reduce 路径 × 两种 outputOrder × firstVisit 判定；不满核场景（`blockDim < aicoreNum`，`nLoops > 1` 多批循环）下的 UB 与同步正确性。
2. TransDataTo5HD 三形态单测（尤其 hif8 双半部、fp32 dstList 拆分 + scratch tile）。
3. Nd2Nz：9201 是否强制 `enableSmallC0` 原型；`dstNzC0Stride/NStride` 32B 单位实测核对。
4. DataCopyPad：9201 是否可用无 mode 原型（Normal/Compact 支持面）；MTE2 超读越过 weight GM 末尾的行为。
5. workspace offset=0（E20~E23 探测结论复核）。
6. `GetWeight5HDTiling` 极端 case：kStep 对齐后、单 c1 超 UB/2 时 tiling 返回失败的路径。
7. bUbKStep 与 kBL1 尾块非 k0 倍数的组合（§3.2 修复后应不出现，防御性覆盖）。

## 11. full_mn kernel 的 5HD 扩展方案（已实施，随主 commit）

### 11.1 背景

full_mn kernel 是 9201/9202 的 M/N 全载 K 部分切分特化（`CONV2D_V2_ASWT_FULL_MN_DISPATCH`，tilingkey 组合 `ONLY_M_FULLLOAD_AL1_AL0 + ONLY_N_FULLLOAD_BL1_BL0 + L1/L0 ALL_OPEN + M_MODE + NORMAL_CONV`），特征：
- **AIC-only 手写 pipeline**（`full_mn::Conv2dFullMNKernelPipeline`，手动 pingpong：AL1/BL1 双缓冲 + L0 双缓冲，无 TQue、无 CrossCore、无 AIV 分支、无 workspace 传参）；
- weight 为 **NHWC 直读**（`LoadBL1SegTool` Nd2Nz），dispatch 条件含 `WeightUbTrans == CLOSE && weightFormat == NHWC`，5HD 场景被排除；
- **精简 tiling 直通**：`PostTiling` 用 `Conv2DMNFullLoadKPartialTiling`（`conv2d_v2_tiling_data.h`，host/kernel 共用头）替换整个 tiling buffer，不含 5HD 字段。

### 11.2 接入的有利条件（调研结论）

1. **BL1 每段恰好装载一次、无重访**：`kBL1Segs = CeilDiv(kTotal, kBL1)` 与 5HD 的 `KB = CeilDiv(AlignB(singleCoreCi,k0)*hw, kBL1)` 同公式（`kTotal = cinAligned*kh*kw`）——cube 侧同步**无需 firstVisit 判定**，每段装载 = 一次 `Wait(ready)` + 一次 Nd2Nz + 一次 `Set(receipt)`。
2. **BL1 布局契约与主路径一致**：`LoadBL1SegTool`（NHWC）产出的 `[k1=(c1,r)][cout][c0]` 契约与 5HD `LoadBL1From5HD` 相同，`LoadBL0Tool`（B1→B2 LoadData2D）**完全复用、无需改动**。
3. 精简 tiling 已含 5HD 所需字段（`singleCoreCi/kBL1/kh/kw/nBL1/cout/batchDim/nDim/hoDim/batch`）。

### 11.3 修改设计

#### A. 转换核心重构复用（已实施，单文件结构）
全部 5HD 代码集中于 `conv2d_v2_weight_5hd_impl.h`（无独立 core 文件）：`Weight5HDVecTools<WeightT>`（与宿主解耦的 AIV 转换载体，主路径与 full_mn 共用）+ `Weight5HDProcessTools<Intf>`（主路径薄包装，接入点零改动）+ `RunWeight5HDVec`（full_mn AIV 入口）。full_mn 复用要求转换载体不依赖 `Conv2dIntf`，故保留该内部结构。
将 `Weight5HDProcessTools` 的转换核心（N 分摊、`Weight5HDConvertChunk/Batch/TransTile`、事件与同步）重构为独立模板类 `Weight5HDCore<WeightT>`（建议新增 `conv2d_v2_weight_5hd_core.h`），以参数包构造：

```
coutTotal / aivNum / kb / hw / k0 / alignedHW / segTileNum / bUbNStep / bUbKStep
weight5HDSrcGm / weight5HDGM（GlobalTensor，调用侧各自 SetGlobalBuffer）
ndUbBuf / nzUbBuf（TBuf<VECIN/VECOUT>）+ TPipe（事件 Fetch/预置）
```

- `Conv2dFunc::Weight5HDProcessTools` 变为薄包装（从 `Conv2dIntf` ctx 取参构造 Core），对外接口（`Weight5HDVecInit/Weight5HDVecImpl/BL1SyncLoad`）不变，主路径接入点零改动；
- full_mn 侧新建包装（从精简 tiling + `BlockCtx` 取参），AIV 侧自建局部 `TPipe`（full_mn 现无 TPipe 用户，AIV 上独占无冲突）。

#### B. kernel 侧（full_mn）
1. `conv2d_v2.cpp` 的 `CONV2D_V2_ASWT_FULL_MN_DISPATCH` 增加 **NCHW + OPEN** 分支（与 NHWC+CLOSE 分支并联）：
   - 独立 `REGISTER_TILING_FOR_TILINGKEY`（条件串 `WeightUbTrans == OPEN` 版）+ `GET_TILING_DATA_WITH_STRUCT(Conv2DMNFullLoadKPartialTiling)`；
   - `ASCEND_IS_AIC_CONV`：`pipeline(tilingData, x, filter, bias, y, workspace)`（pipeline 签名追加 workspace）；
   - `ASCEND_IS_AIV_CONV`：构造 Core 并执行 KB 轮转换主循环。
2. `full_mn_kernel_processor.h`：
   - `FullMNKernelProcessor` 的 `filterGm` 替换为 5HD 区域 GM（`workspace + bc.nIdxStart * C1total * hw * GK0`，`C1total = CeilDiv(cin, GK0)`）；
   - BL1 段装载（初始段 0 + `KLoop` 内 `kInBL1==0 && kBL1Iter < kBL1Segs` 预装点）按段同步：`Wait(mode2, BASE+(seg&1)) → Nd2Nz(5HD→BL1，参数同 §6.2) → [seg+2<KB] Set(mode2, BASE+(seg&1))`；
   - `loadBl0_`/MMAD/CopyOut 零改动。
3. 同步协议与主路径完全一致（双 eventId 奇偶交替、信用 2、vec 侧 mode-0 barrier）——Core 内实现，full_mn 不感知细节。

#### C. host 侧
1. `IsMNFullLoadKPartia()`：改为双分支并联——
   `(weightUbTrans==CLOSE && weightFormat==NHWC) || (weightUbTrans==OPEN && weightFormat==NCHW && isWeight5HD 场景守卫)`，
   其余 fullload/ALL_OPEN/M-first/NORMAL 条件共用；5HD 守卫复用 §3.2（groups==1 && ci>64 && co>64 && srcDValue≤65535）。
2. `FillMNFullLoadKPartialTiling()`：尾部追加 `tiling.bUbNStep = tilingData_.get_bUbNStep(); tiling.bUbKStep = ...`（标准 `SetUbTiling` 的 9201 分支已计算）。
3. `Conv2DMNFullLoadKPartialTiling`（`conv2d_v2_tiling_data.h`，host/kernel 共用）：**尾部**追加 `uint32_t bUbNStep = 0; uint32_t bUbKStep = 0;`（`pack(8)` 对齐，两侧同头编译保证一致）。
4. workspace 大小：`GetWorkspaceSize` 的 `weightUbTrans == OPEN` 条件已覆盖，无需改动。

#### D. tilingkey
`CONV2D_WEIGHT_5HD_ONLY_MN_FULLLOAD_SEL`（§7 已注册，覆盖 ONLY_M/ONLY_N + ALL_OPEN + M_MODE 组合）无需修改；仅需确认 dispatch 的 constexpr 条件与模板取值集合一致（SmallChannel=CLOSE、FmapCopyMode=LOAD3D）。

#### E. 与主路径的差异点（实现时注意）
| 项 | 主路径（ConvFunc 骨架） | full_mn |
| --- | --- | --- |
| cube 首访判定 | 需要骨架迭代器全 0 判定 | 无重访，每段即首访，**不需要** |
| BL1 消费保护 | TQue Free 配对 | 手动 pingpong 双缓冲（既有 EVT_BL1_BASE 事件） |
| AIV 宿主 | Conv2dIntf ctx / 全局 TPipe | 局部 TPipe + Core 直持 |
| k0 来源 | `Intf::k0` | `BlockCtx::GK0`（同值） |
| 5HD GM 偏移 | `weight5HDStartAddr`（CalcStartAddr） | `bc.nIdxStart * C1total * hw * GK0`（processor 内计算） |

### 11.4 验证清单追加

1. full_mn 5HD 同步时序：段预装 pingpong（深度 1 段）与 vec KB 轮的对齐、KB=1/2/3 边界；
2. 精简 tiling 尾部追加字段后 host/kernel 布局一致性（`pack(8)`）；
3. `conv2d_v2.cpp` dispatch 双分支（NHWC+CLOSE / NCHW+OPEN）的 REGISTER 条件串与 tilingkey 互斥；
4. 5HD 段装载（MTE2）与主 K-loop（MTE1 Load2D）的流水保持（5HD 读带宽 2× 于 NHWC 直读，确认不反压 K-loop）；
5. hif8 维持保留现状（§10.2 决策），full_mn 侧同样不单独开启。
