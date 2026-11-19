# OverlapExecutor 缺陷清单（板测定位）

> 基于 0633210c1e 的 OverlapExecutor（fused_multi_conv2d_overlap.h）。
> 按严重度分类：P=精度、B=装载流水、S=同步、D=逻辑、F=公式、T=tiling。

## P 类：精度错误

### P1 MMAD 后归还 cur^1 槽的 free 许可
- 现象：MMAD 完成后 `SetFlag(curSlot ? FREE_A : FREE_B)` 归还的是 cur^1 的槽
- 期望：应归还 cur 槽（MMAD 刚读完的那个）
- 位置：Conv1Band/Conv2Band 的 `SetFlag<HardEvent::M_MTE1>(curSlot ? OVL_L0A_FREE_A : OVL_L0A_FREE_B)`
- 修正：`SetFlag(curSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A)` —— cur=0 归还 A(0)，cur=1 归还 B(1)

### P1b MTE1 提前覆写在非 MMAD 的 L0A 槽
- 现象：预装下一块到 `nxtSlot` 时，归还的也是 `nxtSlot^1`（即 cur 槽），
  但 MMAD 可能还在读 cur 槽——预装和 MMAD 同时操作同一许可
- 期望：预装应等 `nxtSlot` 的 free（上上次 MMAD 归还的），而不是提前消费
- 修正：`WaitFlag(nxtSlot)` 已正确，但 free 归还错（P1）导致提前消费

### P2 Bias 全被忽略，fixShift 恒 0
- 现象：`MMAD(accum, inputL0A, weightL0B, posCount, tileK, alignedCout, isFirst, 0, unitFlag)`
  第 7 参数 fixShift 恒传 0；bias 从未加载到 BT
- 期望：需要初始化 BT 表并传 fixShift
- 修正：Bootstrap 中加载 bias 到 L1 再 L1_TO_BT；MMAD 使用 fixShift 参数

### P3 中间结果存储类型错乱
- 现象：`L0C2L1_DEQF16(midL1[slot][...], accum, posCount, cout1, ...)` 
  最后一个参数（fixShift）传 0，但 mid 是 fp16 需要正确的 shift
- 期望：fixShift = FIX_SHIFT_LEN - fixedShift（同现有 impl.h 的 fixShiftOut1）
- 修正：`L0C2L1_DEQF16(..., fixShiftOut1, ...)` 其中 fixShiftOut1 = FIX_SHIFT_LEN_A16W58 - fixedShift1

### P4 输出存储类型错乱
- 现象：`L0C2GM_NZ2DN_DEQF16(outputGlobal[...], accum, posCount, cout2, ...)` 
  fixShift 传 0
- 期望：同上，需要正确的 fixShiftOut2
- 修正：`L0C2GM_NZ2DN_DEQF16(..., fixShiftOut2, ...)`

## B 类：装载流水缺陷

### B5 缺块 0 预装，相邻 K 块成对互换，K 求和错误
- 现象：
  a) 循环没有预装块 0 的 A+B（preamble 只做了 LOAD3D_RUN 但没做 B 的装载）
  b) 成对 K 块的 cur/next 槽互换逻辑有误（inputSlotSeq 在 MMAD 之前递增，
     导致当前 MMAD 读到的是 next 槽而非 cur 槽）
  c) K 求和错误——MMAD 的 isFirst 参数只在第一个 K 块为 true，
     但由于槽互换错误，累加顺序被打乱
- 修正：
  a) preamble 中同时预装 A0 和 B0
  b) cur/next 交替：`curSlot = inputSlotSeq & 1`，预装到 `curSlot^1`，
     MMAD 用 `curSlot`，`inputSlotSeq++` 在 MMAD 之后

### B6 整段 B 装载，重复 wait 同一 RDY
- 现象：每个 segment 装载 B 时用 `L0NZ2NZ` 装整段（l0bChunkK 宽度），
  然后每个 K tile 重复 `WaitFlag(L0B_RDY)` 同一个事件
- 期望：B 应按 tileK 宽度装载（与 A 同步），且 RDY 事件按块配对 set/wait
- 修正：B 装载改到每个 K tile 内，与 A 的 LOAD3D_RUN 同步：
  ```
  WaitFlag(L0B_FREE)
  L0NZ2NZ(weightL0B[slot], weightL1[segK * kTile * alignedCout], ...)
  SetFlag(L0B_RDY + slot)
  ```

### B7 缺宽度补边，Load3D_Begin 恒传 padL=padR=0
- 现象：`LOAD3D_BEGIN(..., 0, 0, padT1, padB1, ...)` 列补边恒传 0，
  且 MakeBand 没有计算列窗口（padL1/padR1/padL2/padR2）
- 期望：需要计算列窗口补边并传给 Load3D_Begin
- 修正：MakeBand 中计算 padL1/padR1（整宽时 padR1 可能非 0 如果 wo1 > win 展开需要补零），
  Load3D_Begin 传入正确的 padLeft/padRight

## S 类：同步缺陷

### S1 W_LANDED 有 Set 无 Wait
- 现象：Bootstrap 中 `SetFlag<MTE2_MTE1>(OVL_W_LANDED)` 发出信号但无消费者
- 期望：LoadWeights 应 Wait 这个事件
- 修正：在 Conv1Band/Conv2Band 首次使用权重前加 `WaitFlag<MTE2_MTE1>(OVL_W_LANDED)`

### S2 Input_RDY 未接线
- 现象：`OVL_INPUT_RDY` 定义了但从未 Set/Wait——fmap 装载没有同步
- 期望：LoadFmap 完成后应 Set，Conv1Band 使用输入前应 Wait
- 修正：LoadFmap 尾部 `SetFlag<MTE2_MTE1>(OVL_INPUT_RDY)`，
  Conv1Band 首个 LOAD3D 前 `WaitFlag<MTE2_MTE1>(OVL_INPUT_RDY)`

### S3 PrefetchFmap 覆写静态区域
- 现象：PrefetchFmap 直接写 inputL1 没有等待 conv2 band N-1 读完
- 期望：应等 conv2 的 LOAD3D 完成后再覆写
- 修正：加 input free 事件（OVL_INPUT_FREE），conv2 全部 LOAD3D 完成后归还，
  PrefetchFmap 前等归还

## D 类：逻辑缺陷

### D1 末 band 槽位算反，N=1 完全坏，N>=2 末 band 输出丢失
- 现象：Run() 的 band 循环结束时 `Conv2Band(taskEnd-1, bandCtx[fixPingpong & 1], fixPingpong & 1)`
  的 slot 计算——fixPingpong 在最后一次循环迭代后已经递增了，
  但最后 band 的 conv2 应该用倒数第二个 band 的 mid 槽
- 期望：末 band conv2 使用的 slot 应与倒数第二个 band 的 conv1 写入一致
- 修正：`Conv2Band(taskEnd-1, bandCtx[(fixPingpong-1) & 1], (fixPingpong-1) & 1)`
  或改为在循环外用 `(fixPingpong ^ 1) & 1`

## F 类：公式错误

### F1 Win 误用 kH1
- 现象：MakeBand 中 `b.wIn = MinI(tiling.win, (b.wSub-1)*s1 - padW1 + kh1)` 
  用了 kh1（核高），应用 kw1（核宽）
- 修正：改为 `kw1`

## T 类：tiling 问题

### T1 在线 tiling 死循环（host 侧新包）
- 现象：v4 layout (SelectL1LayoutV4) 可能导致搜索死循环
- 可能原因：shrinkLevels 生成逻辑有 bug（`f` 的循环变量控制有误）
- 修正：检查 shrinkLevels 生成循环

### T2 key 80 CO_LOAD + L0C 双槽启动即失败
- 现象：v4 layout 对某些 case 可能产出非法 tiling
- 可能原因：v4 布局改变了 mMax1（shrink）但没有同步更新相关字段
- 修正：applyShrink 后重新校验

## 修复优先级

1. **P1** 槽归还方向 → 最严重的精度错误
2. **F1** kw1 公式 → 基础几何错误
3. **P2/P3/P4** bias/fixShift/类型 → 精度
4. **B5/B6/B7** 装载流水 → K 循环正确性
5. **S1/S2/S3** 同步 → 事件配对
6. **D1** 末 band slot → 输出丢失
7. **T1/T2** tiling → host 侧
