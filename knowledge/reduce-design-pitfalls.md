---
name: reduce-design-pitfalls
description: Reduce 设计 + VF 实现迭代中犯过的典型错误及正确解法
type: lessons-log
---

# Reduce 设计误题集

记录 `reduce-normal-pattern-design.md` 与相关 VF 实现在多轮迭代中犯过的错及修复。每条结构：**错 → 因 → 正 → 出处**。

---

## 一、命名 / 表述

### 1. ARAR 简写让人对不上轴号
- **错**：UB pattern 写成 `ARAR / ARARAR / ARARARARA`，正文又出现 `A1.i / R2.o` 之类下标
- **因**：读者无法从 `ARAR` 反推 A1 是第一个还是第二个 A，文档自相矛盾
- **正**：UB pattern 一律用 **显式编号**：`A0R0A1R1 / A0R0A1R1A2R2 / A0R0A1R1A2R2A3R3A4`，axis 身份与下标严格一一对应
- **出处**：design §2.1、§7、§8

### 2. tail A 时 CopyOut padding 被忽略
- **错**：§8.2 只描述 "tail A 时 output 连续按 elements 直写"
- **因**：UB 内最内 A 维度仍按 block 对齐；GM 端若最内 A 对应**多根 A 轴**且最内层 size 非 block 倍数，**UB 行尾仍有 padding**，按 elements 直写会把 padding 当数据写出
- **正**：CopyOut 走 `DataCopyPad`，按 `blockLen` 字节精确丢尾 padding；§8 拆成 8.2.1（输出 stride）+ 8.2.2（UB 输出 padding 处理）
- **出处**：design §8.2.2、[[DataCopyPad_detail]]

---

## 二、Regbase VF 编程规范

### 3. 忘记 `__VEC_SCOPE__` 规范
- **错**：VF 内直接写 `if/else`、`static_cast`、循环变量用 `int32_t`、直接读类成员
- **因**：违反 [[ascendc-regbase-vf-programming]] VF 函数约束（不允许运行时 if/else、循环变量必须 `uint16_t`、禁直接访问类成员）
- **正**：标量、判断、类型转换、所有分支决策 → **全部在 `__VEC_SCOPE__` 外**预算；VF 内只剩 `uint16_t` for 循环 + Reg API；运行时分支用 `if constexpr` 替代
- **出处**：`ascendc-regbase-vf-programming.md` "VF 函数约束"

### 4. 用 `Reg::DataCopy` 而非 `LoadAlign / StoreAlign`
- **错**：`AscendC::Reg::DataCopy(reg, ubPtr+off)`
- **因**：新代码 API 选型已切走，`Reg::DataCopy` 不建议使用
- **正**：地址 32B 对齐用 `Reg::LoadAlign / Reg::StoreAlign`；非对齐用 `Reg::LoadUnAlign / Reg::StoreUnAlign` + `UnalignRegFor[Load|Store]` 状态对象配对
- **出处**：`ascendc-regbase-vf-programming.md` "Load/Store"

---

## 三、ClearInnerBurstTailPadVf 算法（曾名 ClearPadVf / ClearLastRPadVf / ClearTmpBuf0TailRPad）

### 5. mask 三段边界没算清，会清掉 valid 数据
- **错**：以 "从最后一个对齐点开始全部清零" 为目标写 mask，把 `[lastBlockStart, validR)` 也写 0
- **因**：UB 行内最内 R 尾部有效数据 `[lastBlockStart, validR)` 落在 last block 前段，**它不是 padding**，清掉就破坏 ReduceSum 结果
- **正**：mask 必须三段精确：
  - `[0, partialStartInBlock)` → mask=0，**保留 valid 尾段**
  - `[partialStartInBlock, padEnd)` → mask=1，**写 0**
  - `[padEnd, VL)` → mask=0，**不写过界**
  - 构造：`padMask = mask(padEnd) AND NOT mask(partialStartInBlock)`
- **出处**：design §11.3.3

### 6. b16 cast→fp32 后 padding 跨多个 fp32 block 未考虑
- **错**：用 "padding 一定在最后一个 block 内" 的假设写实现，单类型模板 `<T=float>` 只传 `rowStride / validLen`
- **因**：CopyIn 按 **InputT 的 block size** 补齐（b16 BS=16），cast 到 fp32 元素数守恒但 fp32 BS=8。例：b16 + R=7 → padding `[7, 16)` 在 fp32 视图下跨 block 0 lane 7 + 整个 block 1
- **正**：函数签名必须**双类型**：
  ```cpp
  template <typename InputT, typename TmpT = float>
  ClearPadVf(__ubuf__ TmpT* base, uint32_t rowCnt, uint32_t validR);
  ```
  `BS_INPUT = 32/sizeof(InputT)` 推 `rowStride`，`BS_TMP = 32/sizeof(TmpT)` 推 mask 块边界
- **出处**：design §11.3.2、§11.3.3

### 7. 跨块 padding 拆成 partial+full 循环是多余的
- **错**：`[partial block]` + `[若干 full block]` 分两段写，外层 row 循环里再套 block 循环
- **因**：一次 `StoreAlign` 写 VL=64 fp32 lane，padding 最大长度 `(BS_INPUT-1) + (BS_TMP-1) = 22 lane`，远 ≪ VL，**一个 store 完全覆盖**
- **正**：单 VL 视窗 + 单 mask 一次盖住所有 padding：
  - 视窗起点 = `partialBlockIdx * BS_TMP`（block 对齐，满足 StoreAlign 要求）
  - mask = `mask(padEnd) AND NOT mask(partialStartInBlock)`
  - `partialStartInBlock = 0`（aligned 边界）自动退化为 `mask(padEnd) AND all = mask(padEnd)`，无需特殊分支
- **出处**：design §11.3.3

### 14. ClearInnerBurstTailPadVf 落地用 `validR` 直接做 offset 而不是 `FloorAlign(validR, BS_TMP)`
- **错**：VF 内写 `AscendC::Reg::StoreAlign(base + rowOff + validR, idReg, mask)`，把 `validR`（= R_inner，业务有效列数）直接当作起点偏移
  ```cpp
  // 错的写法
  int32_t off = rowOff + validR + r * VL;
  AscendC::Reg::StoreAlign(base + off, idReg, mask);
  ```
- **因**：`StoreAlign` 要求起点 32B 对齐（lane offset 必须是 `BS_TMP = 8` 的倍数）。当 `R_inner % BS_TMP ≠ 0`（典型：axisShape[LastR]=31 fp32），起点 lane offset 不是 8 的倍数 → 硬件抛"UB 非对齐访问"错误。design §11.3.3 给的正确写法是 `windowOff = (validR / BS_TMP) × BS_TMP`（= FloorAlign），配合三段 mask 覆盖：`[0, validR % BS_TMP)` 保留 valid 头 lane、`[validR % BS_TMP, padEnd)` 清 padding、`[padEnd, VL)` 不写过界
- **典型症状**：UB 非对齐访问运行时错。Trigger 条件：
  - tail-R + Generic 算子 + 多 R 轴 + axisShape[LastR] 非 BS_TMP 倍数（典型组合：ARAR LastR=31 fp32）
  - tail-R + Generic 算子 + 单 R 轴 + bisection=false + partial chunk + rLen 非 BS_TMP 倍数
- **正**：严格按 §11.3.3 伪码用 `windowOff = FloorAlign(validR, BS_TMP)` 做起点；mask 按"保留 valid 头 + 清 padding + 不写过界"三段构造。同 #5 / #7 同源约束
- **出处**：design §11.3.3；reduce_euclidean_norm 真机 (64, 31, 64, 31) fp32 axes=[1,3] 复现（已通过整体删 VF 修复，落地参考保留给未来 Generic 算子）

> 与 #5 / #6 / #7 同一 VF 家族（ClearPadVf → ClearLastRPadVf → ClearInnerBurstTailPadVf）的实现陷阱。#5 是 mask 边界错、#6 是双类型未拆、#7 是循环冗余、#14 是起点未 FloorAlign。**写 ClearInnerBurstTailPadVf 时这四条要逐条核对**。

---

## 四、Tiling 算法（CPU 模拟验证发现）

### 8. `FloorAlign rUbFactor` 在 R 全载 + R<blockSize 时归零
- **错**：`if (isTailR && rSplit == LastR): rUbFactor = FloorAlign(rUbFactor, blockSize/sizeof(D_T))` 无条件套用
- **因**：当 `rUbFactor == axisShape[rSplit]`（全载、单一 chunk）且整根 R 不足一个 block（如 fp16 + R=8：FloorAlign(8, 16)=0），rUbFactor 被打成 0，tiling 静默失败或后续逻辑产生错误的 chunk 数
- **正**：FloorAlign 只在**真在切多 chunk** 时需要，加守卫：
  ```
  if (isTailR && rSplit == LastR && rUbFactor < axisShape[rSplit]):
      rUbFactor = FloorAlign(rUbFactor, blockSize/sizeof(D_T));
      if (rUbFactor == 0) return TILING_FAIL;  // 走 group 模板
  ```
- **出处**：design §5.2c

### 9. `innerAProd` / `innerRProd` 字段有两种语义不能混用
- **错**：把 §5.1.2 / §5.2 累乘出来的 `innerAProd` / `innerRProd`（含 burst 尾轴 CeilAlign）直接当 "数据元素数" 用在 CopyIn `blockLen` / ReduceSum `srcShape` / ClearPadVf `rowCnt` 等位置
- **因**：这两个字段在文档里同时承担两种角色——"UB 占用预算（对齐后）"和"数据形状（未对齐）"。典型差异：fp32 + 最内 A axisShape=6 时 padded=8、actual=6，混用会让 CopyOut blockLen 多写 2 个元素，或 ReduceSum 的 A 维入参错位
- **正**：实现时显式分两个变量——`innerAProd_padded`（buffer size / UB row stride）与 `innerAProd_actual`（数据语义）。设计文档已在 §5.4 加 ⚠ 注；kernel 实现也要遵循
- **出处**：design §5.4 末尾注

### 10. `rUbFactor` 同时身兼 valid count 和 padded UB 行宽，R 全载 + 非对齐 axisShape 时错位
- **错**：tilingdata 只存 `rUbFactor` 单字段，kernel 把它同时当作"R 维 valid 元素数"和"UB 行 padded 步距"两种语义用（CastSquare `totalElems`、ClearChunkExt `aStride`、ReduceSum `srcShape[1]` 全部直接乘 `rUbFactor`）
- **因**：tail-R + `rSplit==LastR` + `rUbFactor==axisShape[rSplit]`（R 全载、单 chunk）+ `axisShape[rSplit]` 非 block 倍数的组合场景，§5.2c FloorAlign 守卫 `rUbFactor < axisShape[rSplit]` 条件**跳过**对齐，rUbFactor 保留为非对齐 valid 值；但 DataCopyPad 在 UB 上按 `CeilAlign(rUbFactor × sizeof(D_T), 32B)` 占行，HW 实际 UB 行步距 ≠ kernel 计算的 `rUbFactor × innerRProdAlign`，每行错位 `(CeilAlign − rUbFactor)` 个元素，按行累加放大成整片错位
- **典型症状**：输出按 `aBlkFactor` 间隔正确、其它下标全错（如 511×1099 fp32 reduce 最内轴：aUbFactor 被 §5.3 扩到 13、aBlkFactor=13 → 下标 0/13/26/.../507 对，其余全错；每个核内只有第 0 个 A 元素对，其它 12 个被 5 元素/行的累计错位污染）
- **正**：tiling 端新增 `rUbFactorAlign` 字段，与 `aUbFactorAlign` 对称：
  ```
  if (isTailR && rSplit == LastRAxisIdx()):
      rUbFactorAlign = CeilAlign(rUbFactor, blockSize / sizeof(D_T))   // FloorAlign 已生效时幂等
  else:
      rUbFactorAlign = rUbFactor                                        // 外层 R 是 chunk count，不需要对齐
  ```
  kernel 所有"padded UB 行宽 / ReduceSum 内层 srcShape / totalElems / ClearChunkExt aStride"位置换成 `rUbFactorAlign`；"GM dense 步距 / RLenOfChunk / partial chunk 触发条件（`rLen < rUbFactor`）/ 清零 valid 范围"保留 `rUbFactor`
- **出处**：design §四 + §5.2c + §5.4；reduce_euclidean_norm 真机 511×1099 fp32 axes=[1] 复现

> 与 #8 的区别：#8 是 FloorAlign 把 rUbFactor 打成 0（R<blockSize 的极小 R），守卫一加跳过即可；#10 是 FloorAlign 守卫 cover 不到全载 + 非对齐场景，rUbFactor 留下"看似合法但跟 HW 不一致"的非对齐值——必须新增 `rUbFactorAlign` 双字段才能区分 valid 与 padded 两种语义。

### 12. 扩 A 时 `atmp_new` 漏掉 cacheBuf 单层上限钳制
- **错**：`ExpandAIfRFullyLoaded()` 里 `atmp_new` 只钳制了 `SolveAFromUbBudget`（UB 总预算反解）和 `∏ A`（全部 A 元素数），**没有把 cacheBuf 单层容量当成第三条上界**
  ```cpp
  atmp_new = std::min(SolveAFromUbBudget(ctx), totalA);
  // 漏掉：atmp_new = std::min(atmp_new, cacheBufUbSize / sizeof(float));
  ```
- **因**：设计 §5.3 line 622-623 旧版写了"要重新校验……但 A **一般够用**"——这句 hedge 让落地误以为不用真的写 check。**但 tail-A 深 pattern + 小 innerA 轴时 `innerAProdAlign` 会被 BS 对齐放大**：如 ARA + A1=2 → CeilAlign(2, 8)=8，innerAProdAlign=8 直接 ×8 放大；aTotal 越界 cacheBuf 单层 4096 lane（fp32 + cacheBuf=16KB）
- **典型症状**：reduce 结果**前 cacheBuf 容量 / sizeof(fp32) 个 lane 对应的输出正确、后续全错**。例：(4096, 2, 2) fp32 axes=[1]，aTotal=6592 > 4096 → 前 4096 lane = 512 a0 × 8 padded = 1024 outputs 正确，后面的 a0 读到溢出到相邻 buffer 的数据，错。多核场景下 core 1+ 全错（同样溢出）。
- **正**：在 atmp_new 钳制公式里加 cacheBuf 单层上限作为第三条上界：
  ```cpp
  atmp_new = std::min(SolveAFromUbBudget(ctx), totalA);
  atmp_new = std::min(atmp_new, cacheBufUbSize / sizeof(float));  // ← 新增
  ```
  R 全载是 ExpandA 进入条件 → cacheCount=1 恒成立，所以直接除 sizeof(float)；如果未来给 needs_bisection=true + R 非全载场景写类似函数，要乘 cacheCount。
- **出处**：design §5.3 + §5.0.2 + [[reduce-ub-partition-rules]] §3.4（约束公式都有，落地漏抄）；reduce_euclidean_norm 真机 (4096, 2, 2) fp32 axes=[1] 复现

---

## 五、CopyOut DataCopyPad

### 13. tail-R CopyOut 套用 tail-A 多 burst 公式导致每隔一个 a0 错位
- **错**：CopyOut 对 tail-R 也用 `blockLen = LastA × sizeof, blockCount = aLen × innerAProd / LastA, srcStride = 0`
  ```cpp
  outParams.blockLen   = lastASize * sizeof(D_T);
  outParams.blockCount = aLen * innerAProd_ / lastASize;
  outParams.srcStride  = 0;
  ```
- **因**：tail-R `innerAProdAlign = innerAProd`（climb 走 else 分支，**不调 CeilAlign**），UB outBuf 是 dense，per-a0 行间距 = `innerAProd × sizeof`。当 `LastA × sizeof < 32B` 且 inner bundle 没靠中间 A 累乘到 32B 倍数时，UB 行间距 < HW 每 burst UB 跨度 = `CeilAlign(blockLen, 32B) = 32B`（[[DataCopyPad_detail]] §6.3 UB 侧 dummy 凑齐 32B 对齐），HW 起点错位放大 `32B / (innerAProd × sizeof)` 倍。
- **典型症状**：每核第 0 个输出对，第 k 个（k>0）拿到 a0=k×factor 的合法 reduce 值放到 a0=k 的位置；后一半 burst UB 起点越过 outBuf 边界，读到邻接 cacheBuf / preIn 残留 → 完全垃圾。例：(640, 3, 4, 32) fp32 axes=[1,3] ARAR，innerAProd=A1=4、`LastA×sizeof=16B<32B`，factor=2，每核 38 个输出中第 0 个对、第 1..18 个错位、第 19..37 个越界
- **正**：按 `isTailR` 拆三条独立路径（design §8.2.2）：
  - 路径 1 tail-R：单 burst `blockLen = aLen × innerAProd × sizeof, blockCount = 1`
  - 路径 2 tail-A + aSplit==LastA：`blockLen = aLen × sizeof, blockCount = 1`
  - 路径 3 tail-A + aSplit!=LastA：原多 burst 公式不变（`innerAProdAlign` 含 CeilAlign 因子，per-a0 间距天然 32B 倍数）
- **出处**：design §8.2.2；reduce_euclidean_norm 真机 (640, 3, 4, 32) fp32 axes=[1,3] 复现

> 与 #11 ClearChunkExt 起点非对齐的区别：#11 是 vector 指令 `StoreAlign` 起点必须 32B 对齐的硬约束；#13 是 MTE3 `DataCopyPad` UB 侧把"每 burst 消耗 CeilAlign(blockLen, 32B)"当成隐性几何假设。两者都源于"UB 上单元间距没考虑 32B 块语义"，但 trigger 路径与修复手法不同。

---

## 六、Kernel 落地工程约束

### 15. LoopMode `loop1Size / loop2Size = 0` 让整批搬运空跑

- **错**：DataCopyPad + LoopMode 时只设置实际用到的层数，未用的层 size 不显式置 1
  ```cpp
  // 错的写法（K=3 时只设 loop1，loop2Size 漏赋值或显式 = 0）
  if (K >= 3) {
      loopParams.loop1Size = ubAxes[2].ubSize;
      // loop2Size 沿用初始 0 ← ★ 整批 0 次搬运
  }
  ```
- **因**：HW 对 LoopMode 的 `loop1Size / loop2Size` 是 "外层迭代次数" 语义，**0 表示循环跑 0 轮**（不是"该层不存在"）。即便只用 1 层 loop，外层 loop2 仍要显式置 1 让"外层跑 1 轮"。`loop2Size=0` 让整个 DataCopyPad 调用搬运 0 个元素，UB 没数据，下游 reduce 全是初始 0 / stale。
- **正**：用到的层置实际 ubSize，**未用的层显式置 1**，绝不留 0：
  ```cpp
  loopParams.loop2Size = 0;           // 初始化（防未赋值 warning）
  if (K >= 3) {
      loopParams.loop1Size = ubAxes[2].ubSize;
      loopParams.loop2Size = 1;       // ★ 哪怕外层不用，也必须 ≥ 1
  }
  if (K >= 4) {
      loopParams.loop2Size = ubAxes[3].ubSize;
  }
  ```
- **典型症状**：输出全 0 / 全初始值（fp sum 输出 0，fp max 输出 -inf）；只在 K=3 路径触发，K=4 路径恰好被 `if (K >= 4)` 重赋为非 0。
- **出处**：reduce_euclidean_norm DataCopyPad + LoopMode 接入路径真踩过；护栏注释 "★ 哪怕外层不用，也必须 ≥ 1，loop2Size==0 会让整批搬运 0 次" 是事后补的。**写 DataCopyPad + LoopMode 时必须显式把未用层赋 1**

### 16. blockIdx 早退条件用 `>= usedCoreNum` 而非 `>= slicesPerOuter × outerProd`

- **错**：早退用 `slicesPerOuter` 或 `outerProd × CeilDiv(axisShape[aBlk], aBlkFactor)` 等"手算量"
  ```cpp
  // 错的写法
  if (blockIdx >= slicesPerOuter * outerProd) return;
  // 看似与 usedCoreNum 等价，但当 tiling 端有 min(*, coreNum) 截断时会差
  ```
- **因**：tiling 端 §6.2 的 `usedCoreNum = min(outerProd × CeilDiv(...), coreNum)`，**带物理核数截断**。早退条件用未截断的算式时，当 `outerProd × CeilDiv > coreNum`、tiling 实际只用 coreNum 核，超出 coreNum 的 blockIdx 不存在 → 早退表达式无意义，但 kernel 多写一段算式 + 增加 icache 压力；若 tiling 截断后某些 blockIdx ∈ [coreNum, outerProd × CeilDiv) 因 framework 调度没分到核，kernel 还是会跑出 stale 偏移。
- **正**：早退一律用 tilingdata 里的 `usedCoreNum`（tiling 端唯一权威值）：
  ```cpp
  if (blockIdx >= static_cast<int64_t>(usedCoreNum_)) return;
  ```
- **配套**：tilingdata 必须包含 `usedCoreNum` 字段（§四 TilingData），不能让 kernel 现算。
- **出处**：design §6.2（usedCoreNum 截断公式）+ §11.2 主骨架伪码（早退条件）

### 17. DataCopyPad partial chunk `dstStride` 公式：`paddedSize` 与 `ubSize` 不能混用

- **错**：partial chunk 下计算 `dstStride` 时把 `paddedSize` 与 `ubSize` 来源搞混：
  ```cpp
  // 错的混用形态 1：target0Bytes 用 ubSize（partial 时 = rLen），而非 paddedSize（= rUbFactor / rUbFactorAlign）
  const int64_t target0Bytes = ubAxes[0].ubSize * dtBytes;     // ← 错
  const int64_t copyPadBytes = CeilAlign(blockLen, 32);
  extParams.dstStride = (target0Bytes - copyPadBytes) / 32;     // 永远 = 0，partial chunk 后续行覆盖前行

  // 错的混用形态 2：copyPadBytes 用 paddedSize，而非 blockLen CeilAlign
  const int64_t copyPadBytes = ubAxes[0].paddedSize * dtBytes;  // ← 错
  // dstStride 偏小，HW 跳过的 32B 块数不够
  ```
- **因**：DataCopyPad 在 UB 上"每行实际占 `CeilAlign(blockLen, 32B)`"是 HW 强制 32B-block 颗粒（[[DataCopyPad_detail]] §6.3）；UB 上每行**逻辑步距**是 `paddedSize × sizeof(D_T)`（= 固定 UB layout 行宽，与 chunk 是否 partial 无关）。dstStride 的语义 = 每 burst 写完后 HW 跳过的 32B 块数 = (paddedSize 行宽 − blockLen CeilAlign 后的占用) / 32B。
- **正**：两个量来源严格分开：
  ```cpp
  // blockLen / copyPadBytes 用 actual ubSize（per-chunk 变化的真实数据长度）
  extParams.blockLen          = ubAxes[0].ubSize * dtBytes;
  const int64_t copyPadBytes  = CeilAlign(extParams.blockLen, 32);   // HW 实际占的 UB 字节
  // target0Bytes / dstStride 用 paddedSize（固定 UB 行宽）
  const int64_t target0Bytes  = ubAxes[0].paddedSize * dtBytes;      // UB layout 行步距
  extParams.dstStride         = (target0Bytes - copyPadBytes) / 32;  // 32B 块数
  ```
- **关键不变量**：`paddedSize ≥ CeilAlign(ubSize, BS_INPUT)` 始终成立，故 `target0Bytes ≥ copyPadBytes`，dstStride ≥ 0 永远成立。
- **典型症状**：partial chunk 时输出按行错位 `(paddedSize − rLen)` 个元素的累计——与 #10 同源，但 #10 是 tilingdata 字段缺失（valid vs padded 双字段），#17 是 kernel 拿对了字段但用错位置。
- **出处**：design §11.4.3 partial chunk 几何 / §8.3.1 DataCopyPad 字段映射规律

---

## 通用教训

1. **VF 编程前先回查 [[ascendc-regbase-vf-programming]]**：约束容易忘（uint16_t / 无 if-else / 无类成员 / 无数组 / 最多 4 层循环）
2. **写 mask 前先在纸上列三段边界**（保留 / 写 / 不动），每段单独标注后再合并构造，不要直接套"清最后一个 block"等模糊目标
3. **跨类型转换场景下，函数签名必须同时携带"原始类型"和"操作类型"**，不要让调用方手动换算行宽传进来——容易漏算 cast 后的 block 边界变化
4. **决定用 mask 还是循环时，先估算单次 VL 的 lane 数**：fp32 一次 64 lane，多数边界清零场景一个 store 解决；循环只在跨多 VL 时才必要
5. **CopyIn / CopyOut / tmpBuf 处理三者配对检查**：改 CopyIn padding 行为时，立即查 CopyOut 是否对称丢弃 padding、ReduceSum 之前 tmpBuf 清零是否仍正确（pre-elewise 会破坏 CopyIn 时的 0）
6. **简写记号必须能反推**：UB pattern 用 `A0R0A1R1...` 这种编号形式，避免 `ARAR` 类无法与下标对应的歧义记号
7. **对齐参数加守卫**：所有 `FloorAlign` / `CeilAlign` 调用前问一遍"这里是不是已经全载、不需要对齐了？"，避免对齐操作把有效值打成 0
8. **同名字段承担两种语义是坑源**：发现某个变量在 "buffer 预算" 和 "数据形状" 两处都被引用时，立刻拆成两个变量，不要相信"反正都是 N 就行"
9. **valid 与 padded 必须分字段存**：`xxxFactor`（valid count）与 `xxxFactorAlign`（padded UB 行宽）是两份数据，不要用单一字段同时承担——A 端早就拆成 `aUbFactor / aUbFactorAlign`，R 端容易遗漏对称处理。判定标准：这个 factor 会被乘到 UB 行 stride / ReduceSum 内层 srcShape / `totalElems` 上吗？如果是、且对应轴可能是 burst tail，必须有 Align 版
10. **`DataCopyPad isPad=true` 的写入语义必须显式利用**：HW 把每个 burst 的 `[blockLen, CeilAlign(blockLen, 32B))` 范围按 `paddingValue` 填满。如果算子满足「`pre_elewise(paddingValue)` 在 fp32 视图下等于 `Reducer::identity`」（典型如 sum、sum+square、sum+abs、max[fp 类型] 等），这片 pad 区在 ReduceSum 前已经天然等价 identity，可以省去一段非对齐头的 `StoreUnAlign` 清零（即 ClearChunkExtensionVf 的 Fast path）。**新算子接入时先按这条性质查 [[reduce-normal-pattern-design]] §11.4.5 决策表，确定本算子的 `headLoops / extStart` VF 入参取值**，再决定 ClearChunkExtensionVf VF 外标量怎么算。判错会导致 UB 非对齐访问（StoreAlign 从非对齐起点访问）或污染 valid 数据。参 [[DataCopyPad_detail]] §6
11. **设计文档里的"一般够用 / 通常足够 / 大多够"是危险信号**：意味着作者也不确定边界、只是给了个直觉判断。读到这种 hedge 不能照抄"不写 check"，必须把它当成"作者欠的反例"——追到具体放大因子（如 BS 对齐 / 累乘形态），算出真实边界，再把约束写成硬 check 而不是注释。pitfalls #12 是典型：§5.3 "A 一般够用"让落地跳过 cacheBuf 钳制，结果 tail-A 深 pattern 翻车。设计文档里发现"一般够用"时也应同步改成"必须钳制"+反例
12. **VF / 函数形参被实现完全不读（含显式 `(void)param;` discard），必须当成接口设计与实现脱节的红色警报**：立刻两选一追问——
    - 调用方为何传？设计文档怎么说？
    - 实现为何不用？是有意（参数无用、应删）还是粘贴错误（应该用入参）？

    显式 `(void)` 比隐式不读更危险——它表示作者主动跳过、对参数语义不再负责。**比 #11 的"一般够用"信号更强**。

    典型反例：`ClearLastRPadVf(int64_t validR)` 形参 `validR` 在 VF 实现内被 `(void)validR;` 显式 discard，实现按类成员 `axisShape_[lastR]` 算；调用方 Phase A 配对处花心思算的 `MaxRLenOfPair(...)` 入参被完全无视。多 R 轴下 `validR == axisShape[LastR]` 恰好等价（巧合），单 R 轴 partial chunk 下 `validR != axisShape[LastR]` 立刻暴露 latent bug——reduce_euclidean_norm 真机 (64, 31, 64, 31) fp32 axes=[1,3] 复现。VF 已整体删除，落地参考保留给未来 Generic 算子。

    **review 第一问**："这个形参被读了吗？没被读，那是删它还是修实现？"——参 #14 元方法论。
13. **类成员的 default member init 不是"未初始化检测"的依据**：kernel 类（如 `EuclideanNormKernel`）里 `int64_t aBlkStart_ = 0;` 这种 in-class default value，语法上是初始化，**运行时 `Init()` 会无条件 overwrite**。所以"读到 0 就说明 Init 没跑过"这种推断是错的——Init 跑过、把它重新设成 0 也可能。

    **正用法**：要检测 Init 跑过没，加显式 `bool inited_ = false; Init() { ...; inited_ = true; }`；要保留"用户没传 → 默认值"语义，用 `optional` 或 sentinel 值（如 `INT64_MIN`），而不是 0。

    **反面教训**：曾经依赖"成员初始化为 0"判断某条路径没走，结果该路径走了但 reset 回 0，调试时被 default value 误导。
14. **review 元方法论：发现 kernel 与 design 不一致时，第一问 = "是设计漏写还是落地照抄了过时设计"**

    具体两选一：

    | 第一问的两个答案 | 处置 |
    |---|---|
    | "设计漏写"（design 里这部分被遗漏 / 简化掉了，kernel 因业务必须而展开）| 改 design 补全，kernel 不动 |
    | "落地照抄过时设计"（design 已迭代到新方案，kernel 还跟着旧设计写）| 改 kernel 跟进新设计，design 不动 |

    **不要回避问的过程**——一旦凭直觉判断"反正能跑就不管了"，过几个版本 design 与 kernel 就漂移成两份独立文档，互相找不到出处。

    **典型反例**：[[reduce-normal-pattern-design]] §11.4 已重写为 limited merge + shrunk paddedSize；kernel 仍用 ClearChunkExt + 全段 MergeTmpBuf + 固定 paddedSize（参 todo.md TODO 21）。这就是"落地照抄了过时设计"——design 是新的，kernel 是旧的，两边都对自己内部一致、但不互通。

    与 #12（形参被无视的红色警报）联动：#12 是接口层的不一致信号、#14 是文档 / 代码层的不一致信号；两者都要求 "停下来追问"，不能滑过去。
