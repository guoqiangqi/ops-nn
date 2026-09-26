# DuaQuantizeAddLayerNorm arch35 — 待办（PR #11125 review 挂起项）

本文件记录 PR #11125 review 中未在 review 修复轮落地的意见（含「已决」与「待办」）。
每条含：问题、现状/证据、结论、后续怎么改。

> 已决：
> - 意见 5（epsilon 校验）：按方案 B 处理——删除 arch35 的 `eps > 0` 值域校验，与 arch22 口径一致
>   （attr 默认 1e-5 直接透传，`var+eps<=0` 的 inf/NaN 由用户承担）。
> - 意见 14（EMPTY_R / 空 R 支持）：**不采纳该意见，维持现状**——arch35 继续由 host 的 `W > 0`
>   硬校验拒收 W==0，EMPTY_R 保持不可达；详见文末「## 3」。

---

## 1. tiling 抬高 rUbFactorAlign 规避 kernel ReduceSum 缺陷（review 意见 8）

**意见**：`ComputeRUbFactor` 里为绕开 ReduceSum 在 `dimR < vlSize/2 (=32)` 时走 GroupReduce 分支的
dst 契约问题，把 `rUbFactorAlign` 抬到 32（并另有一处抬到 32B 对齐）。该 tiling hack 有正常 case 被拒、
UB 越界风险；根因应在 kernel 侧修，而不是 tiling 侧规避。若尾轴 R=2 会不会有问题？

**现状与证据**：
- arch35 现状：`dua_quantize_add_layer_norm_tiling_arch35.cpp` 中
  `if (isBurstTailR) { if (rUbFactorAlign < kRedMinDimR) rUbFactorAlign = kRedMinDimR; if (超预算) return GRAPH_FAILED; }`。
  `kRedMinDimR = vectorSize/4/2 = 32`。
- 根因：高阶 `ReduceSum<float, AR>` 在 `dimR < 32` 时改走 GroupReduce 分支（dst 一次融合 8 个 A 行、
  写 8 个值），而本 kernel 的 mu/rstd 消费者（VF6/VF7/VF10）按「每行一标量」读，导致 mu/rstd 错位。
- 「正常 case 被拒」成立：抬高后超 `rAlignMax` 直接 `GRAPH_FAILED`，没有回退（缩 aUbFactor 重算 /
  改 R 切分本可救回）；而「UB 越界」在当前代码中未能定位具体路径——抬高后预算有重校，且
  `ComputeUbSizes` 在抬高之后才计算，11+2 槽与 kernel 分配一致；但抬高使 UB 占用按 32/rUbFactor
  放大、与槽位计数强耦合，属脆弱设计，风险判断可接受。
- R=2：当前被抬高到 32 恰好兜住（pad 清零后 ReduceSum 形状为 32，不触发 GroupReduce）；一旦抬高
  被预算拒绝或删除，R=2 及所有 R<32 会直接踩上述 dst 契约问题。

**为什么本轮不改**：需要先详细讨论根因与 kernel 修法（涉及 RegBase VF 布局、ReduceSum API 契约、
是否保留 pad 抬高），改动面大且有精度回归风险，不适合在 review 修复轮完成。

**后续怎么改（建议）**：
1. kernel 侧修根因，二选一：
   - 显式处理 GroupReduce 分支的 dst 布局（按 8 行融合写回，或调用方按该契约读取）；或
   - 改用「每行一值」的 reduce 形态/参数，使 dst 契约与 mu/rstd 消费者一致。
2. kernel 修好后删除/弱化 tiling 的 `kRedMinDimR` 抬高；32B 槽位对齐（输出 int8 行距）若仍是
   MTE3 所需，可保留并单独论证。
3. 过渡期若保留抬高，超预算时应回退（缩 aUbFactor 重算或改 R 切分），不要直接 `GRAPH_FAILED`。
4. 补 `R=2/8/16/31/32/33`（fp16/bf16/fp32，aUbFactor 1 与 >1）的精度用例。

---

## 2. ProcessOneRChunk 不符合 reduction 基础范式（review 意见 13）

**意见**：base 的两个 `ProcessOneRChunk`（pass1 sum 遍 / pass2 sumsq 遍）在函数内直接做 ReduceSum，
不符合 reduction 基础范式。范式要求：每个 `ProcessOneRChunk` 内不做 reduce；bisection 的 for 循环
先 Merge 主尾块，再 ReduceSum，再 DoCaching。group 模板同样存在。

**现状与证据**：
- arch35 现状（`op_kernel/arch35/dua_quantize_add_layer_norm_base.h`）：
  `ProcessOneRChunk` 内 CopyIn+PreElewise 后直接 `ReduceSum`（main→cache 槽、tail→rstdBuf_），
  再用 `AccumIntoImpl` 把 tail 结果累加进 cache 槽；循环里只调 `DoCachingVf`。
- group（`dua_quantize_add_layer_norm_group.h` Phase1/Phase2）同样是 reduce-then-accumulate。
- 范式参照：`norm/lp_norm_reduce/op_kernel/arch35/lp_norm_reduce_base.h` 的循环
  （`ProcessOneRChunk`（仅 CopyIn+PreElewise+pad 清零）→ `MergeTmpBufVf` 主尾合并 →
  `ReduceChunk` → `DoCachingVf`）。
- 数学上 `reduce(main) + reduce(tail) == reduce(merge(main, tail))`，所以当前写法不是必现功能错误；
  但偏离范式带来额外 `AccumIntoImpl`/scratch、reduce 输入是 partial chunk（依赖 pad 清零正确），
  且 reduce 的 dst 契约问题散落在 chunk 内，不利于统一修复（与第 2 条相关）。

**为什么本轮不改**：重构会改变 fp32 求和顺序，需要重跑全部 golden 容差；且与第 2 条的 kernel
根因修复耦合，建议合并为一次 kernel 重构。

**后续怎么改（建议）**：
1. base：`ProcessOneRChunk` 只保留 CopyIn + PreElewise + pad 清零（写 preRes/preResTail）；
   循环内改为 `MergeTmpBufVf(preRes, preResTail)` → `ReduceChunk(cacheID)` → `DoCachingVf(cacheID)`。
2. group：Phase1/Phase2 按同一范式改造（主尾先 merge 再 reduce）。
3. 重构后重跑 golden 容差与 `R<32` 边界用例；确认与第 2 条修复不冲突。

---

## 3. EMPTY_R 可达性与空 R 支持（review 意见 14）—— 已决：维持现状，不采纳

**意见**：`dua_quantize_add_layer_norm_empty.h` 注释称 EMPTY_R 不可达——为什么？若 arch22 支持空 R，
arch35 也要支持。

**决定**：不采纳该意见，本轮及后续维持现状——arch35 继续由 host `CheckSupported` 的 `W > 0`
硬校验拒收 W==0，不新增空 R 路由（EMPTY_R 保持不可达）。若未来产品明确要求 W==0 合法，再按下文方案实施。

**证据链（arch22 是否支持空 R）**：
- **没有专门支持**（强证据）：arch22 只有 `TILING_BASE=1000` / `TILING_MUL_MODE=1001` 两个 tiling key，
  kernel 只实例化 `KernelDuaQuantizeAddLayerNormSingleRow`（`op_kernel/dua_quantize_add_layer_norm.cpp`），
  没有空 tensor 分支；arch22 UT 只覆盖 `1024×1×11264`，无 0 维用例，也无 golden/reference 覆盖。
- **A==0**：host 不拒绝，且不会除零——`CEIL_DIV` 有 `y>0` 保护
  （`op_host/arch22/..._tiling.cpp:32-45`）：`numRow=0 → nlFirstDimPerCore=0 → numCore=0`；
  kernel 中 `block_idx != numCore-1` 因无符号下溢恒真，`rowWork = nlFirstDimPerCore = 0`，循环不执行
  （`SetBlockDim(0)` 的框架语义未验证）。
- **W==0（空 R）**：host 不拒绝（`CheckUbLimit` 对 numCol=0 算得 `ubRequired=0` 通过），
  `SetTilingData` 在 `numLastDim==0` 时提前 return。kernel 大概率静默空转而非崩溃：
  `InitBuffer(..., 0)` 的 `len>0` 断言只在 `ASCENDC_CPU_DEBUG` 生效，release 下 `ASCENDC_DEBUG_ASSERT`
  为空宏（`asc/impl/basic_api/kernel_log.h:442-445`）；逐行 `DataCopyPad(blockLen=0)`、
  `ReduceSum(count=0)`、零长度 `Muls/Adds`，且 AscendC 的 GM 长度检查对 `blockLen==0` 直接返回 0
  （`asc/impl/basic_api/kernel_utils_base.h:318/339`）；输出 `[A,0]` 本来 0 元素、无需写入。
  但零长度搬运/归约的硬件语义无官方保证，且从未测试。
- 更正两条此前的错误论据：① 不是"`aveNum` 等字段不写导致语义未定义"——`aveNum` 在 W==0 时
  唯一消费点是零长度 `Muls`，而 `colMoveCnt/colTail/firstDimPerTime/lastDimPerTime/rowStep/rowTail_`
  在 single-row kernel 里只赋值、从不使用；② arch22 A==0 不会除零。
- 结论：arch22 **未实现、未测试**空 R；host 不拒绝、kernel 大概率静默 no-op。既不能称"支持"，
  也不能断言"会挂"。

**arch35 现状与不能简单放行的原因**：
- arch35 新增了 EMPTY_A（前导维 A==0 → empty，tilingKey=2，`usedCoreNum=0` 空转）；W==0 被
  `CheckSupported` 的 `W > 0` 硬校验拒收，故 EMPTY_R 不可达。`empty.h` 注释的「输出保留 R 轴，
  W==0 无输出条目」不是准确原因（A==0 同样让输出 0 元素，却走了 EMPTY_A），准确原因是 host 硬校验。
- 若只是删掉 `W > 0` 校验，`ComputeRUbFactor` 末尾 `v.rLoopCntTotal = (rDim + rUbFactor - 1) / rUbFactor`
  在 W==0 时 `rUbFactor` 被 `if (rUb > pp.rDim) rUb = pp.rDim` 归 0 → 整数除零。要支持必须显式加路由。

**后续若产品要求支持 W==0 的改法（当前不实施）**：
1. host 把 W==0 路由到 empty（复用 EMPTY_R 或沿用 EMPTY_A，两者对本算子都是空转），输出 0 元素无需写入。
2. 在 `ComputeRUbFactor`/`ComputeAUbFactor` 之前短路，避免 rUbFactor=0 除零。
3. 补 W==0 与 A==0 的 tiling/精度用例（A==0 arch22 也无覆盖）。
4. 顺带把 `empty.h`/`struct.h`/`tiling_data.h` 中 EMPTY_R 相关注释按上述准确原因更新。
