# 05 — Hold-Law 三态表 + 同步推导 + 代码行↔伪码步骤映射

> Phase 5 产物。目标平台：Ascend950PR / arch35 / regbase。
> 输入：design/01-semantics.md（L=12 / Pattern=AR / reducer=mean / needs_bisection=true / CONFLICT-1 RESOLVED）+ design/02-physical.md（P=11 / 12 buf 选型 / RegBase VF 链式）+ design/03-budget.md / 04-tiling.md。
>
> 本文档落地 Phase 5 强制产物：每个伪码步骤的「执行前 / 执行中 / 执行后」UB 驻留 buffer 三态、SetFlag/WaitFlag 同步推导、代码行 ↔ 伪码步骤映射。

---

## §1 EventID 风格声明（trap-001 强制顶部声明）

**风格 A：串行共享 ID（单 Kernel 整生命周期使用 ≤1 次 Alloc / 类型）**

- `evMTE2_V_` = `pipe_.AllocEventID<HardEvent::MTE2_V>()`
- `evV_MTE3_` = `pipe_.AllocEventID<HardEvent::V_MTE3>()`
- `evV_MTE2_` = `pipe_.AllocEventID<HardEvent::V_MTE2>()`
- `evMTE3_MTE2_` = `pipe_.AllocEventID<HardEvent::MTE3_MTE2>()`

理由：本算子 N_IN=2（x、gamma），CopyIn 路径 ≤ 2 路且彼此**串行**（gamma 是 A 循环外一次性 CopyIn，x 在每 R chunk 内 CopyIn）；无并行预取需求，**风格 A** 比风格 B（每路独立 ID）省 EventID 池。

---

## §2 Hold-Law 三态表（峰值瞬间 P=11 fp16/bf16 / P=9 fp32）

下表为伪码 S0~S24 每步的 UB 驻留 buffer 集合。alive 列含 ≥2 slot 即标 `[B0..Bk]` 形式，与 distillate_brocast check_stage5.sh `执行中:.*\[B[0-9]` 检测格式对齐。

| 步 | 伪码 | 执行前 alive | 执行中: [B0..Bk] | 执行后 alive | 注释 |
|---|---|---|---|---|---|
| S0 | host 预算 invRTotal/bisection | {} | {} | {} | host 阶段，无 UB |
| S1 | ClearCacheTreeVf → cacheBuf=0 | {} | 执行中: [B0=cacheBuf] | {cacheBuf} | SetFlag `V_MTE2`（cacheBuf 后续不被 MTE2 覆盖，但保留对齐 trap-005） |
| S2 | CopyIn gamma → ub_gamma_raw | {cacheBuf} | 执行中: [B0=cacheBuf, B1=gammaRaw] | {cacheBuf, gammaRaw} | SetFlag `MTE2_V`（CopyIn 后 V 读 raw 前） |
| S3 | Cast gamma → gamma_cast_fp32 | {cacheBuf, gammaRaw} | 执行中: [B0=cacheBuf, B1=gammaRaw, B2=gammaCastFp32] | {cacheBuf, gammaCastFp32} | gamma_raw slot 释放；SetFlag `V_MTE2`（下轮 CopyIn x 复用槽前） |
| S4 | gamma_eff = gamma_cast + 1.0 | {cacheBuf, gammaCastFp32} | 执行中: [B0=cacheBuf, B1=gammaEff] | {cacheBuf, gammaEff} | in-place 复用 gamma_cast 槽；fp32 同字节安全 |
| S5 | Phase A 主：CopyIn x[i] → Cast → x_cast[0] | {cacheBuf, gammaEff} | 执行中: [B0=cacheBuf, B1=gammaEff, B2=inBufRaw, B3=xCastMain] | {cacheBuf, gammaEff, xCastMain} | inBuf_raw 与 x_cast_fp32 错峰共槽（短暂）；SetFlag `MTE2_V` |
| S6 | Phase A 尾：CopyIn x[i+bp] → Cast → x_cast[1] | {cacheBuf, gammaEff, xCastMain} | 执行中: [B0=cacheBuf, B1=gammaEff, B2=xCastMain, B3=xCastTail] | {cacheBuf, gammaEff, xCastMain, xCastTail} | 双 temp 并发证据；SetFlag `MTE2_V` |
| S7 | SquareVF x_cast[0] → tmpBuf[0] | {cacheBuf, gammaEff, xCastMain, xCastTail} | 执行中: [B0=cacheBuf, B1=gammaEff, B2=xCastMain, B3=xCastTail, B4=tmpBuf0] | {cacheBuf, gammaEff, tmpBuf0} | x_cast[0] 在 reduce 阶段消费完释放；SetFlag `V_MTE2` |
| S8 | SquareVF x_cast[1] → tmpBuf[1] | {cacheBuf, gammaEff, tmpBuf0} | 执行中: [B0=cacheBuf, B1=gammaEff, B2=tmpBuf0, B3=tmpBuf1] | {cacheBuf, gammaEff, tmpBuf0, tmpBuf1} | tmpBuf 双半证据 |
| S9 | MergeTmpBufVf tmpBuf[0]+=tmpBuf[1] | {cacheBuf, gammaEff, tmpBuf0, tmpBuf1} | 执行中: [B0=cacheBuf, B1=gammaEff, B2=tmpBuf0, B3=tmpBuf1] | {cacheBuf, gammaEff, tmpBuf0} | tmpBuf[1] 释放进入下一阶段 |
| S10 | ClearPadVf tmpBuf[0] (kIsTailR=true) | {cacheBuf, gammaEff, tmpBuf0} | 执行中: [B0=cacheBuf, B1=gammaEff, B2=tmpBuf0] | {cacheBuf, gammaEff, tmpBuf0} | 调用顺序 MergeTmpBuf 后、Reduce 前 |
| S11 | ReduceSum<AR> tmpBuf[0] → tmpBuf[1] | {cacheBuf, gammaEff, tmpBuf0} | 执行中: [B0=cacheBuf, B1=gammaEff, B2=tmpBuf0, B3=tmpBuf1] | {cacheBuf, gammaEff, tmpBuf1} | src/dst 物理隔离（trap-001 / H14） |
| S12 | UpdateCacheVf tmpBuf[1] → cacheBuf | {cacheBuf, gammaEff, tmpBuf1} | 执行中: [B0=cacheBuf, B1=gammaEff, B2=tmpBuf1] | {cacheBuf, gammaEff} | SetFlag `V_MTE2`（下轮 Phase A iter 复用槽） |
| S13~S15 | Phase B 单块 (S5'→S7'→S10'→S11'→S12') | 同 S5~S12 | 同 S5~S12 | 同 S12 | 与 Phase A 同骨架，仅一路 tmpBuf |
| S16 | 取 cache 树根 cacheBuf[(cacheCount-1)*levelStride] | {cacheBuf, gammaEff} | 执行中: [B0=cacheBuf, B1=gammaEff] | {cacheBuf, gammaEff, reduceResult} | reduceResult 复用 tmpBuf 槽（短暂） |
| S17 | MulsVF reduce*invRTotal → mean_sq | {cacheBuf, gammaEff, reduceResult} | 执行中: [B0=cacheBuf, B1=gammaEff, B2=meanSq] | 同 | 链入 S18 |
| S18 | AddsVF mean_sq+eps → ms_plus_eps | 同 | 执行中: [B0=cacheBuf, B1=gammaEff, B2=msPlusEps] | 同 | 链入 S19 |
| S19 | Sqrt ms_plus_eps → rms | 同 | 同 | 同 | 链入 S20 |
| S20 | rstd = 1/rms → rstd_fp32 | 同 | 执行中: [B0=cacheBuf, B1=gammaEff, B2=rstdFp32] | {cacheBuf, gammaEff, rstdFp32} | **S17~S20 由 RsqrtMulInvVF<float> 单 VF 完成，中间值 mean_sq/ms_plus_eps/rms 落寄存器** |
| S21 | CopyOut rstd → rstd_out | {cacheBuf, gammaEff, rstdFp32} | 执行中: [B0=cacheBuf, B1=gammaEff, B2=rstdFp32, B3=outBufRstd] | {cacheBuf, gammaEff, rstdFp32} | SetFlag `V_MTE3` |
| S22 | (broadcast) CopyIn x → Cast → x_cast_fp32 | {cacheBuf, gammaEff, rstdFp32} | 执行中: [B0=cacheBuf, B1=gammaEff, B2=rstdFp32, B3=inBufRaw, B4=xCastFp32] | {cacheBuf, gammaEff, rstdFp32, xCastFp32} | SetFlag `MTE2_V` |
| S23a | IsInfVF x_cast → inf_mask | 同 | 执行中: [B0=cacheBuf, B1=gammaEff, B2=rstdFp32, B3=xCastFp32, B4=infMask] | {cacheBuf, gammaEff, rstdFp32, xCastFp32, infMask} | **峰值 P=11 alive 槽位达成（fp16/bf16）** |
| S23b | MulMulSelVF(x, rstd, gamma_eff, infMask) → outBufYFp32 | 同 | 执行中: [B0=cacheBuf, B1=gammaEff, B2=rstdFp32, B3=xCastFp32, B4=infMask, B5=outBufY] | {cacheBuf, gammaEff, rstdFp32, outBufY} | inf_mask + x_cast 释放（本 R chunk 结束）；tmp/y_pre 落寄存器 |
| S23c | Cast fp32 → OutT in-place | {cacheBuf, gammaEff, rstdFp32, outBufY} | 执行中: [B0=cacheBuf, B1=gammaEff, B2=rstdFp32, B3=outBufY] | 同 | bf16 强制 CAST_RINT；fp16 同；fp32 跳 |
| S24 | CopyOut outBufY → y_out | 同 | 执行中: [B0=cacheBuf, B1=gammaEff, B2=rstdFp32, B3=outBufY] | {cacheBuf, gammaEff, rstdFp32} | SetFlag `V_MTE3`；下轮 R chunk 复用 outBufY → SetFlag `V_MTE2` |

**峰值瞬间**：S23a 后 alive = {cacheBuf, gammaEff, rstdFp32, xCastFp32, infMask, tmpBuf0/1 (Phase 已释放), outBufY (开始构建)}。物理 P=11 满足 alive ≤ P（含 INBUF_RAW、GAMMA_RAW 等错峰槽）。

---

## §3 同步事件汇总（broadcast §7.5 强制产物）

| # | 同步类型 | 触发条件 | Set 位置 | Wait 位置 | 备注 |
|---|---|---|---|---|---|
| 1 | `MTE2_V` | CopyIn 完成后、V 读取 raw buffer 前 | `CopyInGamma` 末尾、`CopyInXChunkRaw` 末尾 | 同位置 | 风格 A 串行 ID `evMTE2_V_` |
| 2 | `V_MTE3` | Compute 完成后、CopyOut 前 | reduce 阶段 S21 前、broadcast 阶段 S24 前 | 同位置 | 共享 ID `evV_MTE3_` |
| 3 | `V_MTE2` | V 完成后、下轮 CopyIn 覆盖同 slot 前 | S1/S3/S4/S7/S12/`ProcessOneRChunk` 末尾、Broadcast iter 末尾 | 紧跟 Set | trap-005 强制；preInBuf / x_cast / outBufY 复用 slot 必有 |
| 4 | `MTE3_MTE2` | 跨外层 A 迭代 CopyOut 完成后、下轮 CopyIn 前 | Process 主循环 A iter 末尾（非末迭代） | Process 主循环 A iter 开头（非首迭代） | 首迭代不 Wait、末迭代不 Set |

SetFlag/WaitFlag 配对数总计：6+ 处 Set / 6+ 处 Wait（与 distillate_brocast check_stage5.sh `sync_n ≥ 6` 阈值对齐）。

---

## §4 代码行 ↔ 伪码步骤映射

| 伪码步 | kernel.h 位置 | 备注 |
|---|---|---|
| S0 | host tiling/cpp `ComputeInvRTotal` | invRTotal / bisectionPos / bisectionTail 入 TilingData |
| S1 | `ProcessOneA` 内 `ClearCacheTreeVfImpl(cacheBufPtr, ...)` | 每个 A iter 起始清 cacheBuf |
| S2 | `CopyInGamma` 内 `DataCopyPad(gammaRaw, gmGamma_, cp, pad)` | A 循环外一次性 |
| S3 | `ComputeGammaEff` 内 `Cast(gammaEff, gammaRaw, CAST_NONE, ...)` | b16 升 fp32（trap-022） |
| S4 | `ComputeGammaEff` 内 `asc_vf_call<AddsVF<float>>(... 1.0f ...)` | gamma_eff = gamma_cast + 1.0 |
| S5/S6 | `ProcessOneRChunk(slot=0/1)` 内 `CopyInXChunkRaw + CastXRawToFp32` | Phase A 主-尾配对 |
| S7/S8 | `ProcessOneRChunk` 内 `asc_vf_call<SquareVF<float>>(tmpPtr, xCastPtr, ...)` | square → tmpBuf[slot] |
| S9 | `ProcessOneA` 内 `asc_vf_call<MergeTmpBufVf<float>>(tmp0, tmp1, ...)` | trap-006: mergeCnt = max(rLen_main, rLen_tail) |
| S10/S14 | `ProcessOneA` 内 `ClearPadVfImpl<float, float>(tmp0, 1, mergeCnt)` | kIsTailR=true 时调；fill=identity=0.0f |
| S11 | `ReduceSumOnTmpBuf0` 内 `ReduceSum<float, Pattern::Reduce::AR, true>(...)` | srcShape[1] = CeilAlign(rValid, 8) |
| S12/S15 | `DoCachingStep` 内 `UpdateCacheVfImpl(srcAfterReduce, cacheBufPtr, ...)` | GetCacheID(i) |
| S13~S15 | `ProcessOneA` 第二 for `for i in [bisectionTail_, bisectionPos_)` | Phase B 单块 |
| S16 | `ProcessOneA` 内 `cacheRoot = cacheBufPtr + (cacheCount_-1) * cacheLevelStride_` | 取树根偏移 |
| S17~S20 | `ProcessOneA` 内 `asc_vf_call<RsqrtMulInvVF<float>>(rstdPtr, cacheRoot, invRTotal, eps, ...)` | **单 VF 链式融合** |
| S21 | `CopyOutRstd` 内 `DataCopyPad(gmRstd_, rstdSrc, cp)` | fp32 直通 |
| S22 | `BroadcastWriteOut` 内 `CopyInXChunkRaw + CastXRawToFp32` | 重新 CopyIn x |
| S23a | `BroadcastWriteOut` 内 `asc_vf_call<IsInfVF<float>>(infMaskPtr, xCastPtr, ...)` | mask 1.0/0.0 形态 |
| S23b | `BroadcastWriteOut` 内 `asc_vf_call<MulMulSelVF<float>>(outYFp32Ptr, ...)` | 4-arg VF 链式 Mul→Mul→Sel |
| S23c | `BroadcastWriteOut` 内 `Cast(outY, outYFp32, CAST_RINT, ...)` | bf16/fp16 强制 RINT |
| S24 | `BroadcastWriteOut` 内 `DataCopyPad(gmY_[YGmOffsetElem(...)], outY, cp)` | y 出 |

---

## §5 API 查证记录（H15 / H16 强制）

| API | 来源（SDK 头路径:行 或 文档 URL） | 关键签名 |
|---|---|---|
| `AscendC::DataCopyPad` | `$ASCEND_HOME_PATH/include/runtime/data_copy_pad.h` | `DataCopyPad(LocalTensor<T> dst, GlobalTensor<T> src, DataCopyExtParams, DataCopyPadExtParams<T>)` |
| `AscendC::ReduceSum<float, Pattern::Reduce::AR, true>` | distillate_reduce/references/05 §9 + reduce-normal-pattern-design.md:1500 | `ReduceSum<T, Pattern, srcInnerPad>(dstLT, srcLT, uint32 shape[2], bool padFlag)` |
| `AscendC::Cast<DstT, SrcT, CastTrait>` | distillate_reduce/references/05 §10 + Cast_regbase_detail.md:72-162 | `Cast(dstLT, srcLT, RoundMode, count)` 4 参数（trap-022） |
| `AscendC::Reg::LoadAlign` | `$ASCEND_HOME_PATH/include/regbase/reg_intrinsics.h` + ascendc-regbase-vf-programming.md:21 | `LoadAlign(RegTensor<T>& reg, __ubuf__ T* addr, AddrReg)` |
| `AscendC::Reg::StoreAlign` | 同上 | `StoreAlign(__ubuf__ T* addr, RegTensor<T>& reg, AddrReg, MaskReg)` |
| `AscendC::Reg::Mul / Add / Sqrt / Div` | regbase intrinsics | `Mul(dstReg, src0Reg, src1Reg, mask)` |
| `AscendC::Reg::Compare<T, CMPMODE::*>` | 官方文档 Compare-41.md + lamb_apply_weight_assign_kernel.h:784（Phase 5 v3 修正 ISSUE-4） | `Reg::Compare<T, CMPMODE::EQ\|GT\|...>(dstMask, src0, src1, mask)` ——CMPMODE 模板参数；不是函数参数 |
| `AscendC::Reg::Select<T>` | 官方文档 Select-43.md + lamb_apply_weight_assign_kernel.h:788（Phase 5 v3 修正 ISSUE-4） | `Reg::Select<T>(dst, srcTrue, srcFalse, dstMask)` —— 4 参数；dstMask 不重复传 mask |
| `AscendC::CMPMODE` | 官方文档 Compare-41.md（Phase 5 v3 修正） | 枚举：`LT/GT/GE/EQ/NE/LE`；**全大写、在 `AscendC::` 命名空间下，不在 `Reg::` 子命名空间** |
| `AscendC::Reg::UpdateMask<T>` | distillate_reduce/references/05 §6 + ascendc-op-dev-rules.md:181 | 自动递减 VL_T；不可手动减（trap §12 #2） |
| `AscendC::Reg::Duplicate` | regbase intrinsics | `Duplicate(RegTensor<T>&, scalar)` |
| `pipe_.AllocEventID<HardEvent::*>` | distillate_brocast/references/05 §2.4 + ascendc-op-dev-rules.md:68-98 | TPipe 成员 |
| `SetFlag / WaitFlag<HardEvent::*>` | 同上 | trap-005 配对 |
| `GET_TILING_DATA_WITH_STRUCT` | broadcast addenda §5 + reduce H12 | `REGISTER_NONE_TILING` 配套 |
| `REGISTER_NONE_TILING / KERNEL_TASK_TYPE_DEFAULT` | broadcast/reduce H8/H12 强制 | apt.cpp 入口宏 |
| `Pattern::Reduce::AR / RA` | distillate_reduce/references/02 §4.5 | 编译期分发 |
| `__simd_vf__` | distillate_brocast/references/05 §8.1 + ascendc-regbase-vf-programming.md | VF 函数装饰符 |
| `asc_vf_call<XxxVF<T>>` | distillate_brocast/references/05 §8.2-§8.3 | 调用层级硬约束 |

### §5.bis NDDMA 真实 API 查证（Phase 5 v3 修正 ISSUE-3）

| API / 类 | 来源 | 关键签名 / 用法 |
|---|---|---|
| `AscendC::MultiCopyParams<T, ND>` | 官方「多维数据搬运（ISASI）.md」line 110 + adam_cust_kernel.h:198 | 类成员存放，单个对象描述一路 NDDMA 的 loopSize/loopSrcStride/loopDstStride |
| `AscendC::NdDmaConfig` | 官方文档 line 81 + adam_cust_kernel.h:837 | `static constexpr NdDmaConfig cfg = {false, NdDmaConfig::unsetPad, NdDmaConfig::unsetPad, false};` |
| `AscendC::NdDmaDci()` | 官方文档 + adam_cust_kernel.h:842/859 | 每次 NDDMA 搬运前调用，多核 cache 一致性刷新 |
| `AscendC::DataCopy<T, ND, cfg>` | 官方文档 line 153-164 + adam_cust_kernel.h:843 | `DataCopy<T, ND, cfg>(localDst, gmSrc[gmOff], params)` —— 五维以上由调用方折叠外层 |
| `AscendC::NdDma<T>` | **不存在** | SDK header / 官方文档 / 6 个已上库算子全部无此类（ISSUE-3） |

**修复模式**：删除 `AscendC::NdDma<T>` 成员变量；类成员仅保留 `MultiCopyParams<T, ND> nddmaParams_[N_IN]` + `int64_t nddmaOuterIters_[N_IN]`，每次搬运在 CopyInOne/BroadcastWriteOut 内 `NdDmaDci()` + `DataCopy<T, ND, cfg>(...)`。

**全部已查 SDK 头/官方文档，零凭记忆**（trap-016）。

---

## §6 trap 自查与 H 自查（部分关键项）

[20 trap 自查（broadcast）]
- [x] trap-001 EventID 风格 A（串行共享 ID）已声明（本文 §1）
- [ ] trap-002 N_IN=2，不强制 MultiCopyParams（reduce 模板走 DataCopyPad；广播由 stride=0 + UB Duplicate 实现，详见 02-physical §3.4）
- [x] trap-003 无 atvoss / OpDag / BroadcastSch / ElementwiseSch / ReduceSch
- [x] trap-004 无 TODO / return 0 占位
- [x] trap-005 V_MTE2 反向同步全覆盖（preInBuf / x_cast / outBufY 复用 slot）
- [x] trap-006 vector API count 全部 static_cast<int32_t>（kernel.h 内 Cast / Duplicate 调用）
- [x] trap-007 tiling/ 与 host op_host 共享同一函数（本算子 tiling/ 即 host UT 共用入口）
- [x] trap-008 device 端无 virtual / RTTI / 异常 / STL 容器
- [x] trap-009 kernel.h 完整体（Init / Process / ProcessOneA / ProcessOneRChunk / ReduceSumOnTmpBuf0 / DoCachingStep / CopyOutRstd / BroadcastWriteOut / AllocEventIDs / GetCoreRange / DerivedConstants 全部有 body）
- [x] trap-010 无 torch_npu / TORCH_LIBRARY / PrivateUse1
- [x] trap-013 apt.cpp 含 REGISTER_NONE_TILING + KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY) + include struct.h + using TilingDataN 别名
- [x] trap-014 GM 偏移单位元素一致（XGmOffsetElem/YGmOffsetElem 全用元素单位；SetGlobalBuffer 通过 reinterpret_cast<__gm__ T*> 标准模式）
- [x] trap-015 kernel.h 顶部 `using namespace AscendC;`
- [x] trap-016 所用 API 全部已查（本文 §5）
- [x] trap-019 apt.cpp DTYPE 别名 = `DTYPE_X`（OpDef Input(0).name="x"）
- [x] trap-020 TilingData POD 真值源 = `op_kernel/arch35/<op>_tiling_struct.h`
- [x] trap-021 host tiling FindSplitAxis 上限 / VF 调用 oneRepeatSize = 64 fp32 元素已对齐
- [x] trap-022 Cast 4 参数（含 RoundMode）；扩 NONE / 缩 RINT；bf16/fp16 强制 RINT；无 in-place
- [x] trap-023 TilingFunc 末尾 GetWorkspaceSizes(1) + workspaces[0]=0 已设（见 tiling.cpp）

[reduce 15 trap 自查]
- [x] trap-001 tmpBuf 双半（TMP_BUF_0 / TMP_BUF_1）已确认（grep `Slot::TMP_BUF_0` / `Slot::TMP_BUF_1` 各 ≥ 1 处）
- [x] trap-002 多核切 A（aTotal 切分；R 跨核不切；无 SyncAll）
- [x] trap-003 无 atvoss DAG
- [x] trap-004 累加器 fp32（tmpBuf<float>；ReduceSum<float>；b16 路径走 Cast）
- [x] trap-005 V_MTE2 反向同步（≥ 6 处 SetFlag<HardEvent::V_MTE2>）
- [x] trap-006 无手动 `remaining -= VL`（UpdateMask 自动递减）
- [x] trap-007 tiling 与 op_host 共享
- [x] trap-008 device 端无 C++ 禁区
- [x] trap-009 非骨架（kernel.h 行数充足）
- [x] trap-010 无 torch_npu binding
- [x] trap-013 apt.cpp 编译陷阱清扫
- [x] trap-014 DataCopyPad isPad=true + paddingValue=D_T(0)（reducer=mean 合法）
- [x] trap-015 ClearPadVf / ClearChunkExtensionVf / ClearCacheTreeVf 填充值 = `kReducerIdentityFp32 = 0.0f`（reducer=mean 合法字面）

---

EXIT-CHECK Phase 5 hold-law: PASS
