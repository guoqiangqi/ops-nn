# 02 — Pseudo Code（三段伪代码门禁）

> Phase 5 强制产物。承接 02-physical.md §2 计算流伪码 S0~S24；
> 本文档按 distillate_brocast/references/02 §7 三段格式重排，覆盖：
>
> - §7-a Init 段伪代码（含 SetGlobalBuffer / InitBuffer / AllocEventID）
> - §7-b Process 主循环伪代码（含 Phase A/B + post-elewise + broadcast）
> - §7-c CopyOut 段伪代码（含 V_MTE3 / MTE3_MTE2 同步）
>
> 三态注释格式 `执行中:.*[B0..Bk]` 与 check_stage5.sh §5.3.bis grep 对齐；
> SetFlag / WaitFlag 调用密度 ≥ 6 处。

---

## §7-a Init 段伪代码

```text
function GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::Init(ins, outs, td):
    # === GM 通道 ===
    gmX_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T_X*>(ins[0]))
    gmGamma_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T_X*>(ins[1]))
    gmY_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T_X*>(outs[0]))
    gmRstd_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outs[1]))

    # === per_buf_elems 选定（fp32 路径 6784；b16 路径 5568） ===
    if sizeof(D_T_X) == 4: perBufElems_ = 6784
    else:                   perBufElems_ = 5568

    # === InitBuffer × P=11 槽（02-physical §1.2 选型表） ===
    pipe_.InitBuffer(buf_[INBUF_RAW],   perBufElems_ * sizeof(D_T_X))
    pipe_.InitBuffer(buf_[X_CAST_FP32], perBufElems_ * 4)
    pipe_.InitBuffer(buf_[GAMMA_RAW],   perBufElems_ * sizeof(D_T_X))
    pipe_.InitBuffer(buf_[GAMMA_EFF],   perBufElems_ * 4)
    pipe_.InitBuffer(buf_[TMP_BUF_0],   perBufElems_ * 4)
    pipe_.InitBuffer(buf_[TMP_BUF_1],   perBufElems_ * 4)
    pipe_.InitBuffer(buf_[CACHE_BUF],   16384)               # 16 KB 两路通用
    pipe_.InitBuffer(buf_[RSTD_FP32],   perBufElems_ * 4)
    pipe_.InitBuffer(buf_[INF_MASK],    perBufElems_ * 4)
    pipe_.InitBuffer(buf_[OUTBUF_Y],    perBufElems_ * sizeof(D_T_X))
    pipe_.InitBuffer(buf_[OUTBUF_RSTD], perBufElems_ * 4)

    # === EventID 分配（trap-001 风格 A） ===
    evMTE2_V_    = pipe_.AllocEventID<HardEvent::MTE2_V>()
    evV_MTE3_    = pipe_.AllocEventID<HardEvent::V_MTE3>()
    evV_MTE2_    = pipe_.AllocEventID<HardEvent::V_MTE2>()
    evMTE3_MTE2_ = pipe_.AllocEventID<HardEvent::MTE3_MTE2>()

    # === 多核 A 切分 ===
    GetCoreRange(GetBlockIdx(), coreStartA_, coreEndA_)

    # === 派生常量（cacheCount / bisectionPos / bisectionTail / invRTotalFp_ / epsilonFp_） ===
    dimAAlign_        = 1
    cacheLevelStride_ = CeilAlign(dimAAlign_, 8 fp32-lane) = 8
    bisectionPos_     = FindNearestPower2(td_->rLoopCntTotal)
    bisectionTail_    = td_->rLoopCntTotal - bisectionPos_
    cacheCount_       = CalLog2(bisectionPos_) + 1
    invRTotalFp_      = bit_cast<float>(td_->invRTotal)
    epsilonFp_        = bit_cast<float>(td_->epsilon)
```

执行中: [B0=gmX_, B1=gmGamma_, B2=gmY_, B3=gmRstd_, B4=buf_[INBUF_RAW]..buf_[OUTBUF_RSTD], B5=eventIDs]

> Init 段无 SetFlag / WaitFlag（同步在 Process 段开始）。

---

## §7-b Process 主循环伪代码

```text
function GemmaRmsNormCustKernel::Process():
    if td_->isEmptyA != 0: return       # EMPTY_A fast-return（02-physical §5）

    CopyInGamma()                       # 一次性 CopyIn gamma 整图
        # 执行中: [B0=cacheBuf, B1=gammaRaw]
        SetFlag<HardEvent::MTE2_V>(evMTE2_V_)
        WaitFlag<HardEvent::MTE2_V>(evMTE2_V_)
    ComputeGammaEff()                   # Cast + AddsVF gamma+1.0
        # 执行中: [B0=cacheBuf, B1=gammaEff]
        SetFlag<HardEvent::V_MTE2>(evV_MTE2_)
        WaitFlag<HardEvent::V_MTE2>(evV_MTE2_)

    firstA = true
    for aIdxAbs in [coreStartA_, coreStartA_ + coreEndA_):
        if not firstA:
            WaitFlag<HardEvent::MTE3_MTE2>(evMTE3_MTE2_)   # 跨外层迭代 barrier
        firstA = false

        # === S1 ClearCacheTreeVf ===
        ClearCacheTreeVfImpl(cacheBufPtr, cacheCount_ * cacheLevelStride_)
        # 执行中: [B0=cacheBuf]
        SetFlag<HardEvent::V_MTE2>(evV_MTE2_); WaitFlag<HardEvent::V_MTE2>(evV_MTE2_)

        # === S2~S12 Phase A 主-尾配对 ===
        for i in [0, bisectionTail_):
            ProcessOneRChunk(aIdxAbs, i, slot=0)             # S5+S7 主块
                # 执行中: [B0=cacheBuf, B1=gammaEff, B2=inBufRaw, B3=xCastMain]
                SetFlag<MTE2_V>; WaitFlag<MTE2_V>
                SetFlag<V_MTE2>; WaitFlag<V_MTE2>
            ProcessOneRChunk(aIdxAbs, i+bisectionPos_, slot=1)   # S6+S8 尾块
                # 执行中: [B0=cacheBuf, B1=gammaEff, B2=xCastMain, B3=xCastTail, B4=tmpBuf1]
                SetFlag<MTE2_V>; WaitFlag<MTE2_V>
                SetFlag<V_MTE2>; WaitFlag<V_MTE2>

            mergeCnt = max(RLen(i), RLen(i+bisectionPos_))   # trap-006
            MergeTmpBufVf<float>(tmp0, tmp1, mergeCnt, ...)  # S9
                # 执行中: [B0=cacheBuf, B1=gammaEff, B2=tmpBuf0]
            if kIsTailR:
                ClearPadVfImpl<float, float>(tmp0, 1, mergeCnt)   # S10
            ReduceSumOnTmpBuf0(mergeCnt)                     # S11
                # 执行中: [B0=cacheBuf, B1=gammaEff, B2=tmpBuf0, B3=tmpBuf1]
            DoCachingStep(i)                                 # S12
                # 执行中: [B0=cacheBuf, B1=gammaEff]
            SetFlag<V_MTE2>; WaitFlag<V_MTE2>

        # === S13~S15 Phase B 单块 ===
        for i in [bisectionTail_, bisectionPos_):
            ProcessOneRChunk(aIdxAbs, i, slot=0)
                # 执行中: [B0=cacheBuf, B1=gammaEff, B2=tmpBuf0]
            if kIsTailR:
                ClearPadVfImpl<float, float>(tmp0, 1, RLen(i))
            ReduceSumOnTmpBuf0(RLen(i))
            DoCachingStep(i)
            SetFlag<V_MTE2>; WaitFlag<V_MTE2>

        # === S16~S20 post-elewise: RsqrtMulInvVF 链式融合 ===
        cacheRoot = cacheBufPtr + (cacheCount_-1) * cacheLevelStride_
        RsqrtMulInvVF<float>(rstdPtr, cacheRoot, invRTotalFp_, epsilonFp_, 1, kVLF32, 1)
            # 执行中: [B0=cacheBuf, B1=gammaEff, B2=rstdFp32]

        # === S21 CopyOut rstd ===
        SetFlag<HardEvent::V_MTE3>(evV_MTE3_); WaitFlag<HardEvent::V_MTE3>(evV_MTE3_)
        CopyOutRstd(aIdxAbs)
            # 执行中: [B0=cacheBuf, B1=gammaEff, B2=rstdFp32, B3=outBufRstd]

        # === S22~S24 Broadcast 阶段（每 R chunk 一次） ===
        BroadcastWriteOut(aIdxAbs)

        if aIdxAbs != coreStartA_ + coreEndA_ - 1:
            SetFlag<HardEvent::MTE3_MTE2>(evMTE3_MTE2_)     # 末迭代不 Set
```

`SetFlag<HardEvent::*>` / `WaitFlag<HardEvent::*>` 调用密度 ≥ 6 处 ✓。

---

## §7-c CopyOut 段伪代码（含 Broadcast 阶段 BroadcastWriteOut）

```text
function BroadcastWriteOut(aIdxAbs):
    rstdValScalar = *rstdPtr   # rstd 单 lane fp32 标量

    for rIdx in [0, td_->rLoopCntTotal):
        rLen = RLenOfChunk(rIdx)

        # === S22 CopyIn x → Cast b16→fp32 ===
        CopyInXChunkRaw(aIdxAbs, rIdx, rLen)
            # 执行中: [B0=cacheBuf, B1=gammaEff, B2=rstdFp32, B3=inBufRaw]
            SetFlag<HardEvent::MTE2_V>(evMTE2_V_); WaitFlag<HardEvent::MTE2_V>(evMTE2_V_)
        CastXRawToFp32(slot=0, rLen)
            # 执行中: [B0=cacheBuf, B1=gammaEff, B2=rstdFp32, B3=xCastFp32]

        # === S23a IsInfVF ===
        IsInfVF<float>(infMaskPtr, xCastPtr, rLen, kVLF32, rep)
            # 执行中: [B0=cacheBuf, B1=gammaEff, B2=rstdFp32, B3=xCastFp32, B4=infMask]
            # ← 峰值瞬间 P=11

        # rstd 沿 R 群广播 → OUTBUF_RSTD 复用为 R-replicate 视图
        Duplicate(rstdView, rstdValScalar, rLen)
        SetFlag<HardEvent::V_MTE2>(evV_MTE2_); WaitFlag<HardEvent::V_MTE2>(evV_MTE2_)

        # gamma_eff 取当前 R chunk 视图（沿 A_pre 广播由 GM stride=0 完成）
        gammaEffChunkPtr = gammaEffBase + rIdx * td_->rChunk

        # === S23b MulMulSelVF (4-arg 链式 Mul→Mul→Sel) ===
        MulMulSelVF<float>(outYFp32Ptr,
                            xCastPtr, rstdViewPtr, gammaEffChunkPtr, infMaskPtr,
                            rLen, kVLF32, rep)
            # 执行中: [B0=cacheBuf, B1=gammaEff, B2=rstdFp32, B3=outBufY]

        # === S23c Cast fp32 → OutT in-place (bf16 强制 RINT) ===
        if not is_same<D_T_X, float>:
            Cast(outY, outYFp32, RoundMode::CAST_RINT, rLen)

        SetFlag<HardEvent::V_MTE3>(evV_MTE3_); WaitFlag<HardEvent::V_MTE3>(evV_MTE3_)

        # === S24 CopyOut y ===
        DataCopyPad(gmY_[YGmOffsetElem(aIdxAbs, rIdx)], outY, cp)
            # 执行中: [B0=cacheBuf, B1=gammaEff, B2=rstdFp32]

        # 下轮 broadcast iter 复用 INBUF_RAW / X_CAST_FP32 / OUTBUF_Y → V_MTE2 反向同步
        SetFlag<HardEvent::V_MTE2>(evV_MTE2_); WaitFlag<HardEvent::V_MTE2>(evV_MTE2_)


function CopyOutRstd(aIdxAbs):
    cp = DataCopyExtParams{blockCount=1, blockLen=sizeof(float), ...}
    DataCopyPad(gmRstd_[aIdxAbs], rstdSrc, cp)
        # 执行中: [B0=cacheBuf, B1=gammaEff, B2=rstdFp32]
```

CopyOut 段同步关键：
- `SetFlag/WaitFlag<HardEvent::V_MTE3>` 配对：rstd / y 各一对
- `SetFlag/WaitFlag<HardEvent::V_MTE2>` 配对：rstd 广播 + 跨 R chunk 复用 outBufY 各一对
- `SetFlag/WaitFlag<HardEvent::MTE3_MTE2>` 配对：跨外层 A 迭代（首/末 不 Set/Wait）

---

EXIT-CHECK Phase 5 pseudo: PASS
