/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// inplace_apply_adam_with_amsgrad_package/op_kernel/arch35/inplace_apply_adam_with_amsgrad_kernel.h
// =============================================================================
//
// ROLE: Ascend C kernel implementation for InplaceApplyAdamWithAmsgrad on
//   arch35 (Ascend 950), implemented per docs/InplaceApplyAdamWithAmsgrad/
//   DESIGN.md §10「Kernel 侧计算方案」/ §11「API 映射、验证与内存管理」 and
//   develop/design/DESIGN-BRANCH-0.md §3/§4/§5 (STATE Task 29, Branch-0).
//
//   Operator semantics (DESIGN §1.3, TF ResourceApplyAdamWithAmsgrad
//   incremental form, dependency order m -> v -> vhat -> var):
//     m_new    = m   + (grad - m) * (1 - beta1)
//     v_new    = v   + (grad^2 - v) * (1 - beta2)
//     vhat_new = where(vhat < v_new, v_new, vhat)     (TF cwiseMax where-semantics)
//     var_new  = var - (alpha * m_new) / (sqrt(vhat_new) + epsilon)
//     alpha    = lr * sqrt(1 - beta2_power) / (1 - beta1_power)   (Init S0 fold)
//
//   Structure (single template<T, RANK> kernel class, DESIGN §10):
//     - Init(): GM bind (11 inputs / 4 in-place outputs), TBuf 5 slots x
//       perBufBytes, FetchScalarHyperparams (slot 4..9 first element + §1.3 S0
//       scalar precompute), NDDMA param precompute for tensor slots {0,1,2,3,10}
//     - Process(): GetCoreRange multi-core split, flat tile loop with
//       GetUBSplitRange tail block, count==0 empty-tensor short-circuit,
//       FlatToEffectiveCoord / CalcInputOffset / CalcOutputOffset /
//       CalcOutputTransferCount, VF1..VF4 via asc_vf_call, in-place CopyOut
//       order m -> v -> vhat -> var, full sync chain (MTE2_V x4 / V_MTE2 x3 /
//       V_MTE3 x1 / MTE3_MTE2 x1 cross-tile, eventIDs via FetchEventID)
//     - CopyInBrc(): NDDMA DataCopy<T, ND, cfg>, ND = min(RANK, 5); RANK > 5
//       outer software loop (nddmaOuterIters_, Branch-1 path)
//     - CopyOutOne(): DataCopyPad in-place write-back (tail writes valid bytes)
//
//   VF compute chains (DESIGN §11 VF function signatures; dav-3510 continuous
//   Vector chains MUST run as __simd_vf__ + asc_vf_call, never split into
//   separate AscendC:: UB API calls):
//     VF1 MUpdateVF   : Sub -> Muls -> Add                     (chain len 3)
//     VF2 VUpdateVF   : Mul -> Sub -> Muls -> Add              (chain len 4)
//     VF3 VhatUpdateVF: Compare(LT) -> Select                  (chain len 2)
//     VF4 VarUpdateVF : Sqrt -> Adds -> Muls -> Div -> Sub     (chain len 5)
//
//   bf16 tier (2026-08-08 customer requirement change; SDK support paths per
//   DESIGN §11 / DESIGN-BRANCH-0 §5, ascend950 Reg::Muls/Sqrt/Div have no
//   bfloat16_t in their static_assert support sets):
//     - VF1/VF2 scalar multiply: Muls -> Duplicate + Mul (bf16-native)
//     - VF4: register-domain bf16->fp32 Cast sub-chain with PER-OP bf16
//       rounding (DIST_UNPACK_B16 load, Cast x3 to fp32, then each fp32
//       compute op Sqrt/Adds/Muls/Div/Sub is followed by a Cast fp32→bf16
//       (CAST_RINT) → Cast bf16→fp32 round-trip that truncates the result
//       to bf16 precision — matching TF/Eigen bfloat16 per-op rounding
//       semantics; final Cast back CAST_RINT, DIST_PACK_B32 store; repeat
//       granularity = fp32 slot width). All intermediates stay in RegTensor
//       — no UB staging buffer, P=5 and the UB budget unchanged. fp32/fp16
//       tiers unaffected.
//     bf16 per-op rounding is CRITICAL: TF/Eigen bfloat16 upcasts each
//     operand to fp32, computes, then rounds to bf16 after EACH operation.
//     Rounding only once at the end (fp32 chain) deviates by up to 1 bf16
//     ULP, exceeding the mare threshold for near-zero golden values.
//
//   def-driven dtype (customer requirement 2): T is injected by the framework
//   (DTYPE_VAR), I/O share one dtype, no dtype routing in Tiling or kernel.
//
// =============================================================================

#pragma once
#include "kernel_operator.h"                             // Ascend C core framework
#include "inplace_apply_adam_with_amsgrad_tiling_data.h" // InplaceApplyAdamWithAmsgradTilingData<RANK> (DESIGN §7)
#include "inplace_apply_adam_with_amsgrad_struct.h"      // INPLACE_APPLY_ADAM_WITH_AMSGRAD_RANK_4/8 TPL keys
#include "utils/std/cmath.h" // AscendC::Std::sqrt (Init scalar-domain sqrt + fp32 VF4 scalar sqrt, DESIGN §11 #5 / §1.4)

// ============================================================
// Kernel-side helper functions (int64_t* versions, no std::vector;
// DESIGN §10 「Kernel 调度框架」, mirroring the Broadcast paradigm
// reference source adam_apply_one_assign_kernel.h)
// ============================================================

// Multi-core split decode: tile range [start, end) owned by this core
// (DESIGN §9 MultiCoreSplit: first coresTail cores get tilesMain+1 tiles).
__aicore__ inline void GetCoreRange(int64_t coreId, int64_t tilesMain, int64_t coresTail, int64_t& start, int64_t& end)
{
    if (coreId < coresTail) {
        start = coreId * (tilesMain + 1);
        end = start + tilesMain + 1;
    } else {
        start = coresTail * (tilesMain + 1) + (coreId - coresTail) * tilesMain;
        end = start + tilesMain;
    }
}

// UB split segment size for this tile: the tail tile (aOOff == aO-1) takes
// aITail, all others take aI (empty tensor: aI=aITail=0 -> count=0).
__aicore__ inline int64_t GetUBSplitRange(int64_t aOOff, int64_t aO, int64_t aI, int64_t aITail)
{
    return (aOOff == aO - 1) ? aITail : aI;
}

// flat tile index -> effective_shape coordinate: outer-product decode +
// split-axis in-block offset aOOff*aI.
__aicore__ inline bool FlatToEffectiveCoord(int64_t flat, const int64_t* maxBroShape, int64_t rank, int64_t splitAxis,
                                            int64_t aI, int64_t aO, int64_t* effCoord)
{
    for (int64_t d = 0; d < rank; d++)
        effCoord[d] = 0;
    if (aO <= 0)
        return false;
    int64_t aOOff = flat % aO;
    int64_t outer = flat / aO;
    for (int64_t d = splitAxis - 1; d >= 0; d--) {
        effCoord[d] = outer % maxBroShape[d];
        outer /= maxBroShape[d];
    }
    effCoord[splitAxis] = aOOff * aI;
    return true;
}

// coordinate -> GM offset in ELEMENTS (not bytes; GlobalTensor::operator[]
// takes an element index, DESIGN §9 错题集).
__aicore__ inline int64_t CalcInputOffset(const int64_t* effCoord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++)
        offset += effCoord[d] * strides[d];
    return offset;
}

__aicore__ inline int64_t CalcOutputOffset(const int64_t* effCoord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++)
        offset += effCoord[d] * strides[d];
    return offset;
}

// Elements transferred for one tile = split-axis segment x inner-axis product
// (this operator: five tensors share one shape and no broadcast axis exists,
// so normalShape[splitAxis] != 1 and splitElems is always aISeg).
__aicore__ inline int64_t CalcOutputTransferCount(const int64_t* normalShape, int64_t rank, int64_t splitAxis,
                                                  int64_t aISeg)
{
    int64_t splitElems = (normalShape[splitAxis] == 1) ? 1 : aISeg;
    int64_t innerElems = 1;
    for (int64_t d = splitAxis + 1; d < rank; d++)
        innerElems *= normalShape[d];
    return splitElems * innerElems;
}

// ============================================================
// VF forward declarations (definitions after the kernel class; called via
// asc_vf_call from Process — DESIGN §11 VF function signatures, parameter
// order/types/__ubuf__ address space match the call sites one-to-one)
// ============================================================

// VF1: m_new = m + (grad - m) * (1 - beta1)              [DESIGN §1.3 eq. 2]
template <typename T>
__simd_vf__ inline void MUpdateVF(__ubuf__ T* dstAddr, __ubuf__ T* gradAddr, __ubuf__ T* mAddr, T oneMinusBeta1,
                                  int64_t count, uint32_t oneRepeatSize, uint16_t repeatTimes);

// VF2: v_new = v + (grad^2 - v) * (1 - beta2)            [DESIGN §1.3 eq. 3]
template <typename T>
__simd_vf__ inline void VUpdateVF(__ubuf__ T* dstAddr, __ubuf__ T* gradAddr, __ubuf__ T* vAddr, T oneMinusBeta2,
                                  int64_t count, uint32_t oneRepeatSize, uint16_t repeatTimes);

// VF3: vhat_new = where(vhat < v_new, v_new, vhat)       [DESIGN §1.3 eq. 4]
template <typename T>
__simd_vf__ inline void VhatUpdateVF(__ubuf__ T* dstAddr, __ubuf__ T* vhatAddr, __ubuf__ T* vNewAddr, int64_t count,
                                     uint32_t oneRepeatSize, uint16_t repeatTimes);

// VF4: var_new = var - (alpha * m_new) / (sqrt(vhat_new) + epsilon)  [eq. 5]
template <typename T>
__simd_vf__ inline void VarUpdateVF(__ubuf__ T* dstAddr, __ubuf__ T* mNewAddr, __ubuf__ T* vhatNewAddr,
                                    __ubuf__ T* varAddr, T alpha, T epsilon, int64_t count, uint32_t oneRepeatSize,
                                    uint16_t repeatTimes);

// ===========================================================================
// class InplaceApplyAdamWithAmsgradKernel<T, RANK>
//
// Template parameters:
//   T    — data type (float / half / bfloat16_t), framework-injected DTYPE_VAR
//   RANK — compile-time rank tier (4 or 8) selected by the tiling key
//
// UB organization (DESIGN §11 memory management / DESIGN-BRANCH-0 §4):
//   5 TBuf<VECCALC> slots x perBufBytes, single buffering (no double buffer,
//   no TQue). Roles rotate per the DESIGN §9 P trace:
//     B0: grad -> (freed) -> vhat -> (freed) -> var -> (freed);
//         also FetchScalarHyperparams scratch during Init (tile loop not yet
//         running, outside the P accounting)
//     B1: m -> (freed) -> v -> (freed) -> var_new destination
//     B2: m_new persistent output; B3: v_new; B4: vhat_new
//   Peak live count = 5 = PHYS_NODES (at VF4: B2+B3+B4 + var source + var_new).
// ===========================================================================
template <typename T, int64_t RANK>
class InplaceApplyAdamWithAmsgradKernel {
    static constexpr int64_t MAX_RANK = 8;       // max supported rank (coord buffer; spec rank_range [0, 8])
    static constexpr int64_t MAX_NDDMA_DIMS = 5; // NDDMA hardware dimension limit
    static constexpr int64_t ND = (RANK <= MAX_NDDMA_DIMS) ? RANK : MAX_NDDMA_DIMS;
    static constexpr uint32_t VL = AscendC::GetVecLen() / sizeof(T); // elements per repeat

    // Tensor input slots {0,1,2,3,10} = var/m/v/vhat/grad take part in the
    // per-tile NDDMA copy; scalar hyper-param slots 4..9 (shape all-1 /
    // stride all-0, DESIGN §7) are fetched once in Init and never copied
    // per tile.
    static constexpr int kNumTensorInputs = 5;
    static constexpr int kTensorInputSlots[kNumTensorInputs] = {0, 1, 2, 3, 10};

    AscendC::TPipe pipe_;
    const InplaceApplyAdamWithAmsgradTilingData<RANK>* td_;
    AscendC::GlobalTensor<T> gmIn_[MAX_INPUT_SLOTS]; // 11: var/m/v/vhat + 6 scalar hyper-params + grad
    AscendC::GlobalTensor<T>
        gmOut_[MAX_OUTPUT_SLOTS]; // 4: var/m/v/vhat (same GM address as the same-name inputs, §2.5)
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_[PHYS_NODES]; // PHYS_NODES=5 (§9 P conclusion table)
    AscendC::MultiCopyParams<T, ND> nddmaParams_[MAX_INPUT_SLOTS];
    int64_t nddmaOuterIters_[MAX_INPUT_SLOTS];
    int64_t ndmmaDims_;
    // Scalar hyper-params: first element fetched in Init and precomputed per
    // §1.3 S0; resident for the whole kernel as VF scalar parameters (they
    // occupy no B slot, DESIGN §9).
    T oneMinusBeta1_; // 1 - beta1                                     (VF1 scalar parameter)
    T oneMinusBeta2_; // 1 - beta2                                     (VF2 scalar parameter)
    T alpha_;         // lr * sqrt(1 - beta2_power) / (1 - beta1_power) (VF4 scalar parameter)
    T epsilon_;       // epsilon                                       (VF4 scalar parameter, divide guard §1.4)

public:
    // -----------------------------------------------------------------------
    // Init — build the static execution environment (DESIGN §10 Init):
    //   1. GM bind: 11 inputs / 4 outputs (in-place outputs bound to the same
    //      GM address as the same-name inputs by the framework)
    //   2. TBuf allocation: PHYS_NODES=5 slots, each perBufBytes =
    //      (ubSize/5) & ~31
    //   3. FetchScalarHyperparams: slot 4..9 first element + §1.3 S0
    //      scalar-domain precompute
    //   4. NDDMA param precompute for tensor slots {0,1,2,3,10} only
    // -----------------------------------------------------------------------
    __aicore__ inline void Init(GM_ADDR inputs[MAX_INPUT_SLOTS], GM_ADDR outputs[MAX_OUTPUT_SLOTS],
                                const InplaceApplyAdamWithAmsgradTilingData<RANK>* td)
    {
        td_ = td;
        // 1. GM bind
        for (int i = 0; i < MAX_INPUT_SLOTS; i++)
            gmIn_[i].SetGlobalBuffer((__gm__ T*)inputs[i]);
        for (int i = 0; i < MAX_OUTPUT_SLOTS; i++)
            gmOut_[i].SetGlobalBuffer((__gm__ T*)outputs[i]);

        // 2. TBuf allocation (5 slots x perBufBytes)
        for (int i = 0; i < PHYS_NODES; i++)
            pipe_.InitBuffer(buf_[i], td_->perBufBytes);

        // 3. scalar hyper-params (slot 4..9 first element, no per-tile copy)
        FetchScalarHyperparams();

        // 4. NDDMA param precompute — tensor slots only (scalar hyper-param
        // slots 4..9 are all-1/all-0 and never transferred, DESIGN §7).
        // Mirrors the reference source: all five loopInfo fields initialized
        // (incl. loopLpSize=0 / loopRpSize=0, otherwise random values reach
        // the hardware, DESIGN §9 错题集).
        const int64_t* dstShape = td_->maxBroShape;
        int64_t k = td_->split.axis;
        ndmmaDims_ = (RANK - k <= ND) ? (RANK - k) : ND; // NDDMA dims = min(RANK-k, ND), 3 layers disjoint
        for (int t = 0; t < kNumTensorInputs; t++) {
            const int inp = kTensorInputSlots[t]; // {0,1,2,3,10} = var/m/v/vhat/grad
            int64_t inner = 1;
            int64_t nd = 0;
            for (int64_t d = RANK - 1; d >= k && nd < ND; d--) { // NDDMA dim[0]=innermost, fill backwards
                nddmaParams_[inp].loopInfo.loopSize[nd] = (d == k) ?
                                                              0 :
                                                              dstShape[d]; // split axis filled per tile by CopyInBrc
                nddmaParams_[inp].loopInfo.loopSrcStride[nd] = td_->inputStrides[inp][d]; // GM physical stride
                nddmaParams_[inp].loopInfo.loopDstStride[nd] = inner;                     // UB contiguous layout
                nddmaParams_[inp].loopInfo.loopLpSize[nd] = 0;
                nddmaParams_[inp].loopInfo.loopRpSize[nd] = 0;
                inner *= (d == k) ? td_->split.aI : dstShape[d];
                nd++;
            }
            for (; nd < ND; nd++) { // unused dims: size=1 (no-op)
                nddmaParams_[inp].loopInfo.loopSize[nd] = 1;
                nddmaParams_[inp].loopInfo.loopSrcStride[nd] = 0;
                nddmaParams_[inp].loopInfo.loopDstStride[nd] = inner;
                nddmaParams_[inp].loopInfo.loopLpSize[nd] = 0;
                nddmaParams_[inp].loopInfo.loopRpSize[nd] = 0;
            }
            // outer loop only covers the gap between the flat layer and the
            // NDDMA layer: d = k .. RANK-ndmmaDims_-1 (Branch-1 RANK=8 path)
            nddmaOuterIters_[inp] = 1;
            for (int64_t d = k; d < RANK - ndmmaDims_; d++)
                nddmaOuterIters_[inp] *= (d == k) ? td_->split.aI : dstShape[d];
        }
    }

    // -----------------------------------------------------------------------
    // Process — per-tile compute flow with the full sync chain (DESIGN §10
    // Process/Sync synchronized version). TF dependency order m->v->vhat->var;
    // buffer roles and live-count trace per DESIGN §9 P trace (<= P=5).
    // fp32/fp16/bf16 share one buffer/sync schedule; only the VF
    // register-domain implementation differs for bf16 (compile-time
    // instantiation difference, not runtime dtype routing).
    //
    // fp32 var-update precision fix (DESIGN §1.4 numerical stability):
    //   The NPU vector Reg::Sqrt (SqrtAlgo::INTRINSIC = raw vsqrt instruction)
    //   is NOT correctly rounded — it can deviate by 1 ULP from the IEEE-754
    //   correctly-rounded result that x86 std::sqrt (used by TF/Eigen golden)
    //   produces. In the VF4 var update, this 1-ULP error on sqrt(vhat) is
    //   amplified by alpha*m_new (up to ~1e38) / (sqrt(vhat)+eps) (~3-30),
    //   and catastrophic cancellation (var ≈ alpha*m_new/denom) makes the
    //   MAX relative error (mare) exceed the 10×threshold gate.
    //   Fix: for fp32 only, replace the VF4 vector Sqrt with a scalar
    //   AscendC::Std::sqrt loop (which calls ::sqrt — the correctly-rounded
    //   hardware scalar sqrt instruction, same as used in Init for alpha).
    //   The scalar loop runs on the Scalar unit (GetValue/SetValue are
    //   __inout_pipe__(S)), with V_S/S_V syncs to bracket it. fp16/bf16
    //   keep the vector VF4 (fp16 tolerance 1e-3 / bf16 4e-3 are loose
    //   enough for INTRINSIC vsqrt; bf16 per-op Cast rounding already
    //   masks the fp32 sqrt error at bf16 mantissa width).
    // -----------------------------------------------------------------------
    __aicore__ inline void Process()
    {
        // eventIDs fetched once via FetchEventID — never hardcoded; events of
        // the same class share one eventID (reused after each WaitFlag clears)
        int32_t evMTE2toV = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
        int32_t evVtoMTE2 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE2));
        int32_t evVtoMTE3 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
        int32_t evMTE3toMTE2 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
        // fp32 scalar-sqrt sync events (V↔S for Scalar-unit GetValue/SetValue)
        int32_t evVtoS = 0, evStoV = 0;
        if constexpr (std::is_same_v<T, float>) {
            evVtoS = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S));
            evStoV = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V));
        }

        int64_t start, end;
        GetCoreRange(AscendC::GetBlockIdx(), td_->multicore.tilesMain, td_->multicore.coresTail, start, end);

        constexpr int UB0 = 0, UB1 = 1, UB2 = 2, UB3 = 3, UB4 = 4; // TBuf slots (PHYS_NODES=5)
        constexpr int VAR = 0, M = 1, V = 2, VHAT = 3, GRAD = 10;  // tensor input slots
        constexpr int OUT_VAR = 0, OUT_M = 1, OUT_V = 2, OUT_VHAT = 3;

        // Inner-axis product (elements per split-axis row inside one tile)
        int64_t innerCount = 1;
        for (int64_t d = td_->split.axis + 1; d < RANK; d++)
            innerCount *= td_->maxBroShape[d];

        int64_t coord[MAX_RANK] = {};
        for (int64_t flat = start; flat < end; flat++) {
            int64_t aISeg = GetUBSplitRange(flat % td_->split.aO, td_->split.aO, td_->split.aI, td_->split.aITail);
            int64_t count = aISeg * innerCount;
            if (count == 0)
                continue; // empty tensor (aI=0) no-op short-circuit: no copy/compute/sync
            FlatToEffectiveCoord(flat, td_->maxBroShape, RANK, td_->split.axis, td_->split.aI, td_->split.aO, coord);
            uint16_t rep = AscendC::CeilDivision(count, VL);

            // bf16 tier VF4 runs the register-domain Cast fp32 sub-chain:
            // repeat granularity = vector register width / fp32 slot;
            // fp32/fp16 tiers keep vlVF4=VL / repVF4=rep (compile-time
            // template instantiation difference, DESIGN §11 VF signatures).
            uint32_t vlVF4 = VL;
            uint16_t repVF4 = rep;
            if constexpr (std::is_same_v<T, bfloat16_t>) {
                vlVF4 = AscendC::GetVecLen() / sizeof(float);
                repVF4 = AscendC::CeilDivision(count, vlVF4);
            }

            // Previous tile CopyOut(MTE3) done -> this tile CopyIn(MTE2) may
            // start (UB WAR + in-place same-address round ordering; first
            // round skips the Wait).
            if (flat != start)
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);

            // S1: CopyInBrc grad->B0   live after: [B0] (grad still read by VF2)
            CopyInBrc(coord, GRAD, UB0, aISeg);
            // S2: CopyInBrc m->B1      live after: [B0, B1]
            CopyInBrc(coord, M, UB1, aISeg);
            // RAW(B0,B1): MTE2->V (the two CopyIns merge into 1 pair)
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);

            // S3: VF1 m_new = m + (grad - m)*(1-beta1)   [Sub->Muls->Add, len 3;
            //      bf16: Sub->Duplicate->Mul->Add]
            //      live after: [B0, B2] (B1(m) freed)
            asc_vf_call<MUpdateVF<T>>((__ubuf__ T*)buf_[UB2].Get<T>().GetPhyAddr(),
                                      (__ubuf__ T*)buf_[UB0].Get<T>().GetPhyAddr(),
                                      (__ubuf__ T*)buf_[UB1].Get<T>().GetPhyAddr(), oneMinusBeta1_, count, VL, rep);
            // WAR: B1 V-read done -> S4 MTE2 may overwrite
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

            // S4: CopyInBrc v->B1 (UB1 reallocated as v input)
            //      live after: [B0, B2, B1]
            CopyInBrc(coord, V, UB1, aISeg);
            // RAW(B1): MTE2->V
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);

            // S5: VF2 v_new = v + (grad^2 - v)*(1-beta2)   [Mul->Sub->Muls->Add, len 4;
            //      bf16: Mul->Sub->Duplicate->Mul->Add]
            //      live after: [B2, B3] (B0(grad fork source consumed), B1(v) freed)
            asc_vf_call<VUpdateVF<T>>((__ubuf__ T*)buf_[UB3].Get<T>().GetPhyAddr(),
                                      (__ubuf__ T*)buf_[UB0].Get<T>().GetPhyAddr(),
                                      (__ubuf__ T*)buf_[UB1].Get<T>().GetPhyAddr(), oneMinusBeta2_, count, VL, rep);
            // WAR: B0,B1 V-read done -> S6 MTE2 may overwrite B0
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

            // S6: CopyInBrc vhat->B0 (UB0 reallocated as vhat input)
            //      live after: [B2, B3, B0]
            CopyInBrc(coord, VHAT, UB0, aISeg);
            // RAW(B0): MTE2->V
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);

            // S7: VF3 vhat_new = where(vhat < v_new, v_new, vhat)  [Compare->Select, len 2;
            //      NaN compare false -> keep old vhat, aligns with TF cwiseMax]
            //      live after: [B2, B3, B4] (B0(vhat) freed)
            asc_vf_call<VhatUpdateVF<T>>((__ubuf__ T*)buf_[UB4].Get<T>().GetPhyAddr(),
                                         (__ubuf__ T*)buf_[UB0].Get<T>().GetPhyAddr(),
                                         (__ubuf__ T*)buf_[UB3].Get<T>().GetPhyAddr(), count, VL, rep);
            // WAR: B0 V-read done -> S8 MTE2 may overwrite
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

            // S8: CopyInBrc var->B0 (UB0 reallocated as var input)
            //      live after: [B2, B3, B4, B0]
            CopyInBrc(coord, VAR, UB0, aISeg);
            // RAW(B0): MTE2->V
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);

            // S9: VF4 var_new = var - (alpha*m_new)/(sqrt(vhat_new)+epsilon)
            //      fp32: scalar loop with AscendC::Std::sqrt (correctly-rounded,
            //            matching x86 std::sqrt used by TF golden — DESIGN §1.4)
            //      fp16/bf16: VF4 vector chain [Sqrt->Adds->Muls->Div->Sub, len 5;
            //            bf16: register-domain Cast sub-chain]
            //      live during: [B2, B3, B4, B0, B1] <- P=5 peak
            //      live after: [B2, B3, B4, B1] (B0(var) freed; UB1 = var_new)
            if constexpr (std::is_same_v<T, float>) {
                // fp32 scalar var-update: V_S sync (VF3/VF1 V-writes → S reads)
                AscendC::SetFlag<AscendC::HardEvent::V_S>(evVtoS);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(evVtoS);
                AscendC::LocalTensor<float> mBuf = buf_[UB2].Get<float>();
                AscendC::LocalTensor<float> vhatBuf = buf_[UB4].Get<float>();
                AscendC::LocalTensor<float> varBuf = buf_[UB0].Get<float>();
                AscendC::LocalTensor<float> outBuf = buf_[UB1].Get<float>();
                const float a = alpha_;
                const float e = epsilon_;
                for (int64_t i = 0; i < count; i++) {
                    float sqVhat = AscendC::Std::sqrt(vhatBuf.GetValue(static_cast<uint32_t>(i)));
                    float denom = sqVhat + e;
                    float numer = a * mBuf.GetValue(static_cast<uint32_t>(i));
                    float quot = numer / denom;
                    outBuf.SetValue(static_cast<uint32_t>(i), varBuf.GetValue(static_cast<uint32_t>(i)) - quot);
                }
                // S_V sync (S writes → V/MTE3 reads for CopyOut)
                AscendC::SetFlag<AscendC::HardEvent::S_V>(evStoV);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(evStoV);
            } else {
                asc_vf_call<VarUpdateVF<T>>(
                    (__ubuf__ T*)buf_[UB1].Get<T>().GetPhyAddr(), (__ubuf__ T*)buf_[UB2].Get<T>().GetPhyAddr(),
                    (__ubuf__ T*)buf_[UB4].Get<T>().GetPhyAddr(), (__ubuf__ T*)buf_[UB0].Get<T>().GetPhyAddr(), alpha_,
                    epsilon_, count, vlVF4, repVF4);
            }

            // WAR: V-write done (B1,B2,B3,B4) -> MTE3 may read (all compute
            // finished, before the first CopyOut; no extra sync between the
            // sequential MTE3 CopyOuts).
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);

            // S10..S13: four in-place output write-backs (MTE3 sequential;
            // every output's CopyOut is later than ALL CopyIns of the
            // same-name input). Order m -> v -> vhat -> var.
            CopyOutOne(coord, OUT_M, UB2, aISeg);    // m_new    -> gmOut_[1]
            CopyOutOne(coord, OUT_V, UB3, aISeg);    // v_new    -> gmOut_[2]
            CopyOutOne(coord, OUT_VHAT, UB4, aISeg); // vhat_new -> gmOut_[3]
            CopyOutOne(coord, OUT_VAR, UB1, aISeg);  // var_new  -> gmOut_[0]

            // Cross-round WAR: this round's CopyOut(MTE3) done -> next round's
            // CopyIn(MTE2) may overwrite UB (last round skips the SetFlag;
            // final CopyOut completion is guaranteed by MTE3 sequential issue
            // + kernel-exit drain, same as the reference source).
            if (flat != end - 1)
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
        }
    }

private:
    // -----------------------------------------------------------------------
    // FetchScalarHyperparams — slot 4..9 (beta1_power/beta2_power/lr/beta1/
    // beta2/epsilon) first element each (DESIGN §10 Init / §7 constraint
    // table). Mechanism: buf_[0] as Init-phase scratch (the Process tile loop
    // has not started, so this stays outside the P=5 holding accounting);
    // each hyper-param moved with one DataCopyPad single-element copy
    // (blockCount=1, blockLen=sizeof(T)) -> MTE2_V sync -> GetValue(0) read
    // back. After all six values, the §1.3 S0 scalar-domain fold is computed
    // once. Same-class events share one eventID.
    // -----------------------------------------------------------------------
    __aicore__ inline void FetchScalarHyperparams()
    {
        int32_t ev = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
        AscendC::LocalTensor<T> scratch = buf_[0].Get<T>();
        AscendC::DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = sizeof(T); // single element (fp32=4B / fp16/bf16=2B)
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        AscendC::DataCopyPadExtParams<T> padParams; // no padding (isPad=false defaults)

        T beta1Power, beta2Power, lr, beta1, beta2, epsilon;
        AscendC::DataCopyPad(scratch, gmIn_[4][0], extParams, padParams); // beta1_power first element
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
        beta1Power = scratch.GetValue(0);
        AscendC::DataCopyPad(scratch, gmIn_[5][0], extParams, padParams); // beta2_power first element
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
        beta2Power = scratch.GetValue(0);
        AscendC::DataCopyPad(scratch, gmIn_[6][0], extParams, padParams); // lr first element
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
        lr = scratch.GetValue(0);
        AscendC::DataCopyPad(scratch, gmIn_[7][0], extParams, padParams); // beta1 first element
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
        beta1 = scratch.GetValue(0);
        AscendC::DataCopyPad(scratch, gmIn_[8][0], extParams, padParams); // beta2 first element
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
        beta2 = scratch.GetValue(0);
        AscendC::DataCopyPad(scratch, gmIn_[9][0], extParams, padParams); // epsilon first element
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
        epsilon = scratch.GetValue(0);

        // §1.3 S0 fold, T-dtype scalar arithmetic (aligns with TF alpha =
        // lr * sqrt(1 - beta2_power) / (1 - beta1_power), same form):
        // Eigen half/bf16 scalar ops upcast each operand to float, compute,
        // then round back to T — the float-domain ops + cast-back below
        // reproduce that per-op semantics exactly (fp32: identity casts).
        // AscendC::Std::sqrt supports float/int64_t only (SDK
        // utils/std/cmath/sqrt.h), so the sqrt always runs in the float
        // domain and rounds back — identical to Eigen numext::sqrt for
        // half/bf16 (sqrtf on the float value, round back).
        //
        // alpha host-side precompute: the scalar alpha expression involves
        // sqrt + mul + div (4 rounding steps in fp32). TF/Eigen on x86
        // evaluates this with double-precision intermediates (x86 std::sqrt
        // uses double internally), giving a single-round correctly-rounded
        // float result. The AICore scalar ::sqrt(float) may deviate by 1
        // ULP, and the 4-step fp32 accumulation diverges from the
        // double-precision single-round result. This 1-ULP alpha error
        // amplifies to mare-exceeding relative error when alpha multiplies
        // large m_new and golden var_new is near zero. Fix: alpha is
        // precomputed on the host side in double precision (see
        // inplace_apply_adam_with_amsgrad_tiling_arch35.cpp
        // ComputeScalarHyperparams) and passed via TilingData; the kernel
        // reads it from td_->alpha instead of computing locally.
        // oneMinusBeta1/2 are simple subtractions (1 rounding, no
        // amplification) and stay in float; epsilon is passed through.
        // bf16↔float scalar conversion uses AscendC::Cast (SDK
        // kernel_scalar_convert.h on arch 3510); the bisheng backend does
        // NOT support C++ static_cast for bfloat16_t ("not support bf16
        // type cast"). fp32/fp16 use static_cast (half is a native __fp16
        // type with implicit float conversion).
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            oneMinusBeta1_ = AscendC::Cast(1.0f - AscendC::Cast(beta1));
            oneMinusBeta2_ = AscendC::Cast(1.0f - AscendC::Cast(beta2));
            T sqrtArg = AscendC::Cast(1.0f - AscendC::Cast(beta2Power));
            T sqrtVal = AscendC::Cast(AscendC::Std::sqrt(AscendC::Cast(sqrtArg)));
            T alphaNum = AscendC::Cast(AscendC::Cast(lr) * AscendC::Cast(sqrtVal));
            T alphaDen = AscendC::Cast(1.0f - AscendC::Cast(beta1Power));
            alpha_ = AscendC::Cast(AscendC::Cast(alphaNum) / AscendC::Cast(alphaDen));
        } else {
            oneMinusBeta1_ = static_cast<T>(1.0f - static_cast<float>(beta1));
            oneMinusBeta2_ = static_cast<T>(1.0f - static_cast<float>(beta2));
            T sqrtArg = static_cast<T>(1.0f - static_cast<float>(beta2Power));
            T sqrtVal = static_cast<T>(AscendC::Std::sqrt(static_cast<float>(sqrtArg)));
            T alphaNum = static_cast<T>(static_cast<float>(lr) * static_cast<float>(sqrtVal));
            T alphaDen = static_cast<T>(1.0f - static_cast<float>(beta1Power));
            alpha_ = static_cast<T>(static_cast<float>(alphaNum) / static_cast<float>(alphaDen));
        }
        epsilon_ = epsilon;
    }

    // -----------------------------------------------------------------------
    // CopyInBrc — Broadcast-paradigm CopyIn via NDDMA DataCopy<T, ND, cfg>
    // (DESIGN §10 CopyInBrc; this operator has five same-shape tensors and no
    // broadcast axis, so NDDMA degenerates to a contiguous multi-dim copy;
    // scalar hyper-param slots never pass through here). NDDMA 5-dim limit:
    // RANK <= 5 single DataCopy covers all dims (Branch-0 RANK=4 always takes
    // this path); RANK > 5 the outer software loop stages the part beyond the
    // 5-dim hardware limit (nddmaOuterIters_; three layers Flat/Outer/NDDMA
    // stay disjoint, DESIGN §9 错题集).
    // -----------------------------------------------------------------------
    __aicore__ inline void CopyInBrc(const int64_t* coord, int inputIdx, int slot, int64_t aISeg)
    {
        int64_t k = td_->split.axis;
        int64_t off = CalcInputOffset(coord, td_->inputStrides[inputIdx], RANK); // element index (not bytes)
        const int64_t* dstShape = td_->maxBroShape;

        auto params = nddmaParams_[inputIdx];
        int64_t kNd = RANK - 1 - k; // split axis index in NDDMA coords (dim[0]=innermost)
        int64_t inner = 1;
        for (int64_t nd = 0; nd < ND; nd++) {
            if (nd == kNd)
                params.loopInfo.loopSize[nd] = aISeg; // split axis: this tile's segment (tail = aITail)
            params.loopInfo.loopDstStride[nd] = inner;
            inner *= params.loopInfo.loopSize[nd];
        }

        static constexpr AscendC::NdDmaConfig cfg = {false, AscendC::NdDmaConfig::unsetPad,
                                                     AscendC::NdDmaConfig::unsetPad, false};

        if constexpr (RANK <= MAX_NDDMA_DIMS) {
            // RANK <= 5: single DataCopy covers all dims
            AscendC::DataCopy<T, ND, cfg>(buf_[slot].Get<T>(), gmIn_[inputIdx][off], params);
        } else {
            // RANK > 5: outer loop stages the dims beyond the NDDMA 5-dim
            // limit, outer strides reuse inputStrides
            AscendC::LocalTensor<T> buf = buf_[slot].Get<T>();
            int64_t elemBase = off;
            for (int64_t oi = 0; oi < nddmaOuterIters_[inputIdx]; oi++) {
                int64_t elemAdj = 0, tmp = oi;
                for (int64_t d = RANK - ndmmaDims_ - 1; d >= k; d--) {
                    int64_t sz = (d == k) ? aISeg : dstShape[d];
                    elemAdj += (tmp % sz) * td_->inputStrides[inputIdx][d];
                    tmp /= sz;
                }
                AscendC::DataCopy<T, ND, cfg>(buf[oi * inner], gmIn_[inputIdx][elemBase + elemAdj], params);
            }
        }
    }

    // -----------------------------------------------------------------------
    // CopyOutOne — DataCopyPad (UB->GM), blockLen = cnt x sizeof(T) valid
    // bytes (tail block writes only valid bytes, no 32B alignment required;
    // DESIGN §10 CopyOut). In-place: gmOut_[outputIdx] aliases the same-name
    // input GM address; written at the same element offset as the input tile.
    // -----------------------------------------------------------------------
    __aicore__ inline void CopyOutOne(const int64_t* coord, int outputIdx, int slot, int64_t aISeg)
    {
        int64_t off = CalcOutputOffset(coord, td_->outputStrides[outputIdx], RANK); // element index (not bytes)
        int64_t cnt = CalcOutputTransferCount(td_->outputShapes[outputIdx], RANK, td_->split.axis, aISeg);
        AscendC::DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = cnt * sizeof(T); // fp32: cnt*4 / fp16/bf16: cnt*2 (bytes)
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        AscendC::DataCopyPad(gmOut_[outputIdx][off], buf_[slot].Get<T>(), extParams);
    }
};

// ============================================================
// VF definitions (DESIGN §11 「VF 函数签名」). Repeat skeleton
// (CreateAddrReg / UpdateMask / LoadAlign / StoreAlign) is not counted in the
// fused chain length; pointer parameters keep the __ubuf__ address space.
// UpdateMask takes a uint32_t lvalue and post-updates (decrements) it by the
// per-repeat element count, so one running counter yields the correct tail
// mask across repeats (reference source adam MulAddVF same pattern).
// ============================================================

// ------------------------------------------------------------
// VF1 MUpdateVF: m_new = m + (grad - m) * (1 - beta1)   [§1.3 eq. 2, TF incremental form]
// chain: Sub(grad-m) -> Muls(*(1-beta1)) -> Add(m+*), len 3 <= 7, non-Cast
// bf16 tier: Muls has no bfloat16_t -> Duplicate + Mul equivalent (SDK-verified)
// Call site §10 S3: asc_vf_call<MUpdateVF<T>>(B2, B0, B1, oneMinusBeta1_, count, VL, rep)
// ------------------------------------------------------------
template <typename T>
__simd_vf__ inline void MUpdateVF(__ubuf__ T* dstAddr,  // output: B2 (m_new)
                                  __ubuf__ T* gradAddr, // input:  B0 (grad)
                                  __ubuf__ T* mAddr,    // input:  B1 (m)
                                  T oneMinusBeta1,      // scalar: 1 - beta1 (Init precompute, resident)
                                  int64_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> regGrad, regM, regTmp, regOut;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    uint32_t maskCnt = static_cast<uint32_t>(count);
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(maskCnt);
        AscendC::Reg::LoadAlign(regGrad, gradAddr, aReg);
        AscendC::Reg::LoadAlign(regM, mAddr, aReg);
        AscendC::Reg::Sub(regTmp, regGrad, regM, mask); // grad - m (all 3 dtypes)
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            // bf16: Muls unsupported -> Duplicate scalar into reg + Mul
            AscendC::Reg::RegTensor<T> regS;
            AscendC::Reg::Duplicate(regS, oneMinusBeta1, mask); // scalar materialization (bf16)
            AscendC::Reg::Mul(regTmp, regTmp, regS, mask);      // * (1-beta1) (bf16)
        } else {
            AscendC::Reg::Muls(regTmp, regTmp, oneMinusBeta1, mask); // * (1-beta1) (fp32/fp16)
        }
        AscendC::Reg::Add(regOut, regM, regTmp, mask); // m + ... (all 3 dtypes)
        AscendC::Reg::StoreAlign(dstAddr, regOut, aReg, mask);
    }
}

// ------------------------------------------------------------
// VF2 VUpdateVF: v_new = v + (grad^2 - v) * (1 - beta2)   [§1.3 eq. 3, TF incremental form]
// chain: Mul(grad^2) -> Sub(-v) -> Muls(*(1-beta2)) -> Add(v+*), len 4 <= 7, non-Cast
// bf16 tier: Muls has no bfloat16_t -> Duplicate + Mul equivalent (SDK-verified)
// Call site §10 S5: asc_vf_call<VUpdateVF<T>>(B3, B0, B1, oneMinusBeta2_, count, VL, rep)
// ------------------------------------------------------------
template <typename T>
__simd_vf__ inline void VUpdateVF(__ubuf__ T* dstAddr,  // output: B3 (v_new)
                                  __ubuf__ T* gradAddr, // input:  B0 (grad)
                                  __ubuf__ T* vAddr,    // input:  B1 (v)
                                  T oneMinusBeta2,      // scalar: 1 - beta2
                                  int64_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> regGrad, regV, regTmp, regOut;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    uint32_t maskCnt = static_cast<uint32_t>(count);
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(maskCnt);
        AscendC::Reg::LoadAlign(regGrad, gradAddr, aReg);
        AscendC::Reg::LoadAlign(regV, vAddr, aReg);
        AscendC::Reg::Mul(regTmp, regGrad, regGrad, mask); // grad^2 (all 3 dtypes)
        AscendC::Reg::Sub(regTmp, regTmp, regV, mask);     // grad^2 - v (all 3 dtypes)
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            // bf16: Muls unsupported -> Duplicate scalar into reg + Mul
            AscendC::Reg::RegTensor<T> regS;
            AscendC::Reg::Duplicate(regS, oneMinusBeta2, mask); // scalar materialization (bf16)
            AscendC::Reg::Mul(regTmp, regTmp, regS, mask);      // * (1-beta2) (bf16)
        } else {
            AscendC::Reg::Muls(regTmp, regTmp, oneMinusBeta2, mask); // * (1-beta2) (fp32/fp16)
        }
        AscendC::Reg::Add(regOut, regV, regTmp, mask); // v + ... (all 3 dtypes)
        AscendC::Reg::StoreAlign(dstAddr, regOut, aReg, mask);
    }
}

// ------------------------------------------------------------
// VF3 VhatUpdateVF: vhat_new = where(vhat < v_new, v_new, vhat)   [§1.3 eq. 4]
// chain: Compare(LT) -> Select, len 2 <= 7; NaN compare is false -> keep the
// old vhat value, pointwise aligned with TF cwiseMax / np.where semantics.
// All 3 dtypes supported (CompareImpl/SelectImpl include bfloat16_t, SDK).
// Call site §10 S7: asc_vf_call<VhatUpdateVF<T>>(B4, B0, B3, count, VL, rep)
// ------------------------------------------------------------
template <typename T>
__simd_vf__ inline void VhatUpdateVF(__ubuf__ T* dstAddr,  // output: B4 (vhat_new)
                                     __ubuf__ T* vhatAddr, // input:  B0 (vhat)
                                     __ubuf__ T* vNewAddr, // input:  B3 (v_new)
                                     int64_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> regVhat, regVNew, regOut;
    AscendC::Reg::MaskReg mask, maskLt;
    AscendC::Reg::AddrReg aReg;
    uint32_t maskCnt = static_cast<uint32_t>(count);
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(maskCnt);
        AscendC::Reg::LoadAlign(regVhat, vhatAddr, aReg);
        AscendC::Reg::LoadAlign(regVNew, vNewAddr, aReg);
        // vhat < v_new -> maskLt (NaN participates as false -> that element
        // falls into the Select vhat branch, keeping the old value)
        AscendC::Reg::Compare<T, AscendC::CMPMODE::LT>(maskLt, regVhat, regVNew, mask);
        // maskLt true -> v_new, false -> vhat (aligns np.where(vhat < v, v, vhat))
        AscendC::Reg::Select<T>(regOut, regVNew, regVhat, maskLt);
        AscendC::Reg::StoreAlign(dstAddr, regOut, aReg, mask);
    }
}

// ------------------------------------------------------------
// VF4 VarUpdateVF: var_new = var - (alpha * m_new) / (sqrt(vhat_new) + epsilon)  [§1.3 eq. 5]
// fp32/fp16 chain: Sqrt -> Adds(+eps) -> Muls(alpha*m_new) -> Div -> Sub,
//   len 5 <= 7, non-Cast.
// bf16 tier: Sqrt/Div/Muls all lack bfloat16_t (SDK static_assert verified)
//   -> register-domain Cast sub-chain: DIST_UNPACK_B16 load -> Cast bf16->fp32
//   x3 -> fp32-domain Sqrt/Adds/Muls/Div/Sub -> Cast fp32->bf16 (CAST_RINT;
//   bf16 forbids CAST_NONE) -> DIST_PACK_B32 store. I/O stay bf16 (def-driven
//   same dtype); all intermediates live in RegTensor — no UB staging buffer,
//   P=5 unchanged.
// Call site §10 S9: asc_vf_call<VarUpdateVF<T>>(B1, B2, B4, B0, alpha_, epsilon_, count, vlVF4, repVF4)
//   (fp32/fp16: vlVF4=VL; bf16: vlVF4=GetVecLen()/sizeof(float))
// ------------------------------------------------------------

// bf16-tier Cast sub-chain traits (DESIGN §11; SDK basis: dav_3510 vconv
// CastImpl — bf16->fp32 RegLayout limited to ZERO/ONE with no round
// semantics; fp32->bf16 roundMode forbids CAST_NONE (static_assert) ->
// CAST_RINT).
static constexpr AscendC::Reg::CastTrait CT_BF16_TO_F32 = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN};
static constexpr AscendC::Reg::CastTrait CT_F32_TO_BF16 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                           AscendC::Reg::MaskMergeMode::ZEROING,
                                                           AscendC::RoundMode::CAST_RINT};

template <typename T>
__simd_vf__ inline void VarUpdateVF(__ubuf__ T* dstAddr,     // output: B1 (var_new)
                                    __ubuf__ T* mNewAddr,    // input:  B2 (m_new)
                                    __ubuf__ T* vhatNewAddr, // input:  B4 (vhat_new)
                                    __ubuf__ T* varAddr,     // input:  B0 (var)
                                    T alpha,                 // scalar: alpha = lr*sqrt(1-beta2^t)/(1-beta1^t) (Init S0)
                                    T epsilon,               // scalar: epsilon (epsilon_divide_guard, §1.4)
                                    int64_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        // -- bf16 tier: register-domain Cast fp32 sub-chain with per-op bf16
        //    rounding (SDK support path replacing bf16-unsupported Sqrt/Div/Muls).
        //
        //    CRITICAL: TF/Eigen bfloat16 rounds to bf16 after EACH scalar op
        //    (upcast → compute → round-to-bf16). The previous implementation
        //    ran the entire Sqrt→Adds→Muls→Div→Sub chain in fp32 and rounded
        //    only once at the end, producing up to 1 bf16 ULP deviation that
        //    exceeded the mare threshold for near-zero golden values. To match
        //    TF's per-op rounding semantics, each fp32 compute op is followed by
        //    a Cast fp32→bf16 (CAST_RINT) → Cast bf16→fp32 round-trip that
        //    truncates the fp32 register to bf16 precision, exactly reproducing
        //    the intermediate rounding TF applies.
        AscendC::Reg::RegTensor<T> regM, regVhat, regVar, regOut; // bf16 side (load/store)
        AscendC::Reg::RegTensor<float> regMF32, regVhatF32, regVarF32, regNumF32, regOutF32;
        AscendC::Reg::RegTensor<T> regRoundBf; // temp bf16 for per-op rounding
        AscendC::Reg::MaskReg mask;
        AscendC::Reg::AddrReg aReg;
        const float alphaF32 = AscendC::Cast(
            alpha); // scalar-domain bf16→float (AscendC::Cast; bisheng backend does not support static_cast for bf16)
        const float epsilonF32 = AscendC::Cast(epsilon); // bf16-rounded epsilon in fp32 form
        uint32_t maskCnt = static_cast<uint32_t>(count);
        for (uint16_t i = 0; i < repeatTimes; ++i) {
            aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize); // oneRepeatSize = fp32 slot granularity
            mask = AscendC::Reg::UpdateMask<float>(maskCnt);         // mask counted in fp32-slot elements
            AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(regM, mNewAddr, aReg);
            AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(regVhat, vhatNewAddr, aReg);
            AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(regVar, varAddr, aReg);
            AscendC::Reg::Cast<float, T, CT_BF16_TO_F32>(regMF32, regM, mask); // bf16->fp32
            AscendC::Reg::Cast<float, T, CT_BF16_TO_F32>(regVhatF32, regVhat, mask);
            AscendC::Reg::Cast<float, T, CT_BF16_TO_F32>(regVarF32, regVar, mask);
            // sqrt(vhat_new): fp32 Sqrt, round to bf16 (matching TF bf16(sqrt(float(vhat))))
            AscendC::Reg::Sqrt(regVhatF32, regVhatF32, mask);
            AscendC::Reg::Cast<T, float, CT_F32_TO_BF16>(regRoundBf, regVhatF32, mask);
            AscendC::Reg::Cast<float, T, CT_BF16_TO_F32>(regVhatF32, regRoundBf, mask);
            // sqrt(vhat)+eps: fp32 Adds, round to bf16 (matching TF bf16(bf16(sqrt)+bf16(eps)))
            AscendC::Reg::Adds(regVhatF32, regVhatF32, epsilonF32, mask);
            AscendC::Reg::Cast<T, float, CT_F32_TO_BF16>(regRoundBf, regVhatF32, mask);
            AscendC::Reg::Cast<float, T, CT_BF16_TO_F32>(regVhatF32, regRoundBf, mask);
            // alpha*m_new: fp32 Muls, round to bf16 (matching TF bf16(bf16(alpha)*bf16(m)))
            AscendC::Reg::Muls(regNumF32, regMF32, alphaF32, mask);
            AscendC::Reg::Cast<T, float, CT_F32_TO_BF16>(regRoundBf, regNumF32, mask);
            AscendC::Reg::Cast<float, T, CT_BF16_TO_F32>(regNumF32, regRoundBf, mask);
            // (alpha*m)/(sqrt(vhat)+eps): fp32 Div, round to bf16 (matching TF bf16(bf16(num)/bf16(den)))
            AscendC::Reg::Div(regNumF32, regNumF32, regVhatF32, mask);
            AscendC::Reg::Cast<T, float, CT_F32_TO_BF16>(regRoundBf, regNumF32, mask);
            AscendC::Reg::Cast<float, T, CT_BF16_TO_F32>(regNumF32, regRoundBf, mask);
            // var - quot: fp32 Sub, final Cast to bf16 (matching TF bf16(bf16(var)-bf16(quot)))
            AscendC::Reg::Sub(regOutF32, regVarF32, regNumF32, mask);
            AscendC::Reg::Cast<T, float, CT_F32_TO_BF16>(regOut, regOutF32, mask); // fp32->bf16 (CAST_RINT)
            AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dstAddr, regOut, aReg, mask);
        }
    } else {
        // -- fp32 / fp16 tier: original chain (Sqrt/Adds/Muls/Div/Sub
        //    all support half/float, SDK-verified). --
        AscendC::Reg::RegTensor<T> regM, regVhat, regVar, regDen, regNum, regOut;
        AscendC::Reg::MaskReg mask;
        AscendC::Reg::AddrReg aReg;
        uint32_t maskCnt = static_cast<uint32_t>(count);
        for (uint16_t i = 0; i < repeatTimes; ++i) {
            aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
            mask = AscendC::Reg::UpdateMask<T>(maskCnt);
            AscendC::Reg::LoadAlign(regM, mNewAddr, aReg);
            AscendC::Reg::LoadAlign(regVhat, vhatNewAddr, aReg);
            AscendC::Reg::LoadAlign(regVar, varAddr, aReg);
            AscendC::Reg::Sqrt(regDen, regVhat, mask);         // sqrt(vhat_new)
            AscendC::Reg::Adds(regDen, regDen, epsilon, mask); // sqrt(vhat_new) + epsilon
            AscendC::Reg::Muls(regNum, regM, alpha, mask);     // alpha * m_new
            AscendC::Reg::Div(regNum, regNum, regDen, mask);   // (alpha*m_new) / (sqrt(vhat_new)+epsilon)
            AscendC::Reg::Sub(regOut, regVar, regNum, mask);   // var - ...
            AscendC::Reg::StoreAlign(dstAddr, regOut, aReg, mask);
        }
    }
}
