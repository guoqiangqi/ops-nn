/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Conv3DTransposeV2 一维反卷积的 polyphase compact-K 专用模板。
 *
 * Polyphase 将步长转置卷积分成 s 个普通相位卷积。
 *
 * 数学分相
 *   s = strideW, q = Kw / s, J = Wo + q - 1
 *   k = r + s * t
 *
 *   F tap:  0   1   2   3   ...   s*q-1
 *           |   |   |   |
 *   phase0: 0 -------- s -------- 2s ...       F0[t] = F[s*t]
 *   phase1:     1 -------- 1+s ------- ...     F1[t] = F[1+s*t]
 *      ...
 *   phaseR:         r -------- r+s ----- ...   Fr[t] = F[r+s*t]
 *
 *   Y[b,n,s*u+r] = sum(t) X[b,n,u-t] * F[n,r+s*t]
 *
 * 相位结果与写回
 *   phase 0: P0[0] P0[1] ... P0[J-1] --+
 *   phase 1: P1[0] P1[1] ... P1[J-1] --+--> 交织
 *      ...                               |
 *   phase s-1                            |
 *
 *   Y: P0[0] P1[0] ... P{s-1}[0] P0[1] ... P{s-1}[J-1]
 *
 * 任务空间
 *   task = ((b * nDim) + nTile) * mDim + jTile
 *
 *       jTile  0        1                    mDim-1
 *   b,nTile  +--------+--------+ ... +----------------+
 *            | 唯一输出 [j0,j1)，覆盖 s 个相位       |
 *            +--------+--------+ ... +----------------+
 *
 *   jTile = task % mDim
 *   tmp   = task / mDim
 *   nTile = tmp % nDim
 *   b     = tmp / nDim
 *
 * 数据流与同步
 *
 *              B1 ready                       Output ready
 *   AIV1  ---------------->  AIC  ---------------------------->  AIV0
 *    |                       |                                    |
 *    | GM F                  | GM X[b]                            | wait READY
 *    v                       v                                    v
 *   UB raw -> 相位抽取/NZ -> L1 B1    L1 A1 -> L0A               UB FP32
 *                              |          |                       ^
 *                              +-> L0B -> MMAD FP32 -> L0C        |
 *                                               +-- AIC Fixpipe --+
 *    ^                       |                                    v
 *    |                       |                             相位交织/边界裁剪
 *    |                       |                                    |
 *    +-----------------------+  <---------------------------------+
 *            B1 free                       Output free          GM Y[b]
 *
 * 双 bank 协议
 *   seed : AIC  -> B1_FREE[0], B1_FREE[1]
 *          AIV0 -> OUT_FREE[0], OUT_FREE[1]
 *
 *   B1   : AIV1 wait FREE -> fill -> set READY
 *          AIC  wait READY -> consume -> set FREE
 *
 *   OUT  : AIC  wait FREE -> MMAD/Fixpipe L0C->AIV0 UB -> set READY
 *          AIV0 wait READY -> interleave/store -> set FREE
 *
 *   drain: AIV1 wait 最终 B1_FREE[0/1]
 *          AIC  wait 最终 OUT_FREE[0/1]
 *
 *   all-phase 的 B1 bank 一次承载 s 个 phase；one-phase 每次承载一个 phase。
 *   seed 只在工作组开始时执行，drain 在该组全部 batch/task 完成后执行。
 *
 *   X 批偏移 = b * Cx * Wo，Y 批偏移 = b * Cy * Wi。
 *   F 跨 batch 共享；每个任务独占输出，不使用原子写和跨核归约。
 *   当前 P9 只接收无 bias depthwise；其余输入由 Host 回退公共模板。
 */
#ifndef CONV3D_DX_POLYPHASE_IMPL_H
#define CONV3D_DX_POLYPHASE_IMPL_H

#include "kernel_operator.h"
#include "conv3d_dx_polyphase_contract.h"
#include "op_common/op_kernel/math_util.h"
#include "op_common/op_kernel/platform_util.h"

namespace AscendC {

constexpr uint8_t POLYPHASE_SYNC_MODE = 4;
constexpr uint8_t POLYPHASE_FLAG_ID_MAX = 16;
constexpr uint8_t POLYPHASE_ALL_PHASE_B1 = Conv3DPolyphaseContract::kAllPhaseB1;
constexpr uint8_t POLYPHASE_ONE_PHASE_B1 = Conv3DPolyphaseContract::kOnePhaseB1;
constexpr uint8_t POLYPHASE_ABI_V2 = Conv3DPolyphaseContract::kAbiVersion;
constexpr uint8_t POLYPHASE_BRANCH_S2_PRESERVE = Conv3DPolyphaseContract::kBranchS2Preserve;
constexpr uint32_t POLYPHASE_C0 = 16;
constexpr uint32_t POLYPHASE_VECTOR_BF16 = Ops::Base::GetVRegSize() / sizeof(bfloat16_t);
constexpr uint32_t POLYPHASE_DATA_BLOCK_BYTES = Ops::Base::GetUbBlockSize();
constexpr NdDmaConfig POLYPHASE_NDDMA_CONFIG = {false};
constexpr FixpipeConfig POLYPHASE_COLUMN_MAJOR_UB = {CO2Layout::COLUMN_MAJOR, true};

struct PolyphaseWorkCoord {
    uint32_t batchIdx = 0;
    uint32_t nIdx = 0;
    uint32_t jIdx = 0;
};

struct PolyphaseWorkGeometry {
    uint32_t batchIdx = 0;
    uint32_t nStart = 0;
    uint32_t curN = 0;
    uint64_t uStart = 0;
    uint32_t curJ = 0;
    uint32_t jAlign = 0;
    uint32_t localA1W = 0;
    int64_t xStart = 0;
};

/**
 * raw ND=[N,Kcompact] -> B1 NZ=[Cout1,q,N1,C0,C0]。
 * raw 的 tap 按原核 r+s*t 递增存放；gather 使用 q-1-h，保证 B1 中 h
 * 对应原核 r+s*(q-1-h)，与 Load3D 递增窗口严格配对。
 */
__simd_vf__ inline void PolyphaseFilterDn2Nz(
    __ubuf__ uint16_t* index, __ubuf__ bfloat16_t* raw, __ubuf__ bfloat16_t* nz,
    uint16_t coutBlocks, uint16_t q, uint16_t kCompact)
{
    Reg::RegTensor<uint16_t> indexReg;
    Reg::RegTensor<bfloat16_t> valueReg;
    Reg::MaskReg fullMask = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();
    Reg::LoadAlign(indexReg, index);
    for (uint16_t coutBlock = 0; coutBlock < coutBlocks; ++coutBlock) {
        for (uint16_t h = 0; h < q; ++h) {
            const uint32_t srcBase = static_cast<uint32_t>(coutBlock) * POLYPHASE_C0 * q + (q - 1U - h);
            const uint32_t dstBase =
                (static_cast<uint32_t>(coutBlock) * q + h) * POLYPHASE_C0 * POLYPHASE_C0;
            Reg::Gather<bfloat16_t, bfloat16_t, uint16_t>(valueReg, raw + srcBase, indexReg, fullMask);
            Reg::StoreAlign(nz + dstBase, valueReg, fullMask);
            Reg::Gather<bfloat16_t, bfloat16_t, uint16_t>(
                valueReg, raw + srcBase + 8U * kCompact, indexReg, fullMask);
            Reg::StoreAlign(nz + dstBase + POLYPHASE_VECTOR_BF16, valueReg, fullMask);
        }
    }
}

namespace PolyphaseCompactK {

/**
 * 与注册工程 InterleaveKernelSplitNormal 相同的 s=2 Reg VF 热链。这里保留在
 * 新模板自己的 include 闭包中，避免把上游 helper 所依赖的 Intf/include 上下文
 * 注入旧 0x0B000002 翻译单元。
 */
template <class ReDstT>
__simd_vf__ inline void InterleaveKernelSplitNormal(
    __ubuf__ ReDstT* src0Ptr, __ubuf__ ReDstT* src1Ptr,
    __ubuf__ ReDstT* dst0Ptr, __ubuf__ ReDstT* dst1Ptr,
    uint32_t vfLen, uint32_t doubleVfLen, uint16_t repeatTimes)
{
    Reg::MaskReg preg = Reg::CreateMask<ReDstT, Reg::MaskPattern::ALL>();
    Reg::RegTensor<ReDstT> src0;
    Reg::RegTensor<ReDstT> src1;
    Reg::RegTensor<ReDstT> dst0;
    Reg::RegTensor<ReDstT> dst1;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        Reg::LoadAlign(src0, src0Ptr + i * vfLen);
        Reg::LoadAlign(src1, src1Ptr + i * vfLen);
        Reg::Interleave(dst0, dst1, src0, src1);
        Reg::StoreAlign(dst0Ptr + i * doubleVfLen, dst0, preg);
        Reg::StoreAlign(dst1Ptr + i * doubleVfLen, dst1, preg);
    }
}

} // namespace PolyphaseCompactK

/** s=3/4/5 的 phase-major -> 连续 W 变换。 */
template <uint32_t STRIDE>
__simd_vf__ inline void GatherPhaseMajorToW(
    __ubuf__ uint16_t* index, __ubuf__ bfloat16_t* src, __ubuf__ bfloat16_t* dst,
    uint16_t nAlign, uint16_t mAlign, uint16_t outputRowAlign)
{
    Reg::RegTensor<uint16_t> indexReg;
    Reg::RegTensor<bfloat16_t> valueReg;
    Reg::MaskReg fullMask = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();
    const uint16_t repeats = outputRowAlign / POLYPHASE_VECTOR_BF16;
    for (uint16_t n = 0; n < nAlign; ++n) {
        for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
            const uint32_t vectorOffset = static_cast<uint32_t>(repeat) * POLYPHASE_VECTOR_BF16;
            Reg::LoadAlign(indexReg, index + vectorOffset);
            Reg::Gather<bfloat16_t, bfloat16_t, uint16_t>(
                valueReg, src + static_cast<uint32_t>(n) * mAlign, indexReg, fullMask);
            Reg::StoreAlign(
                dst + static_cast<uint32_t>(n) * outputRowAlign + vectorOffset, valueReg, fullMask);
        }
    }
}

class Conv3dDxOneDimWTilePolyphase {
public:
    using T = bfloat16_t;
    using L0cT = float;

    __aicore__ inline Conv3dDxOneDimWTilePolyphase() {}

    __aicore__ inline void Init(GM_ADDR filter, GM_ADDR dedy, GM_ADDR y,
                                const Conv3DBackpropInputArch35TilingData& tilingData,
                                GM_ADDR bias = nullptr, GM_ADDR workspace = nullptr)
    {
        tiling_ = &tilingData;
        initValid_ = Conv3DPolyphaseContract::IsNoBiasLaunch(
            bias == nullptr, tilingData.reserved[0], tilingData.reserved[1],
            tilingData.reserved[3], tilingData.isBiasFullLoad);
        if (!initValid_) {
            return;
        }
        filterGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(filter));
        dedyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dedy));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
        (void)workspace;
    }

    __aicore__ inline void Process()
    {
        if (!ValidateContract()) {
            return;
        }
        const uint64_t blockIdx = GetAicBlockIdx();
        if (blockIdx >= tiling_->coreNum) {
            return;
        }
        uint64_t workItems = 0U;
        uint64_t rounds = 0U;
        Conv3DPolyphaseContract::WorkCoord firstCoord;
        if (!Conv3DPolyphaseContract::TryGetWorkItems(tiling_->batch, tiling_->nDim, tiling_->mDim, workItems) ||
            !Conv3DPolyphaseContract::TryGetRounds(workItems, tiling_->coreNum, blockIdx, rounds) ||
            rounds == 0U ||
            !Conv3DPolyphaseContract::TryDecodeWork(
                blockIdx, tiling_->batch, tiling_->nDim, tiling_->mDim, firstCoord)) {
            return;
        }
        if ASCEND_IS_AIC_SCALAR {
            ProcessAic(blockIdx);
        }
        if ASCEND_IS_AIV_SCALAR {
            if (GetSubBlockIdx() == 0U) {
                ProcessAiv0(blockIdx);
            } else {
                ProcessAiv1(blockIdx);
            }
        }
    }

private:
    const Conv3DBackpropInputArch35TilingData* tiling_ = nullptr;
    GlobalTensor<T> filterGm_;
    GlobalTensor<T> dedyGm_;
    GlobalTensor<T> yGm_;
    Conv3DPolyphaseContract::PolyphaseGmAccessProof gmAccess_;
    bool initValid_ = false;

    __aicore__ inline static uint32_t MinU32(uint32_t left, uint32_t right)
    {
        return left < right ? left : right;
    }

    __aicore__ inline uint32_t GetQ() const
    {
        return tiling_->stepKa;
    }

    __aicore__ inline uint32_t GetStride() const
    {
        return tiling_->stepKb;
    }

    __aicore__ inline uint32_t GetAlignedCout() const
    {
        return POLYPHASE_C0;
    }

    __aicore__ inline uint32_t GetKCompact() const
    {
        return tiling_->kValueSegment <= Conv3DPolyphaseContract::kUint32Max
                   ? static_cast<uint32_t>(tiling_->kValueSegment)
                   : 0U;
    }

    __aicore__ inline uint32_t GetPhaseB1Elements() const
    {
        return tiling_->baseN * GetKCompact();
    }

    __aicore__ inline uint32_t GetA1Elements() const
    {
        const uint32_t residentM =
            Ops::Base::CeilAlign<uint32_t>(static_cast<uint32_t>(tiling_->singleCoreM), POLYPHASE_C0);
        return GetAlignedCout() * (residentM + GetQ() - 1U);
    }

    __aicore__ inline uint32_t GetB1OffsetBytes() const
    {
        return Ops::Base::CeilAlign<uint32_t>(
            GetA1Elements() * static_cast<uint32_t>(sizeof(T)), POLYPHASE_DATA_BLOCK_BYTES);
    }

    __aicore__ inline uint32_t GetB1BankElements() const
    {
        return GetPhaseB1Elements() *
               (tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1 ? GetStride() : 1U);
    }

    __aicore__ inline uint64_t GetWorkItems() const
    {
        uint64_t workItems = 0U;
        return Conv3DPolyphaseContract::TryGetWorkItems(
                   tiling_->batch, tiling_->nDim, tiling_->mDim, workItems)
                   ? workItems
                   : 0U;
    }

    __aicore__ inline uint64_t GetRounds(uint64_t blockIdx) const
    {
        const uint64_t items = GetWorkItems();
        uint64_t rounds = 0U;
        return Conv3DPolyphaseContract::TryGetRounds(items, tiling_->coreNum, blockIdx, rounds)
                   ? rounds
                   : 0U;
    }

    __aicore__ inline bool DecodeWork(uint64_t basic, PolyphaseWorkCoord& coord) const
    {
        Conv3DPolyphaseContract::WorkCoord decoded;
        if (!Conv3DPolyphaseContract::TryDecodeWork(
                basic, tiling_->batch, tiling_->nDim, tiling_->mDim, decoded)) {
            return false;
        }
        coord.batchIdx = decoded.batch;
        coord.nIdx = decoded.n;
        coord.jIdx = decoded.m;
        return true;
    }

    __aicore__ inline void DeriveGeometry(const PolyphaseWorkCoord& coord,
                                          PolyphaseWorkGeometry& geometry) const
    {
        geometry.batchIdx = coord.batchIdx;
        geometry.nStart = coord.nIdx * tiling_->baseN;
        geometry.curN = MinU32(tiling_->baseN, tiling_->cin - geometry.nStart);
        geometry.uStart = static_cast<uint64_t>(coord.jIdx) * tiling_->singleCoreM;
        const uint64_t j = static_cast<uint64_t>(tiling_->wo) + GetQ() - 1U;
        geometry.curJ = MinU32(
            static_cast<uint32_t>(tiling_->singleCoreM), static_cast<uint32_t>(j - geometry.uStart));
        geometry.jAlign = Ops::Base::CeilAlign<uint32_t>(geometry.curJ, POLYPHASE_C0);
        geometry.localA1W = geometry.jAlign + GetQ() - 1U;
        int64_t xEnd = 0;
        (void)Conv3DPolyphaseContract::TrySignedWindow(
            geometry.uStart, GetQ() - 1U, geometry.localA1W, geometry.xStart, xEnd);
    }

    __aicore__ inline void DeriveInnerGeometry(const PolyphaseWorkGeometry& bundle, uint32_t inner,
                                               PolyphaseWorkGeometry& tile) const
    {
        tile.batchIdx = bundle.batchIdx;
        tile.nStart = bundle.nStart;
        tile.curN = bundle.curN;
        tile.uStart = bundle.uStart + inner;
        tile.curJ = MinU32(tiling_->baseM, bundle.curJ - inner);
        tile.jAlign = Ops::Base::CeilAlign<uint32_t>(tile.curJ, POLYPHASE_C0);
        // 尾块仍使用固定 baseM pitch。
        tile.localA1W = tiling_->baseM + GetQ() - 1U;
        int64_t xEnd = 0;
        (void)Conv3DPolyphaseContract::TrySignedWindow(
            tile.uStart, GetQ() - 1U, tile.localA1W, tile.xStart, xEnd);
    }

    __aicore__ inline bool ValidateContract()
    {
        if (tiling_ == nullptr || !initValid_) {
            return false;
        }
        const uint32_t q = GetQ();
        const uint32_t stride = GetStride();
        const uint32_t alignedCout = GetAlignedCout();
        const uint32_t kCompact = GetKCompact();
        if (tiling_->reserved[0] != POLYPHASE_ABI_V2 ||
            tiling_->reserved[1] != POLYPHASE_BRANCH_S2_PRESERVE ||
            tiling_->reserved[3] != 0U ||
            tiling_->enableVecTrans != 1U ||
            (tiling_->enableFullLoad != POLYPHASE_ALL_PHASE_B1 &&
             tiling_->enableFullLoad != POLYPHASE_ONE_PHASE_B1) ||
            tiling_->batch == 0U || tiling_->cin == 0U || tiling_->cout == 0U || tiling_->group == 0U ||
            tiling_->cin % tiling_->group != 0U || tiling_->cout % tiling_->group != 0U ||
            tiling_->wo == 0U || tiling_->wi == 0U || tiling_->wk == 0U ||
            tiling_->baseN != Conv3DPolyphaseContract::kBaseN ||
            tiling_->di != 1U || tiling_->hi != 1U || tiling_->dout != 1U || tiling_->ho != 1U ||
            tiling_->dk != 1U || tiling_->hk != 1U || tiling_->dilationD != 1U ||
            tiling_->dilationH != 1U || tiling_->dilationW != 1U || tiling_->padFront != 0U ||
            tiling_->padBack != 0U || tiling_->padUp != 0U || tiling_->padDown != 0U ||
            tiling_->padLeft != 0U || tiling_->padRight != 0U ||
            !Conv3DPolyphaseContract::IsSupportedStride(stride) || q == 0U || alignedCout == 0U ||
            kCompact == 0U || tiling_->baseM == 0U || (tiling_->baseM & 15U) != 0U ||
            tiling_->baseM > tiling_->singleCoreM ||
            tiling_->baseK == 0U || tiling_->singleCoreM == 0U ||
            tiling_->singleCoreM > Conv3DPolyphaseContract::kUint32Max ||
            tiling_->coreNum == 0U || tiling_->coreNum > Conv3DPolyphaseContract::kUint32Max ||
            tiling_->mDim == 0U || tiling_->nDim == 0U) {
            return false;
        }

        if (!Conv3DPolyphaseContract::TryProvePolyphaseGmAccess(
                tiling_->batch, tiling_->cout, tiling_->cin, tiling_->group,
                tiling_->wo, tiling_->wi, tiling_->wk, sizeof(T), sizeof(T),
                sizeof(T), gmAccess_)) {
            return false;
        }

        uint64_t strideQ = 0U;
        uint64_t woMinusOne = 0U;
        uint64_t wiPrefix = 0U;
        uint64_t expectedWi = 0U;
        uint64_t qC0 = 0U;
        uint64_t expectedKCompact = 0U;
        uint64_t expectedSegments = 0U;
        uint64_t expectedTail = 0U;
        uint64_t j = 0U;
        uint64_t stripeAlign = 0U;
        uint64_t nDimNumerator = 0U;
        uint64_t mDimNumerator = 0U;
        uint64_t workItems = 0U;
        uint64_t a1Width = 0U;
        uint64_t a1Elements = 0U;
        uint64_t a1Bytes = 0U;
        uint64_t b1Offset = 0U;
        uint64_t phaseB1Elements = 0U;
        uint64_t residentB1Elements = 0U;
        uint64_t l0AElements = 0U;
        uint64_t l0BElements = 0U;
        uint64_t l0CElements = 0U;
        uint64_t outputSlot = 0U;
        uint64_t outputRow = 0U;
        uint64_t outputRowAlign = 0U;
        uint64_t outputSource = 0U;
        uint64_t outputTransform = 0U;
        uint64_t lastBundleStart = 0U;
        uint64_t lastInnerStart = 0U;
        uint64_t signedWindowWidth = 0U;
        int64_t signedWindowStart = 0;
        int64_t signedWindowEnd = 0;
        if (!Conv3DDxSafeMath::TryMulU64(stride, q, strideQ) || strideQ != tiling_->wk ||
            !Conv3DDxSafeMath::TrySubU64(tiling_->wo, 1U, woMinusOne) ||
            !Conv3DDxSafeMath::TryMulU64(woMinusOne, stride, wiPrefix) ||
            !Conv3DDxSafeMath::TryAddU64(wiPrefix, tiling_->wk, expectedWi) ||
            expectedWi != tiling_->wi ||
            !Conv3DDxSafeMath::TryMulU64(q, POLYPHASE_C0, qC0) || qC0 == 0U ||
            tiling_->baseK % qC0 != 0U ||
            !Conv3DDxSafeMath::TryMulU64(alignedCout, q, expectedKCompact) ||
            expectedKCompact != kCompact ||
            !Conv3DDxSafeMath::TryAddU64(
                kCompact / tiling_->baseK, static_cast<uint64_t>(kCompact % tiling_->baseK != 0U),
                expectedSegments) || expectedSegments != tiling_->kSegment ||
            !Conv3DPolyphaseContract::TryKSegmentTail(
                kCompact, tiling_->baseK, tiling_->kSegment, expectedTail) ||
            expectedTail != tiling_->kSegmentTail ||
            !Conv3DDxSafeMath::TryAddU64(tiling_->wo, q - 1U, j) ||
            j > Conv3DPolyphaseContract::kUint32Max ||
            !Conv3DDxSafeMath::TryCeilAlignU64(tiling_->singleCoreM, POLYPHASE_C0, stripeAlign) ||
            stripeAlign != tiling_->singleCoreM ||
            stripeAlign > Conv3DPolyphaseContract::kUint16Max ||
            !Conv3DDxSafeMath::TryAddU64(tiling_->cin, tiling_->baseN - 1U, nDimNumerator) ||
            nDimNumerator / tiling_->baseN != tiling_->nDim ||
            !Conv3DDxSafeMath::TryAddU64(j, tiling_->singleCoreM - 1U, mDimNumerator) ||
            mDimNumerator / tiling_->singleCoreM != tiling_->mDim ||
            !Conv3DPolyphaseContract::TryGetWorkItems(
                tiling_->batch, tiling_->nDim, tiling_->mDim, workItems) ||
            tiling_->coreNum > workItems || tiling_->baseM > Conv3DPolyphaseContract::kUint16Max ||
            tiling_->baseK > Conv3DPolyphaseContract::kMmadKFieldMax ||
            alignedCout > Conv3DPolyphaseContract::kUint16Max || POLYPHASE_VECTOR_BF16 == 0U ||
            !Conv3DDxSafeMath::TryAddU64(tiling_->singleCoreM, q - 1U, a1Width) ||
            a1Width > Conv3DPolyphaseContract::kLoadDataA1WFieldMax ||
            !Conv3DDxSafeMath::TryMulU64(alignedCout, a1Width, a1Elements) ||
            !Conv3DDxSafeMath::TryMulU64(a1Elements, sizeof(T), a1Bytes) ||
            !Conv3DDxSafeMath::TryCeilAlignU64(
                a1Bytes, POLYPHASE_DATA_BLOCK_BYTES, b1Offset) ||
            !Conv3DDxSafeMath::TryMulU64(
                Conv3DPolyphaseContract::kBaseN, kCompact, phaseB1Elements) ||
            !Conv3DDxSafeMath::TryMulU64(
                phaseB1Elements,
                tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1 ? stride : 1U,
                residentB1Elements) ||
            !Conv3DDxSafeMath::TryMulU64(tiling_->baseM, tiling_->baseK, l0AElements) ||
            !Conv3DDxSafeMath::TryMulU64(tiling_->baseN, tiling_->baseK, l0BElements) ||
            !Conv3DDxSafeMath::TryMulU64(tiling_->baseM, tiling_->baseN, l0CElements) ||
            !Conv3DDxSafeMath::TryMulU64(tiling_->baseN, stripeAlign, outputSlot) ||
            !Conv3DDxSafeMath::TryMulU64(stride, stripeAlign, outputRow)) {
            return false;
        }
        if (stride == 2U) {
            outputRowAlign = outputRow;
        } else if (!Conv3DDxSafeMath::TryCeilAlignU64(
                       outputRow, POLYPHASE_VECTOR_BF16, outputRowAlign)) {
            return false;
        }
        if (!Conv3DDxSafeMath::TryMulU64(stride, outputSlot, outputSource) ||
            !Conv3DDxSafeMath::TryMulU64(tiling_->baseN, outputRowAlign, outputTransform) ||
            tiling_->singleCoreM % tiling_->baseM != 0U ||
            !Conv3DDxSafeMath::TryMulU64(
                tiling_->mDim - 1U, tiling_->singleCoreM, lastBundleStart) ||
            !Conv3DDxSafeMath::TryAddU64(
                lastBundleStart, tiling_->singleCoreM - tiling_->baseM, lastInnerStart) ||
            !Conv3DDxSafeMath::TryAddU64(tiling_->baseM, q - 1U, signedWindowWidth) ||
            !Conv3DPolyphaseContract::TrySignedWindow(
                lastInnerStart, q - 1U, signedWindowWidth, signedWindowStart, signedWindowEnd) ||
            a1Elements > Conv3DPolyphaseContract::kUint32Max ||
            b1Offset > Conv3DPolyphaseContract::kUint32Max ||
            phaseB1Elements > Conv3DPolyphaseContract::kUint32Max ||
            residentB1Elements > Conv3DPolyphaseContract::kUint32Max ||
            l0AElements > Conv3DPolyphaseContract::kUint32Max ||
            l0BElements > Conv3DPolyphaseContract::kUint32Max ||
            l0CElements > Conv3DPolyphaseContract::kUint32Max ||
            outputSource > Conv3DPolyphaseContract::kUint32Max ||
            outputTransform > Conv3DPolyphaseContract::kUint32Max) {
            return false;
        }

        const bool depthwiseShape = tiling_->group == tiling_->cin &&
                                    tiling_->group == tiling_->cout &&
                                    tiling_->enlarge == POLYPHASE_C0 &&
                                    tiling_->isBiasFullLoad == 0U;
        const bool preserveFields = tiling_->baseN == Conv3DPolyphaseContract::kBaseN &&
                                    tiling_->bl1Pbuffer == Conv3DPolyphaseContract::kB1Pbuffer &&
                                    tiling_->reserved[2] == Conv3DPolyphaseContract::kB1Pbuffer;
        return depthwiseShape && preserveFields &&
               tiling_->al0Pbuffer == 2U && tiling_->bl0Pbuffer == 2U && tiling_->cl0Pbuffer == 1U &&
               !tiling_->enableSplitK && !tiling_->useUbAccumForSplitK && tiling_->kSUseWorkSpace == 0U;
    }

    template <typename DataType>
    __aicore__ inline void ZeroL1(const LocalTensor<DataType>& tensor) const
    {
        InitConstValueParams<DataType> params;
        params.repeatTimes = 1;
        params.blockNum = static_cast<uint16_t>(
            tensor.GetSize() * sizeof(DataType) / POLYPHASE_DATA_BLOCK_BYTES);
        params.dstGap = 0;
        params.initValue = static_cast<DataType>(0);
        Fill(tensor, params);
    }

    __aicore__ inline void LoadA1(const PolyphaseWorkGeometry& geometry, LocalTensor<T>& a1) const
    {
        ZeroL1(a1);
        int64_t end = 0;
        int64_t ignoredStart = 0;
        if (!Conv3DPolyphaseContract::TrySignedWindow(
                geometry.uStart, GetQ() - 1U, geometry.localA1W, ignoredStart, end)) {
            return;
        }
        const int64_t validStart = geometry.xStart > 0 ? geometry.xStart : 0;
        const int64_t sourceLast = static_cast<int64_t>(tiling_->wo) - 1;
        const int64_t validEnd = end < sourceLast ? end : sourceLast;
        if (validStart <= validEnd) {
            const uint32_t srcCols = static_cast<uint32_t>(validEnd - validStart + 1);
            const uint32_t dstCol = static_cast<uint32_t>(validStart - geometry.xStart);
            uint64_t srcOffset = 0U;
            if (!Conv3DPolyphaseContract::TryNcdhwElementRange(
                    geometry.batchIdx, geometry.nStart, static_cast<uint64_t>(validStart),
                    geometry.curN, srcCols, tiling_->batch, tiling_->cout, tiling_->wo,
                    gmAccess_.x.batchStrideElements, gmAccess_.x.elementCount, srcOffset)) {
                return;
            }
            Dn2NzParams params;
            params.dnNum = 1;
            params.nValue = static_cast<uint16_t>(srcCols);
            params.dValue = geometry.curN;
            params.srcDnMatrixStride = tiling_->wo;
            params.srcDValue = tiling_->wo;
            params.dstNzMatrixStride = geometry.localA1W * POLYPHASE_C0;
            params.dstNzC0Stride = static_cast<uint16_t>(geometry.localA1W);
            params.dstNzNStride = 1;
            DataCopy(a1[dstCol * POLYPHASE_C0], dedyGm_[srcOffset], params);
        }
        PipeBarrier<PIPE_MTE2>();
    }

    __aicore__ inline void LoadA1ToA2(const PolyphaseWorkGeometry& geometry, uint32_t innerStart,
                                      uint32_t mAlign, uint32_t kOffset, uint32_t curK,
                                      LocalTensor<T>& a1, LocalTensor<T>& a2) const
    {
        LoadData3DParamsV2<T> params;
        params.filterH = 1;
        params.filterW = static_cast<uint8_t>(GetQ());
        params.filterSizeH = false;
        params.filterSizeW = false;
        params.dilationFilterH = 1;
        params.dilationFilterW = 1;
        params.channelSize = static_cast<uint16_t>(GetAlignedCout());
        params.l1H = 1;
        params.l1W = static_cast<uint16_t>(geometry.localA1W);
        params.padList[0] = 0;
        params.padList[1] = 0;
        params.padList[2] = 0;
        params.padList[3] = 255;
        params.strideH = 1;
        params.strideW = 1;
        params.mStartPt = static_cast<uint16_t>(innerStart);
        params.mExtension = static_cast<uint16_t>(mAlign);
        params.kStartPt = static_cast<uint16_t>(kOffset);
        params.kExtension = static_cast<uint16_t>(curK);
        params.enTranspose = false;
        params.enSmallK = false;
        params.fMatrixCtrl = false;
        LoadDataRepeatParamWithStride repeat;
        repeat.repeatStride = 0;
        repeat.repeatTime = 1;
        repeat.repeatMode = 0;
        repeat.dstStride = static_cast<uint16_t>(Ops::Base::CeilDiv<uint64_t>(mAlign, POLYPHASE_C0));
        SetLoadDataRepeatWithStride(repeat);
        LoadDataWithStride(a2, a1, params);
    }

    __aicore__ inline void LoadB1ToB2(uint32_t kOffset, uint32_t curK,
                                      uint32_t curN, LocalTensor<T>& b1, LocalTensor<T>& b2) const
    {
        const uint32_t q = GetQ();
        const uint32_t firstCoutBlock = kOffset / (q * POLYPHASE_C0);
        const uint32_t coutBlocks = curK / (q * POLYPHASE_C0);
        const uint32_t nFracPitch = tiling_->baseN / POLYPHASE_C0;
        const uint32_t nFracCur = static_cast<uint32_t>(Ops::Base::CeilDiv<uint64_t>(curN, POLYPHASE_C0));
        LoadData2DParamsV2 params;
        params.ifTranspose = false;
        params.srcStride = static_cast<uint16_t>(nFracPitch);
        params.mStep = static_cast<uint16_t>(nFracCur);
        params.dstStride = static_cast<uint16_t>(nFracCur);
        params.mStartPosition = 0;
        params.kStep = static_cast<uint16_t>(q);
        for (uint32_t block = 0; block < coutBlocks; ++block) {
            params.kStartPosition = static_cast<uint16_t>((firstCoutBlock + block) * q);
            LoadData(b2[block * q * nFracCur * POLYPHASE_C0 * POLYPHASE_C0], b1, params);
        }
    }

    __aicore__ inline void ComputePhaseTile(const PolyphaseWorkGeometry& geometry, uint32_t innerStart,
                                            uint32_t curM, uint32_t outputStride, LocalTensor<T>& a1, LocalTensor<T>& b1,
                                            LocalTensor<T>& phaseOut) const
    {
        const uint32_t mAlign = Ops::Base::CeilAlign<uint32_t>(curM, POLYPHASE_C0);
        LocalTensor<L0cT> c0(TPosition::CO1, 0, tiling_->baseM * tiling_->baseN);
        const uint32_t a2BankElements = tiling_->baseM * tiling_->baseK;
        const uint32_t b2BankElements = tiling_->baseN * tiling_->baseK;
        // 单 bank 连续覆写会让后一 K 步与前一 MMAD 的 L0A 消费形成硬件风险。
        // 与官方 small-kernel 一致，A2/B2 使用双缓冲并为每个 bank 保留独立事件。
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        bool firstK = true;
        uint32_t kOrdinal = 0;
        for (uint32_t kOffset = 0; kOffset < GetKCompact(); kOffset += tiling_->baseK, ++kOrdinal) {
            const uint32_t curK = MinU32(tiling_->baseK, GetKCompact() - kOffset);
            const uint32_t bank = kOrdinal & 1U;
            const event_t event = static_cast<event_t>(bank);
            LocalTensor<T> a2(TPosition::A2, bank * a2BankElements * sizeof(T), a2BankElements);
            LocalTensor<T> b2(TPosition::B2, bank * b2BankElements * sizeof(T), b2BankElements);
            WaitFlag<HardEvent::M_MTE1>(event);
            LoadA1ToA2(geometry, innerStart, mAlign, kOffset, curK, a1, a2);
            LoadB1ToB2(kOffset, curK, geometry.curN, b1, b2);
            SetFlag<HardEvent::MTE1_M>(event);
            WaitFlag<HardEvent::MTE1_M>(event);
            MmadParams mm;
            mm.m = static_cast<uint16_t>(mAlign);
            mm.n = static_cast<uint16_t>(
                Ops::Base::CeilDiv<uint64_t>(geometry.curN, POLYPHASE_C0) * POLYPHASE_C0);
            mm.k = static_cast<uint16_t>(curK);
            mm.cmatrixInitVal = firstK;
            mm.cmatrixSource = false;
            mm.isBias = false;
            Mmad(c0, a2, b2, mm);
            // 必须等待本次 MMAD 完整消费 L0A/L0B 后再置 M_MTE1；否则第三个 K
            // 段复用双缓冲 bank 时会覆盖仍在读取的数据，表现为非确定性分相位误差。
            PipeBarrier<PIPE_M>();
            firstK = false;
            SetFlag<HardEvent::M_MTE1>(event);
        }
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        SetFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(0));

        FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> fix;
        fix.params.dnNum = 1;
        fix.params.srcNzMatrixStride = 0;
        fix.params.dstDnMatrixStride = 0;
        fix.params.srcNzC0Stride = 1;
        fix.mSize = static_cast<uint16_t>(mAlign);
        fix.nSize = static_cast<uint16_t>(POLYPHASE_C0);
        fix.srcStride = static_cast<uint16_t>(mAlign);
        fix.dstStride = static_cast<uint16_t>(outputStride);
        fix.quantPre = QuantMode_t::F322BF16;
        Fixpipe<T, L0cT, POLYPHASE_COLUMN_MAJOR_UB>(phaseOut, c0, fix);
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    }

    __aicore__ inline void ComputePhaseTileToUb(const PolyphaseWorkGeometry& geometry, uint32_t innerStart,
                                                uint32_t curM, uint32_t mAlign, uint32_t outputStride,
                                                uint32_t outputBank, uint32_t phase, uint32_t outputInnerOffset,
                                                LocalTensor<T>& a1, LocalTensor<T>& b1) const
    {
        const uint32_t slotElements = tiling_->baseN * mAlign;
        const uint32_t bankBytes = GetOutputBankBytes(mAlign);
        const uint32_t phaseBytes = slotElements * sizeof(T);
        const uint32_t offsetBytes = outputBank * bankBytes + phase * phaseBytes +
                                     outputInnerOffset * sizeof(T);
        LocalTensor<T> phaseOut(TPosition::VECIN, offsetBytes, slotElements);
        ComputePhaseTile(geometry, innerStart, curM, outputStride, a1, b1, phaseOut);
    }

    __aicore__ inline void SeedAicProtocol() const
    {
        // B-free: AIC flag 16+b 映射到 AIV1 flag b。
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX);
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + 1U);
    }

    __aicore__ inline void DrainAicProtocol() const
    {
        // 等待 AIV0 对两个输出 bank 的最终释放。
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(0);
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(1);
    }

    __aicore__ inline void ProcessAicAllPhase(uint64_t blockIdx) const
    {
        const uint64_t rounds = GetRounds(blockIdx);
        uint64_t basic = blockIdx;
        uint32_t outputOrdinal = 0;
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        SeedAicProtocol();
        for (uint64_t round = 0; round < rounds; ++round, basic += tiling_->coreNum) {
            PolyphaseWorkCoord coord;
            PolyphaseWorkGeometry geometry;
            if (!DecodeWork(basic, coord)) {
                return;
            }
            DeriveGeometry(coord, geometry);
            const uint32_t workBank = static_cast<uint32_t>(round & 1U);
            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
            LocalTensor<T> a1(TPosition::A1, 0, GetA1Elements());
            LoadA1(geometry, a1);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
            CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + workBank);
            for (uint32_t inner = 0; inner < geometry.curJ; inner += tiling_->baseM) {
                const uint32_t curM = MinU32(tiling_->baseM, geometry.curJ - inner);
                const uint32_t outputBank = outputOrdinal & 1U;
                CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
                for (uint32_t phase = 0; phase < GetStride(); ++phase) {
                    const uint32_t bOffset = GetB1OffsetBytes() +
                        (workBank * GetB1BankElements() + phase * GetPhaseB1Elements()) * sizeof(T);
                    LocalTensor<T> b1(TPosition::B1, bOffset, GetPhaseB1Elements());
                    ComputePhaseTileToUb(geometry, inner, curM,
                                         Ops::Base::CeilAlign<uint32_t>(tiling_->baseM, POLYPHASE_C0),
                                         Ops::Base::CeilAlign<uint32_t>(tiling_->baseM, POLYPHASE_C0),
                                         outputBank, phase, 0U,
                                         a1, b1);
                }
                CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
                ++outputOrdinal;
            }
            CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + workBank);
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        }
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        DrainAicProtocol();
    }

    __aicore__ inline void ProcessAicOnePhase(uint64_t blockIdx) const
    {
        const uint64_t rounds = GetRounds(blockIdx);
        uint64_t basic = blockIdx;
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        SeedAicProtocol();
        for (uint64_t round = 0; round < rounds; ++round, basic += tiling_->coreNum) {
            PolyphaseWorkCoord coord;
            PolyphaseWorkGeometry geometry;
            if (!DecodeWork(basic, coord)) {
                return;
            }
            DeriveGeometry(coord, geometry);
            const uint32_t outputBank = static_cast<uint32_t>(round & 1U);
            const uint32_t stripeAlign =
                Ops::Base::CeilAlign<uint32_t>(static_cast<uint32_t>(tiling_->singleCoreM), POLYPHASE_C0);
            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
            LocalTensor<T> a1(TPosition::A1, 0, GetA1Elements());
            LoadA1(geometry, a1);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
            CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
            uint32_t phaseOrdinal = static_cast<uint32_t>(round * GetStride());
            for (uint32_t phase = 0; phase < GetStride(); ++phase, ++phaseOrdinal) {
                const uint32_t bBank = phaseOrdinal & 1U;
                CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + bBank);
                const uint32_t bOffset = GetB1OffsetBytes() + bBank * GetB1BankElements() * sizeof(T);
                LocalTensor<T> b1(TPosition::B1, bOffset, GetPhaseB1Elements());
                for (uint32_t inner = 0; inner < geometry.curJ; inner += tiling_->baseM) {
                    const uint32_t curM = MinU32(tiling_->baseM, geometry.curJ - inner);
                    ComputePhaseTileToUb(geometry, inner, curM, stripeAlign, stripeAlign, outputBank, phase, inner,
                                         a1, b1);
                }
                CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + bBank);
            }
            CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        }
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        DrainAicProtocol();
    }

    __aicore__ inline void ProcessAic(uint64_t blockIdx) const
    {
        if (tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1) {
            ProcessAicAllPhase(blockIdx);
        } else {
            ProcessAicOnePhase(blockIdx);
        }
    }

    __aicore__ inline void SetFilterGatherIndex(LocalTensor<uint16_t>& index) const
    {
        const uint32_t q = GetQ();
        const uint32_t kCompact = GetKCompact();
        // B1 的 16x16 分形内存序是 N-lane 在外、K-lane 在内。
        // 一个 VReg 先收集前 8 个 N lane 的完整 16 个 K lane；第二个 VReg
        // 复用相同索引并把 raw 基址推进 8*Kcompact。
        for (uint32_t n = 0; n < 8U; ++n) {
            for (uint32_t cout = 0; cout < POLYPHASE_C0; ++cout) {
                index.SetValue(n * POLYPHASE_C0 + cout,
                    static_cast<uint16_t>(n * kCompact + cout * q));
            }
        }
        const event_t event = static_cast<event_t>(0);
        SetFlag<HardEvent::S_V>(event);
        WaitFlag<HardEvent::S_V>(event);
    }

    __aicore__ inline void PackFilterPhase(const PolyphaseWorkGeometry& geometry, uint32_t phase,
                                           uint32_t bOffsetBytes) const
    {
        const uint32_t rawElements = GetPhaseB1Elements();
        const uint32_t rawBytes = rawElements * sizeof(T);
        LocalTensor<T> raw(TPosition::VECIN, 0, rawElements);
        LocalTensor<T> nz(TPosition::VECIN, rawBytes, rawElements);
        LocalTensor<uint16_t> index(TPosition::VECIN, 2U * rawBytes, POLYPHASE_VECTOR_BF16);
        Duplicate<T>(raw, static_cast<T>(0), rawElements);
        event_t event = static_cast<event_t>(0);
        SetFlag<HardEvent::V_MTE2>(event);
        WaitFlag<HardEvent::V_MTE2>(event);
        NdDmaParams<T, 2> params;
        params.loopInfo.loopSize[0] = GetQ();
        params.loopInfo.loopSrcStride[0] = GetStride();
        params.loopInfo.loopDstStride[0] = 1;
        params.loopInfo.loopSize[1] = geometry.curN;
        params.loopInfo.loopSrcStride[1] = tiling_->wk;
        params.loopInfo.loopDstStride[1] = (POLYPHASE_C0 + 1U) * GetQ();
        const uint64_t srcOffset = static_cast<uint64_t>(geometry.nStart) * tiling_->wk + phase;
        DataCopy<T, 2, POLYPHASE_NDDMA_CONFIG>(raw, filterGm_[srcOffset], params);
        event = static_cast<event_t>(0);
        SetFlag<HardEvent::MTE2_V>(event);
        WaitFlag<HardEvent::MTE2_V>(event);
        PolyphaseFilterDn2Nz(
            reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()),
            reinterpret_cast<__ubuf__ T*>(raw.GetPhyAddr()),
            reinterpret_cast<__ubuf__ T*>(nz.GetPhyAddr()),
            static_cast<uint16_t>(GetAlignedCout() / POLYPHASE_C0),
            static_cast<uint16_t>(GetQ()), static_cast<uint16_t>(GetKCompact()));
        event = static_cast<event_t>(0);
        SetFlag<HardEvent::V_MTE3>(event);
        WaitFlag<HardEvent::V_MTE3>(event);
        LocalTensor<T> b1(TPosition::B1, bOffsetBytes, GetPhaseB1Elements());
        DataCopy(b1, nz, GetPhaseB1Elements());
        // 下一相位会复用同一 raw/nz UB，必须等本次 MTE3 完成后再让 V 覆写。
        event = static_cast<event_t>(0);
        SetFlag<HardEvent::MTE3_V>(event);
        WaitFlag<HardEvent::MTE3_V>(event);
    }

    __aicore__ inline void ProcessAiv1(uint64_t blockIdx) const
    {
        const uint64_t rounds = GetRounds(blockIdx);
        uint64_t basic = blockIdx;
        LocalTensor<uint16_t> index(TPosition::VECIN, 2U * GetPhaseB1Elements() * sizeof(T),
                                    POLYPHASE_VECTOR_BF16);
        SetFilterGatherIndex(index);
        NdDmaDci();
        uint32_t phaseOrdinal = 0;
        for (uint64_t round = 0; round < rounds; ++round, basic += tiling_->coreNum) {
            PolyphaseWorkCoord coord;
            PolyphaseWorkGeometry geometry;
            if (!DecodeWork(basic, coord)) {
                return;
            }
            DeriveGeometry(coord, geometry);
            if (tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1) {
                const uint32_t bank = static_cast<uint32_t>(round & 1U);
                CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                for (uint32_t phase = 0; phase < GetStride(); ++phase) {
                    const uint32_t bOffset = GetB1OffsetBytes() +
                        (bank * GetB1BankElements() + phase * GetPhaseB1Elements()) * sizeof(T);
                    PackFilterPhase(geometry, phase, bOffset);
                }
                CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
            } else {
                for (uint32_t phase = 0; phase < GetStride(); ++phase, ++phaseOrdinal) {
                    const uint32_t bank = phaseOrdinal & 1U;
                    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                    const uint32_t bOffset = GetB1OffsetBytes() + bank * GetB1BankElements() * sizeof(T);
                    PackFilterPhase(geometry, phase, bOffset);
                    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                }
            }
        }
        // 两个 bank 都必须由 AIC 最终消费后才允许 kernel 退出。
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(0);
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(1);
    }

    __aicore__ inline uint32_t GetOutputRowAlign(uint32_t mAlign) const
    {
        // s=2 的 Interleave 产物是紧凑 [N, 2M]；s=3/4/5 的逐行 Gather 才需向量补齐。
        return GetStride() == 2U ? GetStride() * mAlign :
                                  Ops::Base::CeilAlign<uint32_t>(GetStride() * mAlign, POLYPHASE_VECTOR_BF16);
    }

    __aicore__ inline uint32_t GetOutputBankElements(uint32_t mAlign) const
    {
        const uint32_t slot = tiling_->baseN * mAlign;
        const uint32_t dst = tiling_->baseN * GetOutputRowAlign(mAlign);
        const uint32_t index = GetStride() == 2U ? 0U : GetOutputRowAlign(mAlign);
        return GetStride() * slot + dst + index;
    }

    __aicore__ inline uint32_t GetOutputSourceOffsetBytes(uint32_t mAlign,
                                                          uint32_t outputBank) const
    {
        return outputBank * GetOutputBankBytes(mAlign);
    }

    __aicore__ inline uint32_t GetOutputTransformOffsetBytes(uint32_t mAlign,
                                                              uint32_t outputBank) const
    {
        const uint32_t bankBase = outputBank * GetOutputBankBytes(mAlign);
        const uint32_t phaseBytes = GetStride() * tiling_->baseN * mAlign * sizeof(T);
        return bankBase + phaseBytes;
    }

    __aicore__ inline uint32_t GetOutputIndexOffsetBytes(uint32_t mAlign,
                                                           uint32_t outputBank) const
    {
        const uint32_t outputRowAlign = GetOutputRowAlign(mAlign);
        return GetOutputTransformOffsetBytes(mAlign, outputBank) +
               tiling_->baseN * outputRowAlign * sizeof(T);
    }

    __aicore__ inline uint32_t GetOutputBankBytes(uint32_t mAlign) const
    {
        return GetOutputBankElements(mAlign) * sizeof(T);
    }

    __aicore__ inline void SetOutputGatherIndex(LocalTensor<uint16_t>& index, uint32_t mAlign,
                                                uint32_t outputRowAlign) const
    {
        const uint32_t slotElements = tiling_->baseN * mAlign;
        const uint32_t valid = GetStride() * mAlign;
        for (uint32_t w = 0; w < outputRowAlign; ++w) {
            const uint32_t src = w < valid ? (w % GetStride()) * slotElements + w / GetStride() : 0U;
            index.SetValue(w, static_cast<uint16_t>(src));
        }
        const event_t event = static_cast<event_t>(0);
        SetFlag<HardEvent::S_V>(event);
        WaitFlag<HardEvent::S_V>(event);
    }

    __aicore__ inline void TransformAndStore(const PolyphaseWorkGeometry& geometry, uint32_t innerStart,
                                             uint32_t curM, uint32_t mAlign, uint32_t outputBank) const
    {
        const uint32_t slotElements = tiling_->baseN * mAlign;
        const uint32_t outputRowAlign = GetOutputRowAlign(mAlign);
        const uint32_t dstOffsetBytes = GetOutputTransformOffsetBytes(mAlign, outputBank);
        LocalTensor<T> dst(TPosition::VECIN, dstOffsetBytes, tiling_->baseN * outputRowAlign);
        const uint32_t srcOffsetBytes = GetOutputSourceOffsetBytes(mAlign, outputBank);
        LocalTensor<T> src(TPosition::VECIN, srcOffsetBytes, GetStride() * slotElements);
        if (GetStride() == 2U) {
            const uint32_t vfLen = POLYPHASE_VECTOR_BF16;
            const uint16_t repeats =
                static_cast<uint16_t>(Ops::Base::CeilDiv<uint64_t>(slotElements, vfLen));
            PolyphaseCompactK::InterleaveKernelSplitNormal<T>(
                reinterpret_cast<__ubuf__ T*>(src.GetPhyAddr()),
                reinterpret_cast<__ubuf__ T*>(src[slotElements].GetPhyAddr()),
                reinterpret_cast<__ubuf__ T*>(dst.GetPhyAddr()),
                reinterpret_cast<__ubuf__ T*>(dst[vfLen].GetPhyAddr()),
                vfLen, vfLen * 2U, repeats);
        } else {
            const uint32_t indexOffsetBytes = GetOutputIndexOffsetBytes(mAlign, outputBank);
            LocalTensor<uint16_t> index(TPosition::VECIN, indexOffsetBytes, outputRowAlign);
            SetOutputGatherIndex(index, mAlign, outputRowAlign);
            switch (GetStride()) {
            case 3U:
                GatherPhaseMajorToW<3>(reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(src.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(dst.GetPhyAddr()), POLYPHASE_C0,
                    static_cast<uint16_t>(mAlign), static_cast<uint16_t>(outputRowAlign));
                break;
            case 4U:
                GatherPhaseMajorToW<4>(reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(src.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(dst.GetPhyAddr()), POLYPHASE_C0,
                    static_cast<uint16_t>(mAlign), static_cast<uint16_t>(outputRowAlign));
                break;
            case 5U:
                GatherPhaseMajorToW<5>(reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(src.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(dst.GetPhyAddr()), POLYPHASE_C0,
                    static_cast<uint16_t>(mAlign), static_cast<uint16_t>(outputRowAlign));
                break;
            default:
                return;
            }
        }
        const event_t event = static_cast<event_t>(0);
        SetFlag<HardEvent::V_MTE3>(event);
        WaitFlag<HardEvent::V_MTE3>(event);
        const uint32_t validW = GetStride() * curM;
        DataCopyExtParams copy;
        copy.blockCount = static_cast<uint16_t>(geometry.curN);
        copy.blockLen = validW * sizeof(T);
        // UB 侧 srcStride 以 32B dataBlock 为单位，而 GM 侧
        // dstStride 以 Byte 为单位。两者不能共用字节口径。
        copy.srcStride = (outputRowAlign - validW) * sizeof(T) / POLYPHASE_DATA_BLOCK_BYTES;
        copy.dstStride = (tiling_->wi - validW) * sizeof(T);
        uint64_t outputPosition = 0U;
        uint64_t gmOffset = 0U;
        if (!Conv3DDxSafeMath::TryAddU64(geometry.uStart, innerStart, outputPosition) ||
            !Conv3DDxSafeMath::TryMulU64(GetStride(), outputPosition, outputPosition) ||
            !Conv3DPolyphaseContract::TryNcdhwElementRange(
                geometry.batchIdx, geometry.nStart, outputPosition, geometry.curN, validW,
                tiling_->batch, tiling_->cin, tiling_->wi, gmAccess_.y.batchStrideElements,
                gmAccess_.y.elementCount, gmOffset)) {
            return;
        }
        DataCopyPad<T>(yGm_[gmOffset], dst, copy);
    }

    __aicore__ inline void SeedAiv0Protocol() const
    {
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(0);
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(1);
    }

    __aicore__ inline void ProcessAiv0(uint64_t blockIdx) const
    {
        const uint64_t rounds = GetRounds(blockIdx);
        uint64_t basic = blockIdx;
        uint32_t outputOrdinal = 0;
        SeedAiv0Protocol();
        for (uint64_t round = 0; round < rounds; ++round, basic += tiling_->coreNum) {
            PolyphaseWorkCoord coord;
            PolyphaseWorkGeometry geometry;
            if (!DecodeWork(basic, coord)) {
                return;
            }
            DeriveGeometry(coord, geometry);
            if (tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1) {
                const uint32_t mAlign = Ops::Base::CeilAlign<uint32_t>(tiling_->baseM, POLYPHASE_C0);
                for (uint32_t inner = 0; inner < geometry.curJ; inner += tiling_->baseM) {
                    const uint32_t curM = MinU32(tiling_->baseM, geometry.curJ - inner);
                    const uint32_t bank = outputOrdinal & 1U;
                    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_V>(bank);
                    TransformAndStore(geometry, inner, curM, mAlign, bank);
                    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                    ++outputOrdinal;
                }
            } else {
                const uint32_t bank = static_cast<uint32_t>(round & 1U);
                const uint32_t mAlign =
                    Ops::Base::CeilAlign<uint32_t>(static_cast<uint32_t>(tiling_->singleCoreM), POLYPHASE_C0);
                CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_V>(bank);
                TransformAndStore(geometry, 0, geometry.curJ, mAlign, bank);
                CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
            }
        }
        // AIC drain 会消费最终两次 free；此处无需 PIPE_ALL 或全核 barrier。
    }
};

} // namespace AscendC

#endif
