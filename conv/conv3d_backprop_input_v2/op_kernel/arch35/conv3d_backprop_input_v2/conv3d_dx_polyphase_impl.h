/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Conv3DBackpropInputV2 一维反卷积的 polyphase compact-K 专用模板。
 *
 * 本模板只处理 host 端 0x0B000004 严格筛选的 BF16/NCDHW 场景。设
 * s=strideW、q=Wk/s、J=Wo+q-1，则每个相位独立计算
 *   Y_r[n, u] = bias[n] + sum_{c,t} X[c, u-t] * F[c,n,r+s*t]。
 * 相邻 J tile 的 q-1 个输入 halo 由各 tile 重复载入，输出区间互斥，
 * 不使用 workspace、atomic 或跨核 K 归约。
 */
#ifndef CONV3D_DX_POLYPHASE_IMPL_H
#define CONV3D_DX_POLYPHASE_IMPL_H

#include <type_traits>

#include "conv3d_dx_polyphase_common.h"

namespace AscendC {

constexpr uint8_t POLYPHASE_SYNC_MODE = 4;
constexpr uint8_t POLYPHASE_FLAG_ID_MAX = 16;
constexpr uint8_t POLYPHASE_ALL_PHASE_B1 = Conv3DPolyphaseContract::kAllPhaseB1;
constexpr uint8_t POLYPHASE_ONE_PHASE_B1 = Conv3DPolyphaseContract::kOnePhaseB1;
constexpr uint8_t POLYPHASE_ABI_V2 = Conv3DPolyphaseContract::kAbiVersion;
constexpr uint8_t POLYPHASE_BRANCH_S2_PRESERVE = Conv3DPolyphaseContract::kBranchS2Preserve;
constexpr uint8_t POLYPHASE_BRANCH_GROUP_RETILE = Conv3DPolyphaseContract::kBranchGroupRetile;
constexpr uint8_t POLYPHASE_BRANCH_DENSE_NZ_REUSE = Conv3DPolyphaseContract::kBranchDenseNzReuse;
constexpr uint8_t POLYPHASE_BRANCH_DENSE_NZ_INGRESS = Conv3DPolyphaseContract::kBranchDenseNzIngress;
// Dense bias is accumulated separately in FP32 on the vector side.  The
// original BT-fed MMAD path is retained for the legacy/fallback kernels; the
// compact-K route uses this bit to avoid putting a large-magnitude bias into
// the cube reduction tree before the final BF16 cast.  That distinction is
// material for cancellation-heavy BF16 outputs near zero.
constexpr uint8_t POLYPHASE_POST_BIAS = Conv3DPolyphaseContract::kPostBias;
constexpr uint32_t POLYPHASE_C0 = 16;
constexpr uint32_t POLYPHASE_VECTOR_BYTES = VECTOR_REG_WIDTH;
constexpr uint32_t POLYPHASE_VECTOR_BF16 = VECTOR_REG_WIDTH / sizeof(bfloat16_t);
constexpr uint32_t POLYPHASE_INDEX_BYTES = VECTOR_REG_WIDTH;
constexpr uint32_t POLYPHASE_L1_ALIGN_BYTES = 32;
constexpr uint32_t POLYPHASE_BIAS_ALIGN_BYTES = 64;
constexpr uint64_t POLYPHASE_DQ_SCALAR_ONE = 0x3F800000ULL;
constexpr NdDmaConfig POLYPHASE_NDDMA_CONFIG = {false};
constexpr FixpipeConfig POLYPHASE_COLUMN_MAJOR_UB = {CO2Layout::COLUMN_MAJOR, true};

struct PolyphaseWorkCoord {
    uint32_t nIdx = 0;
    uint32_t jIdx = 0;
};

struct PolyphaseWorkGeometry {
    uint32_t nStart = 0;
    uint32_t curN = 0;
    uint32_t uStart = 0;
    uint32_t curJ = 0;
    uint32_t jAlign = 0;
    uint32_t localA1W = 0;
    int32_t xStart = 0;
};

/**
 * raw ND=[N,Kcompact] -> B1 NZ=[Cout1,q,N1,C0,C0]。
 * raw 的 tap 按原核 r+s*t 递增存放；gather 使用 q-1-h，保证 B1 中 h
 * 对应原核 r+s*(q-1-h)，与 Load3D 递增窗口严格配对。
 */
__simd_vf__ inline void PolyphaseDenseDn2Nz(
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

/**
 * Dense filter packing for the post-bias precision path.
 *
 * The CPU reference first performs one GEMM for every physical filter tap
 * (the reduction is over input channels) and only then lets col2vol add the
 * tap results.  The compact-K path normally interleaves the q taps in one
 * K-axis reduction.  For dense+bias work that reduction can differ at a
 * cancellation point by enough to change a BF16 result.  Keep the same
 * compact storage size, but make the B1 K-fractals tap-major so the kernel
 * can issue one channel-only MMAD per tap and accumulate the q results in
 * C0.  The depthwise path keeps the original packer and reduction contract.
 */
__simd_vf__ inline void PolyphaseDenseTapMajorDn2Nz(
    __ubuf__ uint16_t* index, __ubuf__ bfloat16_t* raw, __ubuf__ bfloat16_t* nz,
    uint16_t coutBlocks, uint16_t q, uint16_t kCompact)
{
    Reg::RegTensor<uint16_t> indexReg;
    Reg::RegTensor<bfloat16_t> valueReg;
    Reg::MaskReg fullMask = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();
    Reg::LoadAlign(indexReg, index);
    for (uint16_t coutBlock = 0; coutBlock < coutBlocks; ++coutBlock) {
        for (uint16_t h = 0; h < q; ++h) {
            const uint32_t srcBase = static_cast<uint32_t>(coutBlock) * POLYPHASE_C0 * q +
                                     (q - 1U - h);
            const uint32_t tapBlock = static_cast<uint32_t>(h) * coutBlocks + coutBlock;
            const uint32_t dstBase = tapBlock * POLYPHASE_C0 * POLYPHASE_C0;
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

// Reg VF is target-only.  Keeping the trait and the VF body behind the
// positive DAV-3510 guard prevents xasc's combined host pass from seeing
// device-only CastTrait/Reg declarations while preserving a real device
// implementation in the kernel translation unit.  P8 fuses the phase-major
// gather, FP32 bias add, and BF16 cast directly into the W-major destination.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
constexpr Reg::CastTrait POLYPHASE_BIAS_CAST_TRAIT = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::NO_SAT,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

__simd_vf__ inline void PolyphaseDenseGatherBiasCastVf(
    __ubuf__ float* source, __ubuf__ bfloat16_t* destination, __ubuf__ float* bias,
    __ubuf__ uint32_t* index, uint32_t mAlign, uint32_t outputRowAlign, uint32_t baseN)
{
    constexpr uint32_t kVlenFp32 = POLYPHASE_VECTOR_BYTES / sizeof(float);
    for (uint32_t n = 0; n < baseN; ++n) {
        Reg::RegTensor<float> biasReg;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(biasReg, bias + n);
        for (uint32_t chunkOffset = 0; chunkOffset < outputRowAlign; chunkOffset += kVlenFp32) {
            uint32_t remaining = outputRowAlign - chunkOffset;
            Reg::MaskReg mask = Reg::UpdateMask<float>(remaining);
            Reg::RegTensor<uint32_t> indexReg;
            Reg::RegTensor<float> gatheredReg;
            Reg::RegTensor<bfloat16_t> castReg;
            Reg::LoadAlign<uint32_t>(indexReg, index + chunkOffset);
            // The FP32 producer writes each stride-two N row as the two
            // phase rows back-to-back.  Keep the shared index row
            // phase-relative while advancing the gather base over the
            // complete stride-two row; otherwise n=1 would alias phase-1 of
            // n=0 and produce alternating-lane corruption on device.  P8's
            // stride-three source remains phase-major and therefore retains
            // the original n*mAlign base.
            const uint32_t sourceRowStride = outputRowAlign == 2U * mAlign ?
                2U * mAlign : mAlign;
            __ubuf__ float* sourceRow = source + n * mAlign;
            if (sourceRowStride != mAlign) {
                sourceRow += n * mAlign;
            }
            Reg::Gather<float, float, uint32_t>(
                gatheredReg, sourceRow, indexReg, mask);
            Reg::Add(gatheredReg, gatheredReg, biasReg, mask);
            Reg::Cast<bfloat16_t, float, POLYPHASE_BIAS_CAST_TRAIT>(castReg, gatheredReg, mask);
            Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(
                destination + n * outputRowAlign + chunkOffset, castReg, mask);
        }
    }
}
#endif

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
        hasBias_ = bias != nullptr;
        filterGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(filter));
        dedyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dedy));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
        if (hasBias_) {
            biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias));
        }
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
        if ASCEND_IS_AIC_SCALAR {
            if (IsDenseNzReuse()) {
                ProcessAicDenseNzReuse(blockIdx);
            } else {
                ProcessAic(blockIdx);
            }
        }
        if ASCEND_IS_AIV_SCALAR {
            if (GetSubBlockIdx() == 0U) {
                if (IsDenseNzReuse()) {
                    ProcessAiv0DenseScatter(blockIdx);
                } else {
                    ProcessAiv0(blockIdx);
                }
            } else {
                if (IsDenseNzReuse()) {
                    ProcessAiv1DenseNz(blockIdx);
                } else {
                    ProcessAiv1(blockIdx);
                }
            }
        }
    }

private:
    const Conv3DBackpropInputArch35TilingData* tiling_ = nullptr;
    GlobalTensor<T> filterGm_;
    GlobalTensor<T> dedyGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<float> biasGm_;
    bool hasBias_ = false;

    __aicore__ inline static uint32_t MinU32(uint32_t left, uint32_t right)
    {
        return left < right ? left : right;
    }

    __aicore__ inline static uint32_t AlignUp(uint32_t value, uint32_t align)
    {
        return (value + align - 1U) / align * align;
    }

    __aicore__ inline static uint64_t CeilDiv(uint64_t value, uint64_t divisor)
    {
        return value / divisor + static_cast<uint64_t>(value % divisor != 0U);
    }

    __aicore__ inline bool IsDepthwise() const
    {
        return !hasBias_ && tiling_->group == tiling_->cin && tiling_->group == tiling_->cout;
    }

    __aicore__ inline bool IsDenseNzReuse() const
    {
        return tiling_->reserved[0] == POLYPHASE_ABI_V2 &&
               tiling_->reserved[1] == POLYPHASE_BRANCH_DENSE_NZ_REUSE;
    }

    __aicore__ inline bool IsDenseNzIngress() const
    {
        return tiling_->reserved[0] == POLYPHASE_ABI_V2 &&
               tiling_->reserved[1] == POLYPHASE_BRANCH_DENSE_NZ_INGRESS;
    }

    // Branch 4 uses the fused Reg VF for the q=2 dense-NZ stride-two and
    // stride-three shapes.  Other branch-4 shapes retain their original
    // per-bank layout and scalar epilogue.
    __aicore__ inline bool IsDenseNzIngressStride2() const
    {
        return IsDenseNzIngress() && GetStride() == 2U;
    }

    __aicore__ inline bool IsDenseNzIngressStride3() const
    {
        return IsDenseNzIngress() && GetStride() == 3U;
    }

    __aicore__ inline bool IsDenseNzIngressFused() const
    {
        return IsDenseNzIngressStride2() || IsDenseNzIngressStride3();
    }

    __aicore__ inline bool IsPostBias() const
    {
        return hasBias_ && tiling_->reserved[3] == POLYPHASE_POST_BIAS;
    }

    __aicore__ inline uint32_t GetB1BankCount() const
    {
        return IsDenseNzReuse() ? tiling_->bl1Pbuffer : 2U;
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
        return IsDepthwise() ? POLYPHASE_C0 : AlignUp(tiling_->cout, POLYPHASE_C0);
    }

    __aicore__ inline uint32_t GetKCompact() const
    {
        return static_cast<uint32_t>(tiling_->kValueSegment);
    }

    __aicore__ inline uint32_t GetPhaseB1Elements() const
    {
        return tiling_->baseN * GetKCompact();
    }

    __aicore__ inline uint32_t GetA1Elements() const
    {
        const uint32_t residentM = IsDenseNzReuse() ? tiling_->baseM :
            AlignUp(static_cast<uint32_t>(tiling_->singleCoreM), POLYPHASE_C0);
        return GetAlignedCout() * (residentM + GetQ() - 1U);
    }

    __aicore__ inline uint32_t GetB1OffsetBytes() const
    {
        return AlignUp(GetA1Elements() * sizeof(T), POLYPHASE_L1_ALIGN_BYTES);
    }

    __aicore__ inline uint32_t GetB1BankElements() const
    {
        if (IsDenseNzReuse()) {
            return GetPhaseB1Elements();
        }
        return GetPhaseB1Elements() *
               (tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1 ? GetStride() : 1U);
    }

    __aicore__ inline uint32_t GetBiasOffsetBytes() const
    {
        return AlignUp(GetB1OffsetBytes() + GetB1BankCount() * GetB1BankElements() * sizeof(T),
                       POLYPHASE_BIAS_ALIGN_BYTES);
    }

    __aicore__ inline uint32_t GetBiasElements() const
    {
        return AlignUp(tiling_->baseN * sizeof(float), POLYPHASE_BIAS_ALIGN_BYTES) / sizeof(float);
    }

    __aicore__ inline uint64_t GetWorkItems() const
    {
        return static_cast<uint64_t>(tiling_->nDim) * tiling_->mDim;
    }

    __aicore__ inline uint64_t GetRounds(uint64_t blockIdx) const
    {
        const uint64_t items = GetWorkItems();
        const uint64_t base = items / tiling_->coreNum;
        const uint64_t tail = items - base * tiling_->coreNum;
        return base + static_cast<uint64_t>(blockIdx < tail);
    }

    __aicore__ inline void DecodeWork(uint64_t basic, PolyphaseWorkCoord& coord) const
    {
        coord.jIdx = static_cast<uint32_t>(basic % tiling_->mDim);
        coord.nIdx = static_cast<uint32_t>(basic / tiling_->mDim);
    }

    __aicore__ inline void DeriveGeometry(const PolyphaseWorkCoord& coord,
                                          PolyphaseWorkGeometry& geometry) const
    {
        geometry.nStart = coord.nIdx * tiling_->baseN;
        geometry.curN = MinU32(tiling_->baseN, tiling_->cin - geometry.nStart);
        geometry.uStart = coord.jIdx * static_cast<uint32_t>(tiling_->singleCoreM);
        const uint32_t j = tiling_->wo + GetQ() - 1U;
        geometry.curJ = MinU32(static_cast<uint32_t>(tiling_->singleCoreM), j - geometry.uStart);
        geometry.jAlign = AlignUp(geometry.curJ, POLYPHASE_C0);
        geometry.localA1W = geometry.jAlign + GetQ() - 1U;
        geometry.xStart = static_cast<int32_t>(geometry.uStart) - static_cast<int32_t>(GetQ() - 1U);
    }

    __aicore__ inline void DeriveInnerGeometry(const PolyphaseWorkGeometry& bundle, uint32_t inner,
                                               PolyphaseWorkGeometry& tile) const
    {
        tile.nStart = bundle.nStart;
        tile.curN = bundle.curN;
        tile.uStart = bundle.uStart + inner;
        tile.curJ = MinU32(tiling_->baseM, bundle.curJ - inner);
        tile.jAlign = AlignUp(tile.curJ, POLYPHASE_C0);
        // dense resident A1 按固定 baseM 分配；尾块也使用相同 pitch，避免 Load3D 字段漂移。
        tile.localA1W = tiling_->baseM + GetQ() - 1U;
        tile.xStart = static_cast<int32_t>(tile.uStart) - static_cast<int32_t>(GetQ() - 1U);
    }

    __aicore__ inline bool ValidateContract() const
    {
        const uint32_t q = GetQ();
        const uint32_t stride = GetStride();
        const uint32_t alignedCout = GetAlignedCout();
        const uint32_t kCompact = GetKCompact();
        const bool groupShape = IsDepthwise() && tiling_->enlarge == POLYPHASE_C0;
        const bool denseShape = hasBias_ && tiling_->group == 1U && tiling_->isBiasFullLoad == 1U;
        const bool branchValid = tiling_->reserved[1] == POLYPHASE_BRANCH_S2_PRESERVE ||
                                 tiling_->reserved[1] == POLYPHASE_BRANCH_GROUP_RETILE ||
                                 tiling_->reserved[1] == POLYPHASE_BRANCH_DENSE_NZ_REUSE ||
                                 tiling_->reserved[1] == POLYPHASE_BRANCH_DENSE_NZ_INGRESS;
        const bool denseNzFields = !IsDenseNzReuse() ||
            (denseShape && tiling_->cout % POLYPHASE_C0 == 0U &&
             (tiling_->baseN == 16U || tiling_->baseN == 32U) &&
             (tiling_->bl1Pbuffer == 1U || tiling_->bl1Pbuffer == 2U) &&
             tiling_->reserved[2] == tiling_->bl1Pbuffer);
        const bool denseNzIngressFields = !IsDenseNzIngress() ||
            (denseShape && GetQ() == 2U && tiling_->cout % POLYPHASE_C0 == 0U &&
             tiling_->cout <= 384U && tiling_->baseN == POLYPHASE_C0 &&
             tiling_->bl1Pbuffer == 2U && tiling_->reserved[2] == tiling_->bl1Pbuffer);
        const bool preserveFields = IsDenseNzReuse() ||
            (tiling_->baseN == 16U && tiling_->bl1Pbuffer == 2U);
        return tiling_->reserved[0] == POLYPHASE_ABI_V2 && branchValid &&
               tiling_->reserved[3] == static_cast<uint8_t>(hasBias_ ? POLYPHASE_POST_BIAS : 0U) &&
               tiling_->enableVecTrans == 1U &&
               (tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1 ||
                tiling_->enableFullLoad == POLYPHASE_ONE_PHASE_B1) &&
               tiling_->batch == 1U && tiling_->di == 1U && tiling_->hi == 1U && tiling_->dout == 1U &&
               tiling_->ho == 1U && tiling_->dk == 1U && tiling_->hk == 1U && tiling_->dilationD == 1U &&
               tiling_->dilationH == 1U && tiling_->dilationW == 1U && tiling_->padFront == 0U &&
               tiling_->padBack == 0U && tiling_->padUp == 0U && tiling_->padDown == 0U &&
               tiling_->padLeft == 0U && tiling_->padRight == 0U && stride >= 2U && stride <= 5U &&
               q != 0U && tiling_->wk == stride * q &&
               tiling_->wi == (tiling_->wo - 1U) * stride + tiling_->wk &&
               tiling_->baseM != 0U && (tiling_->baseM & 15U) == 0U && denseNzFields &&
               denseNzIngressFields && preserveFields &&
               tiling_->al0Pbuffer == 2U && tiling_->bl0Pbuffer == 2U && tiling_->cl0Pbuffer == 1U &&
               tiling_->baseK != 0U && tiling_->baseK % (q * POLYPHASE_C0) == 0U &&
               kCompact == alignedCout * q && tiling_->kSegment == CeilDiv(kCompact, tiling_->baseK) &&
               tiling_->kSegmentTail == kCompact - (tiling_->kSegment - 1U) * tiling_->baseK &&
               !tiling_->enableSplitK && !tiling_->useUbAccumForSplitK && tiling_->kSUseWorkSpace == 0U &&
               tiling_->coreNum != 0U && tiling_->coreNum <= 28U && tiling_->mDim != 0U &&
               tiling_->nDim != 0U && (denseShape || groupShape);
    }

    template <typename DataType>
    __aicore__ inline void ZeroL1(const LocalTensor<DataType>& tensor) const
    {
        InitConstValueParams<DataType> params;
        params.repeatTimes = 1;
        params.blockNum = static_cast<uint16_t>(tensor.GetSize() * sizeof(DataType) / ONE_BLK_SIZE);
        params.dstGap = 0;
        params.initValue = static_cast<DataType>(0);
        Fill(tensor, params);
    }

    __aicore__ inline void LoadA1(const PolyphaseWorkGeometry& geometry, LocalTensor<T>& a1) const
    {
        ZeroL1(a1);
        const int32_t validStart = geometry.xStart > 0 ? geometry.xStart : 0;
        const int32_t end = geometry.xStart + static_cast<int32_t>(geometry.localA1W) - 1;
        const int32_t validEnd = end < static_cast<int32_t>(tiling_->wo) - 1 ? end :
                                 static_cast<int32_t>(tiling_->wo) - 1;
        if (validStart <= validEnd) {
            const uint32_t srcCols = static_cast<uint32_t>(validEnd - validStart + 1);
            const uint32_t dstCol = static_cast<uint32_t>(validStart - geometry.xStart);
            const uint32_t channelStart = IsDepthwise() ? geometry.nStart : 0U;
            const uint32_t curCout = IsDepthwise() ? geometry.curN : tiling_->cout;
            const uint64_t srcOffset = static_cast<uint64_t>(channelStart) * tiling_->wo + validStart;
            Dn2NzParams params;
            params.dnNum = 1;
            params.nValue = static_cast<uint16_t>(srcCols);
            params.dValue = curCout;
            params.srcDnMatrixStride = tiling_->wo;
            params.srcDValue = tiling_->wo;
            params.dstNzMatrixStride = geometry.localA1W * POLYPHASE_C0;
            params.dstNzC0Stride = static_cast<uint16_t>(geometry.localA1W);
            params.dstNzNStride = 1;
            DataCopy(a1[dstCol * POLYPHASE_C0], dedyGm_[srcOffset], params);
        }
        PipeBarrier<PIPE_MTE2>();
    }

    __aicore__ inline void LoadBias(const PolyphaseWorkGeometry& geometry,
                                    LocalTensor<float>& biasL1, LocalTensor<L0cT>& biasBT) const
    {
        ZeroL1(biasL1);
        const uint16_t blockBytes = static_cast<uint16_t>(geometry.curN * sizeof(float));
        DataCopyParams copyParams(1, blockBytes, 0, 0);
        const uint8_t rightPadding = static_cast<uint8_t>(
            AlignUp(blockBytes, ONE_BLK_SIZE) / sizeof(float) - geometry.curN);
        DataCopyPadParams padParams(true, 0, rightPadding, 0);
        DataCopyPad<float>(biasL1, biasGm_[geometry.nStart], copyParams, padParams);
        PipeBarrier<PIPE_MTE2>();
        // biasL1 由 MTE2 写、biasBT 紧接着由 MTE1 读，必须建立跨流水依赖；
        // 仅有 PIPE_MTE2 barrier 不能阻止 MTE1 读到上一次 kernel 遗留的 L1 数据。
        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
        const uint32_t blocks = AlignUp(geometry.curN * sizeof(float), POLYPHASE_BIAS_ALIGN_BYTES) / ONE_BLK_SIZE;
        DataCopyParams btParams(1, static_cast<uint16_t>(blocks), 0, 0);
        DataCopy(biasBT, biasL1, btParams);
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
        repeat.dstStride = static_cast<uint16_t>(CeilDiv(mAlign, POLYPHASE_C0));
        SetLoadDataRepeatWithStride(repeat);
        LoadDataWithStride(a2, a1, params);
    }

    __aicore__ inline void LoadA1ToA2Tap(const PolyphaseWorkGeometry& geometry, uint32_t innerStart,
                                         uint32_t mAlign, uint32_t channelOffset, uint32_t curK,
                                         uint32_t tap, LocalTensor<T>& a1, LocalTensor<T>& a2) const
    {
        LoadData3DParamsV2<T> params;
        params.filterH = 1;
        params.filterW = 1;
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
        // The regular filterW=q load exposes the local input window in
        // ascending W order.  Its h-th column is paired with the reversed
        // physical tap (q-1-h) by the packer above.  With filterW=1 there is
        // no implicit reversal, so select the same h-th column directly.
        params.mStartPt = static_cast<uint16_t>(innerStart + tap);
        params.mExtension = static_cast<uint16_t>(mAlign);
        params.kStartPt = static_cast<uint16_t>(channelOffset);
        params.kExtension = static_cast<uint16_t>(curK);
        params.enTranspose = false;
        params.enSmallK = false;
        params.fMatrixCtrl = false;
        LoadDataRepeatParamWithStride repeat;
        repeat.repeatStride = 0;
        repeat.repeatTime = 1;
        repeat.repeatMode = 0;
        repeat.dstStride = static_cast<uint16_t>(CeilDiv(mAlign, POLYPHASE_C0));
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
        const uint32_t nFracCur = static_cast<uint32_t>(CeilDiv(curN, POLYPHASE_C0));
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

    __aicore__ inline void LoadB1ToB2Tap(uint32_t channelOffset, uint32_t curK,
                                         uint32_t curN, uint32_t tap,
                                         LocalTensor<T>& b1, LocalTensor<T>& b2) const
    {
        const uint32_t channelBlocks = curK / POLYPHASE_C0;
        const uint32_t inputBlocks = GetAlignedCout() / POLYPHASE_C0;
        const uint32_t nFracPitch = tiling_->baseN / POLYPHASE_C0;
        const uint32_t nFracCur = static_cast<uint32_t>(CeilDiv(curN, POLYPHASE_C0));
        const uint32_t b1TapOffset = tap * inputBlocks * POLYPHASE_C0 * POLYPHASE_C0;
        LoadData2DParamsV2 params;
        params.ifTranspose = false;
        params.srcStride = static_cast<uint16_t>(nFracPitch);
        params.mStep = static_cast<uint16_t>(nFracCur);
        params.dstStride = static_cast<uint16_t>(nFracCur);
        params.mStartPosition = 0;
        params.kStep = 1;
        for (uint32_t block = 0; block < channelBlocks; ++block) {
            params.kStartPosition = static_cast<uint16_t>(channelOffset / POLYPHASE_C0 + block);
            LoadData(b2[block * nFracCur * POLYPHASE_C0 * POLYPHASE_C0],
                     b1[b1TapOffset], params);
        }
    }

    template <typename OutputT>
    __aicore__ inline void ComputeDensePhaseTilePostBias(
        const PolyphaseWorkGeometry& geometry, uint32_t innerStart, uint32_t curM,
        uint32_t outputStride, LocalTensor<T>& a1, LocalTensor<T>& b1,
        LocalTensor<OutputT>& phaseOut) const
    {
        const uint32_t mAlign = AlignUp(curM, POLYPHASE_C0);
        LocalTensor<L0cT> c0(TPosition::CO1, 0, tiling_->baseM * tiling_->baseN);
        const uint32_t q = GetQ();
        // baseK is a q*C0 multiple in the compact ABI.  The dense post-bias
        // branch widens the channel-only MMAD to the largest aligned width
        // that the existing compact-K tiling can expose per physical tap.
        // Keep taps and channels as separate loop levels: the reduction is
        // still channel-only for each tap, followed by tap accumulation in
        // L0C, rather than reducing [channel,tap] as one compact-K axis.
        const uint32_t denseChannelTile = MinU32(GetAlignedCout(), tiling_->baseK / GetQ());
        const uint32_t a2CapacityElements = tiling_->baseM * denseChannelTile;
        const uint32_t b2CapacityElements = tiling_->baseN * denseChannelTile;
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        bool firstK = true;
        uint32_t kOrdinal = 0;
        // The reference col2vol walks the physical kernel-W index in
        // ascending order.  B1 h is the reversed window index (h=0 carries
        // physical tap q-1), so visit h in descending order to retain the
        // same tap accumulation order after the channel-only MMAD.
        for (uint32_t tapDown = q; tapDown > 0U; --tapDown) {
            const uint32_t tap = tapDown - 1U;
            for (uint32_t channelOffset = 0; channelOffset < GetAlignedCout();
                 channelOffset += denseChannelTile, ++kOrdinal) {
                const uint32_t curK = MinU32(denseChannelTile, GetAlignedCout() - channelOffset);
                const uint32_t bank = kOrdinal & 1U;
                const event_t event = static_cast<event_t>(bank);
                LocalTensor<T> a2(TPosition::A2, bank * a2CapacityElements * sizeof(T),
                                  a2CapacityElements);
                LocalTensor<T> b2(TPosition::B2, bank * b2CapacityElements * sizeof(T),
                                  b2CapacityElements);
                WaitFlag<HardEvent::M_MTE1>(event);
                LoadA1ToA2Tap(geometry, innerStart, mAlign, channelOffset, curK, tap, a1, a2);
                LoadB1ToB2Tap(channelOffset, curK, geometry.curN, tap, b1, b2);
                SetFlag<HardEvent::MTE1_M>(event);
                WaitFlag<HardEvent::MTE1_M>(event);
                MmadParams mm;
                mm.m = static_cast<uint16_t>(mAlign);
                mm.n = static_cast<uint16_t>(CeilDiv(geometry.curN, POLYPHASE_C0) * POLYPHASE_C0);
                mm.k = static_cast<uint16_t>(curK);
                mm.cmatrixInitVal = firstK;
                mm.cmatrixSource = false;
                mm.isBias = false;
                Mmad(c0, a2, b2, mm);
                PipeBarrier<PIPE_M>();
                firstK = false;
                SetFlag<HardEvent::M_MTE1>(event);
            }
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
        fix.quantPre = std::is_same<OutputT, float>::value ? QuantMode_t::NoQuant : QuantMode_t::F322BF16;
        Fixpipe<OutputT, L0cT, POLYPHASE_COLUMN_MAJOR_UB>(phaseOut, c0, fix);
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    }

    template <typename OutputT>
    __aicore__ inline void ComputePhaseTile(const PolyphaseWorkGeometry& geometry, uint32_t innerStart,
                                            uint32_t curM, uint32_t outputStride, LocalTensor<T>& a1, LocalTensor<T>& b1,
                                            LocalTensor<L0cT>& biasBT, LocalTensor<OutputT>& phaseOut) const
    {
        if (IsPostBias() && !IsDepthwise() && !IsDenseNzIngress()) {
            ComputeDensePhaseTilePostBias<OutputT>(geometry, innerStart, curM, outputStride,
                                                   a1, b1, phaseOut);
            return;
        }
        const uint32_t mAlign = AlignUp(curM, POLYPHASE_C0);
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
            mm.n = static_cast<uint16_t>(CeilDiv(geometry.curN, POLYPHASE_C0) * POLYPHASE_C0);
            mm.k = static_cast<uint16_t>(curK);
            if (firstK && hasBias_ && !IsPostBias()) {
                mm.cmatrixInitVal = false;
                mm.cmatrixSource = true;
                mm.isBias = true;
                Mmad(c0, a2, b2, biasBT, mm);
            } else {
                mm.cmatrixInitVal = firstK;
                mm.cmatrixSource = false;
                mm.isBias = false;
                Mmad(c0, a2, b2, mm);
            }
            // 本模板 N 固定为16、host只枚举 M=16/32/48/64，均属于 small-MMAD。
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
        fix.nSize = static_cast<uint16_t>(IsDenseNzReuse() ? geometry.curN : POLYPHASE_C0);
        fix.srcStride = static_cast<uint16_t>(mAlign);
        fix.dstStride = static_cast<uint16_t>(outputStride);
        fix.quantPre = std::is_same<OutputT, float>::value ? QuantMode_t::NoQuant : QuantMode_t::F322BF16;
        Fixpipe<OutputT, L0cT, POLYPHASE_COLUMN_MAJOR_UB>(phaseOut, c0, fix);
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    }

    __aicore__ inline void ComputePhaseTileToUb(const PolyphaseWorkGeometry& geometry, uint32_t innerStart,
                                                uint32_t curM, uint32_t mAlign, uint32_t outputStride,
                                                uint32_t outputBank, uint32_t phase, uint32_t outputInnerOffset,
                                                LocalTensor<T>& a1, LocalTensor<T>& b1,
                                                LocalTensor<L0cT>& biasBT) const
    {
        const uint32_t slotElements = tiling_->baseN * mAlign;
        const uint32_t bankBytes = GetOutputBankBytes(mAlign);
        // Stride-two fused source is laid out per N as [phase-0 row][phase-1
        // row].  The VF's source+n*mAlign and index=(w%2)*mAlign+w/2
        // contract therefore requires a 2*mAlign destination pitch while
        // retaining one mAlign phase offset.  P8 stride-three and every
        // non-fused route keep their original phase-major pitch.
        const bool interleavedStride2 = IsDenseNzIngressStride2() && IsPostBias();
        const uint32_t phaseBytes = interleavedStride2 ? mAlign * sizeof(float) :
            slotElements * (IsPostBias() ? sizeof(float) : sizeof(T));
        const uint32_t phaseOutputStride = interleavedStride2 ? GetStride() * mAlign : outputStride;
        const uint32_t offsetBytes = outputBank * bankBytes + phase * phaseBytes +
                                     outputInnerOffset * (IsPostBias() ? sizeof(float) : sizeof(T));
        if (IsPostBias()) {
            const uint32_t phaseCapacity = interleavedStride2 ? GetOutputSourceElements(mAlign) : slotElements;
            LocalTensor<float> phaseOut(TPosition::VECIN, offsetBytes, phaseCapacity);
            ComputePhaseTile<float>(geometry, innerStart, curM, phaseOutputStride, a1, b1, biasBT, phaseOut);
        } else {
            LocalTensor<T> phaseOut(TPosition::VECIN, offsetBytes, slotElements);
            ComputePhaseTile<T>(geometry, innerStart, curM, phaseOutputStride, a1, b1, biasBT, phaseOut);
        }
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
            DecodeWork(basic, coord);
            DeriveGeometry(coord, geometry);
            const uint32_t workBank = static_cast<uint32_t>(round & 1U);
            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
            LocalTensor<T> a1(TPosition::A1, 0, GetA1Elements());
            LoadA1(geometry, a1);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
            LocalTensor<float> biasL1(TPosition::C1, GetBiasOffsetBytes(), GetBiasElements());
            LocalTensor<L0cT> biasBT(TPosition::C2, 0, GetBiasElements());
            if (hasBias_) {
                LoadBias(geometry, biasL1, biasBT);
            }
            CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + workBank);
            for (uint32_t inner = 0; inner < geometry.curJ; inner += tiling_->baseM) {
                const uint32_t curM = MinU32(tiling_->baseM, geometry.curJ - inner);
                const uint32_t outputBank = outputOrdinal & 1U;
                CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
                for (uint32_t phase = 0; phase < GetStride(); ++phase) {
                    const uint32_t bOffset = GetB1OffsetBytes() +
                        (workBank * GetB1BankElements() + phase * GetPhaseB1Elements()) * sizeof(T);
                    LocalTensor<T> b1(TPosition::B1, bOffset, GetPhaseB1Elements());
                    ComputePhaseTileToUb(geometry, inner, curM, AlignUp(tiling_->baseM, POLYPHASE_C0),
                                         AlignUp(tiling_->baseM, POLYPHASE_C0), outputBank, phase, 0U,
                                         a1, b1, biasBT);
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
            DecodeWork(basic, coord);
            DeriveGeometry(coord, geometry);
            const uint32_t outputBank = static_cast<uint32_t>(round & 1U);
            const uint32_t stripeAlign = AlignUp(static_cast<uint32_t>(tiling_->singleCoreM), POLYPHASE_C0);
            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
            LocalTensor<T> a1(TPosition::A1, 0, GetA1Elements());
            LoadA1(geometry, a1);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
            LocalTensor<float> biasL1(TPosition::C1, GetBiasOffsetBytes(), GetBiasElements());
            LocalTensor<L0cT> biasBT(TPosition::C2, 0, GetBiasElements());
            if (hasBias_) {
                LoadBias(geometry, biasL1, biasBT);
            }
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
                                         a1, b1, biasBT);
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

    __aicore__ inline void ProcessAicDenseNzReuse(uint64_t blockIdx) const
    {
        const uint64_t rounds = GetRounds(blockIdx);
        uint64_t basic = blockIdx;
        uint32_t phaseOrdinal = 0;
        uint32_t outputOrdinal = 0;
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        SeedAicProtocol();
        for (uint64_t round = 0; round < rounds; ++round, basic += tiling_->coreNum) {
            PolyphaseWorkCoord coord;
            PolyphaseWorkGeometry bundle;
            DecodeWork(basic, coord);
            DeriveGeometry(coord, bundle);
            LocalTensor<float> biasL1(TPosition::C1, GetBiasOffsetBytes(), GetBiasElements());
            LocalTensor<L0cT> biasBT(TPosition::C2, 0, GetBiasElements());
            LoadBias(bundle, biasL1, biasBT);
            for (uint32_t phase = 0; phase < GetStride(); ++phase, ++phaseOrdinal) {
                const uint32_t bBank = phaseOrdinal % GetB1BankCount();
                CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + bBank);
                const uint32_t bOffset = GetB1OffsetBytes() + bBank * GetB1BankElements() * sizeof(T);
                LocalTensor<T> b1(TPosition::B1, bOffset, GetPhaseB1Elements());
                for (uint32_t inner = 0; inner < bundle.curJ; inner += tiling_->baseM, ++outputOrdinal) {
                    PolyphaseWorkGeometry tile;
                    DeriveInnerGeometry(bundle, inner, tile);
                    const uint32_t outputBank = outputOrdinal & 1U;
                    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
                    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
                    LocalTensor<T> a1(TPosition::A1, 0, GetA1Elements());
                    LoadA1(tile, a1);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
                    ComputePhaseTileToUb(tile, 0U, tile.curJ, tiling_->baseM, tiling_->baseM, outputBank, 0U, 0U,
                                         a1, b1, biasBT);
                    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
                    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
                }
                // phase B1 只有在本 bundle 的全部 J tile 完成后才能归还生产者。
                CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + bBank);
            }
        }
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        DrainAicProtocol();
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
        if (IsDepthwise()) {
            NdDmaParams<T, 2> params;
            params.loopInfo.loopSize[0] = GetQ();
            params.loopInfo.loopSrcStride[0] = GetStride();
            params.loopInfo.loopDstStride[0] = 1;
            params.loopInfo.loopSize[1] = geometry.curN;
            params.loopInfo.loopSrcStride[1] = tiling_->wk;
            params.loopInfo.loopDstStride[1] = (POLYPHASE_C0 + 1U) * GetQ();
            const uint64_t srcOffset = static_cast<uint64_t>(geometry.nStart) * tiling_->wk + phase;
            DataCopy<T, 2, POLYPHASE_NDDMA_CONFIG>(raw, filterGm_[srcOffset], params);
        } else {
            NdDmaParams<T, 3> params;
            params.loopInfo.loopSize[0] = GetQ();
            params.loopInfo.loopSrcStride[0] = GetStride();
            params.loopInfo.loopDstStride[0] = 1;
            params.loopInfo.loopSize[1] = tiling_->cout;
            params.loopInfo.loopSrcStride[1] = static_cast<uint64_t>(tiling_->cin) * tiling_->wk;
            params.loopInfo.loopDstStride[1] = GetQ();
            params.loopInfo.loopSize[2] = geometry.curN;
            params.loopInfo.loopSrcStride[2] = tiling_->wk;
            params.loopInfo.loopDstStride[2] = GetKCompact();
            const uint64_t srcOffset = static_cast<uint64_t>(geometry.nStart) * tiling_->wk + phase;
            DataCopy<T, 3, POLYPHASE_NDDMA_CONFIG>(raw, filterGm_[srcOffset], params);
        }
        event = static_cast<event_t>(0);
        SetFlag<HardEvent::MTE2_V>(event);
        WaitFlag<HardEvent::MTE2_V>(event);
        if (IsPostBias() && !IsDepthwise()) {
            PolyphaseDenseTapMajorDn2Nz(
                reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()),
                reinterpret_cast<__ubuf__ T*>(raw.GetPhyAddr()),
                reinterpret_cast<__ubuf__ T*>(nz.GetPhyAddr()),
                static_cast<uint16_t>(GetAlignedCout() / POLYPHASE_C0),
                static_cast<uint16_t>(GetQ()), static_cast<uint16_t>(GetKCompact()));
        } else {
            PolyphaseDenseDn2Nz(
                reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()),
                reinterpret_cast<__ubuf__ T*>(raw.GetPhyAddr()),
                reinterpret_cast<__ubuf__ T*>(nz.GetPhyAddr()),
                static_cast<uint16_t>(GetAlignedCout() / POLYPHASE_C0),
                static_cast<uint16_t>(GetQ()), static_cast<uint16_t>(GetKCompact()));
        }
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

    __aicore__ inline void PackDenseFilterPhaseDirectNz(const PolyphaseWorkGeometry& geometry,
                                                        uint32_t phase, uint32_t bOffsetBytes) const
    {
        const uint32_t q = GetQ();
        const uint32_t nFracPitch = tiling_->baseN / POLYPHASE_C0;
        const uint32_t fullNBlocks = geometry.curN / POLYPHASE_C0;
        const uint32_t nTail = geometry.curN % POLYPHASE_C0;
        const uint32_t coutBlocks = tiling_->cout / POLYPHASE_C0;
        LocalTensor<T> nz(TPosition::VECIN, 0, GetPhaseB1Elements());

        // N tail 和 Ntile pitch 中未覆盖的分形必须为零；dense 路径不再创建 raw UB。
        Duplicate<T>(nz, static_cast<T>(0), GetPhaseB1Elements());
        const event_t event = static_cast<event_t>(0);
        SetFlag<HardEvent::V_MTE2>(event);
        WaitFlag<HardEvent::V_MTE2>(event);

        for (uint32_t h = 0; h < q; ++h) {
            const uint32_t originalTap = phase + GetStride() * (q - 1U - h);
            const uint32_t hDstOffset = h * nFracPitch * POLYPHASE_C0 * POLYPHASE_C0;
            if (fullNBlocks != 0U) {
                NdDmaParams<T, 4> params;
                params.constantValue = static_cast<T>(0);
                params.loopInfo.loopSize[0] = POLYPHASE_C0;
                params.loopInfo.loopSrcStride[0] = static_cast<uint64_t>(tiling_->cin) * tiling_->wk;
                params.loopInfo.loopDstStride[0] = 1;
                params.loopInfo.loopSize[1] = POLYPHASE_C0;
                params.loopInfo.loopSrcStride[1] = tiling_->wk;
                params.loopInfo.loopDstStride[1] = POLYPHASE_C0;
                params.loopInfo.loopSize[2] = fullNBlocks;
                params.loopInfo.loopSrcStride[2] = static_cast<uint64_t>(POLYPHASE_C0) * tiling_->wk;
                params.loopInfo.loopDstStride[2] = POLYPHASE_C0 * POLYPHASE_C0;
                params.loopInfo.loopSize[3] = coutBlocks;
                params.loopInfo.loopSrcStride[3] =
                    static_cast<uint64_t>(POLYPHASE_C0) * tiling_->cin * tiling_->wk;
                params.loopInfo.loopDstStride[3] = q * nFracPitch * POLYPHASE_C0 * POLYPHASE_C0;
                const uint64_t srcOffset = static_cast<uint64_t>(geometry.nStart) * tiling_->wk + originalTap;
                DataCopy<T, 4, POLYPHASE_NDDMA_CONFIG>(nz[hDstOffset], filterGm_[srcOffset], params);
            }
            if (nTail != 0U) {
                NdDmaParams<T, 3> tail;
                tail.constantValue = static_cast<T>(0);
                tail.loopInfo.loopSize[0] = POLYPHASE_C0;
                tail.loopInfo.loopSrcStride[0] = static_cast<uint64_t>(tiling_->cin) * tiling_->wk;
                tail.loopInfo.loopDstStride[0] = 1;
                tail.loopInfo.loopSize[1] = nTail;
                tail.loopInfo.loopSrcStride[1] = tiling_->wk;
                tail.loopInfo.loopDstStride[1] = POLYPHASE_C0;
                tail.loopInfo.loopSize[2] = coutBlocks;
                tail.loopInfo.loopSrcStride[2] =
                    static_cast<uint64_t>(POLYPHASE_C0) * tiling_->cin * tiling_->wk;
                tail.loopInfo.loopDstStride[2] = q * nFracPitch * POLYPHASE_C0 * POLYPHASE_C0;
                const uint64_t srcOffset =
                    static_cast<uint64_t>(geometry.nStart + fullNBlocks * POLYPHASE_C0) * tiling_->wk + originalTap;
                const uint32_t dstOffset = hDstOffset + fullNBlocks * POLYPHASE_C0 * POLYPHASE_C0;
                DataCopy<T, 3, POLYPHASE_NDDMA_CONFIG>(nz[dstOffset], filterGm_[srcOffset], tail);
            }
        }
        SetFlag<HardEvent::MTE2_MTE3>(event);
        WaitFlag<HardEvent::MTE2_MTE3>(event);
        LocalTensor<T> b1(TPosition::B1, bOffsetBytes, GetPhaseB1Elements());
        DataCopy(b1, nz, GetPhaseB1Elements());
        SetFlag<HardEvent::MTE3_V>(event);
        WaitFlag<HardEvent::MTE3_V>(event);
    }

    __aicore__ inline void ProcessAiv1DenseNz(uint64_t blockIdx) const
    {
        const uint64_t rounds = GetRounds(blockIdx);
        uint64_t basic = blockIdx;
        uint32_t phaseOrdinal = 0;
        NdDmaDci();
        for (uint64_t round = 0; round < rounds; ++round, basic += tiling_->coreNum) {
            PolyphaseWorkCoord coord;
            PolyphaseWorkGeometry geometry;
            DecodeWork(basic, coord);
            DeriveGeometry(coord, geometry);
            for (uint32_t phase = 0; phase < GetStride(); ++phase, ++phaseOrdinal) {
                const uint32_t bank = phaseOrdinal % GetB1BankCount();
                CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                const uint32_t bOffset = GetB1OffsetBytes() + bank * GetB1BankElements() * sizeof(T);
                PackDenseFilterPhaseDirectNz(geometry, phase, bOffset);
                CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
            }
        }
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(0);
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(1);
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
            DecodeWork(basic, coord);
            DeriveGeometry(coord, geometry);
            if (tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1) {
                const uint32_t bank = static_cast<uint32_t>(round & 1U);
                CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                for (uint32_t phase = 0; phase < GetStride(); ++phase) {
                    const uint32_t bOffset = GetB1OffsetBytes() +
                        (bank * GetB1BankElements() + phase * GetPhaseB1Elements()) * sizeof(T);
                    if (IsDenseNzIngress()) {
                        PackDenseFilterPhaseDirectNz(geometry, phase, bOffset);
                    } else {
                        PackFilterPhase(geometry, phase, bOffset);
                    }
                }
                CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
            } else {
                for (uint32_t phase = 0; phase < GetStride(); ++phase, ++phaseOrdinal) {
                    const uint32_t bank = phaseOrdinal & 1U;
                    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                    const uint32_t bOffset = GetB1OffsetBytes() + bank * GetB1BankElements() * sizeof(T);
                    if (IsDenseNzIngress()) {
                        PackDenseFilterPhaseDirectNz(geometry, phase, bOffset);
                    } else {
                        PackFilterPhase(geometry, phase, bOffset);
                    }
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
                                  AlignUp(GetStride() * mAlign, POLYPHASE_VECTOR_BF16);
    }

    __aicore__ inline uint32_t GetOutputBankElements(uint32_t mAlign) const
    {
        const uint32_t slot = tiling_->baseN * mAlign;
        const uint32_t dst = tiling_->baseN * GetOutputRowAlign(mAlign);
        const uint32_t index = GetStride() == 2U ? 0U : GetOutputRowAlign(mAlign);
        return GetStride() * slot + dst + index;
    }

    // The normal path stores BF16 phase tiles directly in VECIN.  For dense
    // bias work the cube first writes FP32 to VECIN, the vector side adds the
    // FP32 bias, and only then casts to BF16.  P8's stride-3 target layout is
    // [FP32 phase source][BF16 W-major destination] in each bank, with one
    // shared tail [16 FP32 bias slots][uint32 gather-index row].  The cast
    // source and per-bank index rows used by the P7 epilogue are intentionally
    // absent on this target path.
    __aicore__ inline uint32_t GetOutputSourceElements(uint32_t mAlign) const
    {
        return GetStride() * tiling_->baseN * mAlign;
    }

    __aicore__ inline uint32_t GetOutputSourceBytes(uint32_t mAlign) const
    {
        return GetOutputSourceElements(mAlign) * sizeof(float);
    }

    __aicore__ inline uint32_t GetOutputCastSourceOffsetBytes(uint32_t mAlign,
                                                               uint32_t outputBank) const
    {
        const uint32_t bankBase = outputBank * GetOutputBankBytes(mAlign);
        return bankBase + (IsPostBias() && !IsDenseNzIngressFused() ?
                               GetOutputSourceBytes(mAlign) : 0U);
    }

    __aicore__ inline uint32_t GetOutputTransformOffsetBytes(uint32_t mAlign,
                                                              uint32_t outputBank) const
    {
        const uint32_t bankBase = outputBank * GetOutputBankBytes(mAlign);
        const uint32_t phaseBytes = GetStride() * tiling_->baseN * mAlign * sizeof(T);
        const uint32_t offset = IsDenseNzIngressFused() ? GetOutputSourceBytes(mAlign) :
            (IsPostBias() ? GetOutputSourceBytes(mAlign) + phaseBytes : phaseBytes);
        return bankBase + offset;
    }

    __aicore__ inline uint32_t GetOutputIndexOffsetBytes(uint32_t mAlign,
                                                           uint32_t outputBank) const
    {
        if (IsDenseNzIngressFused()) {
            return GetOutputIndexScratchOffsetBytes(mAlign);
        }
        const uint32_t outputRowAlign = GetOutputRowAlign(mAlign);
        return GetOutputTransformOffsetBytes(mAlign, outputBank) +
               tiling_->baseN * outputRowAlign * sizeof(T);
    }

    __aicore__ inline uint32_t GetOutputBankBytes(uint32_t mAlign) const
    {
        if (!IsPostBias()) {
            return GetOutputBankElements(mAlign) * sizeof(T);
        }
        const uint32_t sourceBytes = GetOutputSourceBytes(mAlign);
        const uint32_t transformBytes = tiling_->baseN * GetOutputRowAlign(mAlign) * sizeof(T);
        if (IsDenseNzIngressFused()) {
            return AlignUp(sourceBytes + transformBytes, ONE_BLK_SIZE);
        }
        const uint32_t castBytes = GetOutputSourceElements(mAlign) * sizeof(T);
        const uint32_t indexBytes = GetStride() == 2U ? 0U : GetOutputRowAlign(mAlign) * sizeof(uint16_t);
        return AlignUp(sourceBytes + castBytes + transformBytes + indexBytes, ONE_BLK_SIZE);
    }

    __aicore__ inline uint32_t GetOutputScratchOffsetBytes(uint32_t mAlign) const
    {
        return AlignUp(2U * GetOutputBankBytes(mAlign), ONE_BLK_SIZE);
    }

    __aicore__ inline uint32_t GetOutputBiasScratchOffsetBytes(uint32_t mAlign) const
    {
        return GetOutputScratchOffsetBytes(mAlign);
    }

    __aicore__ inline uint32_t GetOutputIndexScratchOffsetBytes(uint32_t mAlign) const
    {
        return GetOutputBiasScratchOffsetBytes(mAlign) + POLYPHASE_BIAS_ALIGN_BYTES;
    }

    __aicore__ inline uint32_t GetOutputIndexScratchElements(uint32_t mAlign) const
    {
        return AlignUp(GetOutputRowAlign(mAlign), 64U);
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

    __aicore__ inline void SetOutputGatherIndex32(LocalTensor<uint32_t>& index, uint32_t mAlign,
                                                  uint32_t outputRowAlign) const
    {
        const uint32_t slotElements = tiling_->baseN * mAlign;
        const uint32_t valid = GetStride() * mAlign;
        const uint32_t scratchElements = GetOutputIndexScratchElements(mAlign);
        const uint32_t phaseStride = IsDenseNzIngressStride2() ? mAlign : slotElements;
        for (uint32_t w = 0; w < scratchElements; ++w) {
            const uint32_t src = w < outputRowAlign && w < valid ?
                (w % GetStride()) * phaseStride + w / GetStride() : 0U;
            index.SetValue(w, src);
        }
        const event_t event = static_cast<event_t>(0);
        SetFlag<HardEvent::S_V>(event);
        WaitFlag<HardEvent::S_V>(event);
    }

    __aicore__ inline void AddBiasAndCastPhase(const PolyphaseWorkGeometry& geometry,
                                               uint32_t mAlign, uint32_t outputBank,
                                               uint32_t phase) const
    {
        if (!IsPostBias()) {
            return;
        }
        const uint32_t slotElements = tiling_->baseN * mAlign;
        const uint32_t sourceElements = GetOutputSourceElements(mAlign);
        const uint32_t bankBaseBytes = outputBank * GetOutputBankBytes(mAlign);
        LocalTensor<float> source(TPosition::VECIN, bankBaseBytes, sourceElements);
        LocalTensor<T> castSource(TPosition::VECIN,
                                  bankBaseBytes + GetOutputSourceBytes(mAlign), sourceElements);
        const uint32_t phaseOffset = phase * slotElements;
        for (uint32_t n = 0; n < tiling_->baseN; ++n) {
            const float bias = n < geometry.curN ?
                biasGm_.GetValue(static_cast<uint64_t>(geometry.nStart) + n) : 0.0F;
            Adds<float>(source[phaseOffset + n * mAlign], source[phaseOffset + n * mAlign],
                       bias, mAlign);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t n = 0; n < tiling_->baseN; ++n) {
            Cast(castSource[phaseOffset + n * mAlign], source[phaseOffset + n * mAlign],
                 RoundMode::CAST_RINT, mAlign);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void PrepareDenseNzIngressScratch(const PolyphaseWorkGeometry& geometry,
                                                        uint32_t mAlign) const
    {
        if (!IsDenseNzIngressFused()) {
            return;
        }
        LocalTensor<float> biasScratch(TPosition::VECIN, GetOutputBiasScratchOffsetBytes(mAlign),
                                       tiling_->baseN);
        Duplicate<float>(biasScratch, static_cast<float>(0), tiling_->baseN);
        const event_t biasEvent = static_cast<event_t>(1);
        SetFlag<HardEvent::V_MTE2>(biasEvent);
        WaitFlag<HardEvent::V_MTE2>(biasEvent);
        const uint16_t blockBytes = static_cast<uint16_t>(geometry.curN * sizeof(float));
        DataCopyParams copyParams(1, blockBytes, 0, 0);
        const uint8_t rightPadding = static_cast<uint8_t>(
            AlignUp(blockBytes, ONE_BLK_SIZE) / sizeof(float) - geometry.curN);
        DataCopyPadParams padParams(true, 0, rightPadding, 0);
        DataCopyPad<float>(biasScratch, biasGm_[geometry.nStart], copyParams, padParams);
        SetFlag<HardEvent::MTE2_V>(biasEvent);
        WaitFlag<HardEvent::MTE2_V>(biasEvent);
        const uint32_t outputRowAlign = GetOutputRowAlign(mAlign);
        LocalTensor<uint32_t> index(TPosition::VECIN, GetOutputIndexScratchOffsetBytes(mAlign),
                                    GetOutputIndexScratchElements(mAlign));
        SetOutputGatherIndex32(index, mAlign, outputRowAlign);
    }

    __aicore__ inline void TransformAndStore(const PolyphaseWorkGeometry& geometry, uint32_t innerStart,
                                             uint32_t curM, uint32_t mAlign, uint32_t outputBank) const
    {
        const uint32_t slotElements = tiling_->baseN * mAlign;
        const uint32_t outputRowAlign = GetOutputRowAlign(mAlign);
        const uint32_t dstOffsetBytes = GetOutputTransformOffsetBytes(mAlign, outputBank);
        LocalTensor<T> dst(TPosition::VECIN, dstOffsetBytes, tiling_->baseN * outputRowAlign);
        if (IsDenseNzIngressFused()) {
            // Target path: the cube leaves FP32 phase source in the bank;
            // one VF gathers each W row, adds the shared FP32 bias, casts to
            // BF16, and writes the W-major destination directly.  There is
            // deliberately no phase-major BF16 intermediate or second gather.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
            const uint32_t sourceElements = GetOutputSourceElements(mAlign);
            LocalTensor<float> source(TPosition::VECIN,
                                      outputBank * GetOutputBankBytes(mAlign), sourceElements);
            LocalTensor<float> biasScratch(TPosition::VECIN,
                                           GetOutputBiasScratchOffsetBytes(mAlign), tiling_->baseN);
            LocalTensor<uint32_t> index(TPosition::VECIN,
                                        GetOutputIndexScratchOffsetBytes(mAlign),
                                        GetOutputIndexScratchElements(mAlign));
            AscendC::VF_CALL<PolyphaseDenseGatherBiasCastVf>(
                reinterpret_cast<__ubuf__ float*>(source.GetPhyAddr()),
                reinterpret_cast<__ubuf__ bfloat16_t*>(dst.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(biasScratch.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint32_t*>(index.GetPhyAddr()), mAlign,
                outputRowAlign, tiling_->baseN);
#else
            // Device builds are gated to DAV-3510 above.  This branch only
            // keeps host parsing benign; branch 4 is never dispatched on a
            // non-target device.
            (void)geometry;
            (void)innerStart;
            (void)curM;
            (void)mAlign;
            (void)outputBank;
#endif
        } else {
            if (IsPostBias()) {
                for (uint32_t phase = 0; phase < GetStride(); ++phase) {
                    AddBiasAndCastPhase(geometry, mAlign, outputBank, phase);
                }
            }
            const uint32_t srcOffsetBytes = GetOutputCastSourceOffsetBytes(mAlign, outputBank);
            LocalTensor<T> src(TPosition::VECIN, srcOffsetBytes, GetStride() * slotElements);
            if (GetStride() == 2U) {
                const uint32_t vfLen = POLYPHASE_VECTOR_BF16;
                const uint16_t repeats = static_cast<uint16_t>(CeilDiv(slotElements, vfLen));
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
                if (GetStride() == 3U) {
                    GatherPhaseMajorToW<3>(reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ T*>(src.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ T*>(dst.GetPhyAddr()), POLYPHASE_C0,
                        static_cast<uint16_t>(mAlign), static_cast<uint16_t>(outputRowAlign));
                } else if (GetStride() == 4U) {
                    GatherPhaseMajorToW<4>(reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ T*>(src.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ T*>(dst.GetPhyAddr()), POLYPHASE_C0,
                        static_cast<uint16_t>(mAlign), static_cast<uint16_t>(outputRowAlign));
                } else {
                    GatherPhaseMajorToW<5>(reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ T*>(src.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ T*>(dst.GetPhyAddr()), POLYPHASE_C0,
                        static_cast<uint16_t>(mAlign), static_cast<uint16_t>(outputRowAlign));
                }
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
        copy.srcStride = (outputRowAlign - validW) * sizeof(T) / ONE_BLK_SIZE;
        copy.dstStride = (tiling_->wi - validW) * sizeof(T);
        const uint64_t gmOffset = static_cast<uint64_t>(geometry.nStart) * tiling_->wi +
                                  static_cast<uint64_t>(GetStride()) * (geometry.uStart + innerStart);
        DataCopyPad<T>(yGm_[gmOffset], dst, copy);
    }

    __aicore__ inline void SeedAiv0Protocol() const
    {
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(0);
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(1);
    }

    __aicore__ inline void ScatterDensePhaseDirect(const PolyphaseWorkGeometry& tile, uint32_t phase,
                                                    uint32_t outputBank) const
    {
        const uint32_t outputBankElements = tiling_->baseN * tiling_->baseM;
        if (IsPostBias()) {
            // Dense-NZ reuse emits one phase at a time into the bank, so its
            // source phase is always phase zero in the compact bank layout.
            AddBiasAndCastPhase(tile, tiling_->baseM, outputBank, 0U);
        }
        const uint32_t phaseOffsetBytes = GetOutputCastSourceOffsetBytes(tiling_->baseM, outputBank);
        LocalTensor<T> phaseOut(TPosition::VECIN, phaseOffsetBytes, outputBankElements);
        LocalTensor<uint8_t> phaseBytes = phaseOut.template ReinterpretCast<uint8_t>();
        GlobalTensor<uint8_t> yBytes = yGm_.template ReinterpretCast<uint8_t>();

        // output-ready 的跨核 Wait 在 AIV0 的 V pipe 上完成，而下方 scatter
        // 由 MTE3 读取同一 output bank；必须用固定事件把 V 的可见性传递给
        // MTE3，避免 MTE3 提前读取尚未完成的 Fixpipe 输出。事件 0 在本函数
        // 内严格 Set/Wait 配对，且所有 tile 串行复用，不在热循环中动态申请。
        const event_t outputReadyEvent = static_cast<event_t>(0);
        SetFlag<HardEvent::V_MTE3>(outputReadyEvent);
        WaitFlag<HardEvent::V_MTE3>(outputReadyEvent);

        // Fixpipe 的 COLUMN_MAJOR_UB 输出是紧凑 [curN][baseM]。DAV3510 的
        // UB_TO_OUT LoopMode 要求 UB 侧步长 32B 对齐，因此 LoopMode 只负责
        // 跨 N 行；同一行内按 W 相位散点由 Compact DataCopyPad 的 block
        // 维完成。这样真实 UB 步长为 2B，GM 步长为 strideW*2B，同时
        // LoopMode 的 UB 行步长保持 baseM*2B（baseM 为 16 的倍数）。
        LoopModeParams loop;
        loop.loop1Size = tile.curN;
        loop.loop1SrcStride = static_cast<uint64_t>(tiling_->baseM) * sizeof(T);
        loop.loop1DstStride = static_cast<uint64_t>(tiling_->wi) * sizeof(T);
        loop.loop2Size = 1;
        loop.loop2SrcStride = 0;
        loop.loop2DstStride = 0;
        SetLoopModePara(loop, DataCopyMVType::UB_TO_OUT);

        DataCopyExtParams copy;
        copy.blockCount = static_cast<uint16_t>(tile.curJ);
        copy.blockLen = sizeof(T);
        copy.srcStride = 0;
        copy.dstStride = static_cast<int64_t>(GetStride() - 1U) * sizeof(T);
        const uint64_t gmElementOffset = static_cast<uint64_t>(tile.nStart) * tiling_->wi + phase +
                                         static_cast<uint64_t>(GetStride()) * tile.uStart;
        DataCopyPad<uint8_t, PaddingMode::Compact>(yBytes[gmElementOffset * sizeof(T)], phaseBytes, copy);
        // LoopMode 是核级 SPR 状态，必须在本次 MTE3 后立即恢复，不能泄漏到
        // 后续 tile、phase 或其他 DataCopy。
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    }

    __aicore__ inline void ProcessAiv0DenseScatter(uint64_t blockIdx) const
    {
        const uint64_t rounds = GetRounds(blockIdx);
        uint64_t basic = blockIdx;
        uint32_t outputOrdinal = 0;
        SeedAiv0Protocol();
        for (uint64_t round = 0; round < rounds; ++round, basic += tiling_->coreNum) {
            PolyphaseWorkCoord coord;
            PolyphaseWorkGeometry bundle;
            DecodeWork(basic, coord);
            DeriveGeometry(coord, bundle);
            for (uint32_t phase = 0; phase < GetStride(); ++phase) {
                for (uint32_t inner = 0; inner < bundle.curJ; inner += tiling_->baseM, ++outputOrdinal) {
                    PolyphaseWorkGeometry tile;
                    DeriveInnerGeometry(bundle, inner, tile);
                    const uint32_t outputBank = outputOrdinal & 1U;
                    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_V>(outputBank);
                    ScatterDensePhaseDirect(tile, phase, outputBank);
                    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(outputBank);
                }
            }
        }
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
            DecodeWork(basic, coord);
            DeriveGeometry(coord, geometry);
            if (tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1) {
                const uint32_t mAlign = AlignUp(tiling_->baseM, POLYPHASE_C0);
                PrepareDenseNzIngressScratch(geometry, mAlign);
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
                const uint32_t mAlign = AlignUp(static_cast<uint32_t>(tiling_->singleCoreM), POLYPHASE_C0);
                PrepareDenseNzIngressScratch(geometry, mAlign);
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
