// Generalized Conv2D kernel for Atlas A5 (DAV-3510), INT8→FP16.
// Supports batch/N/M multi-core splitting. Fullload L1, L0 ping-pong.
// Tiling is compile-time constant (constexpr array), case index via workspace.

#ifndef CONV2D_KERNEL_H
#define CONV2D_KERNEL_H

#include "kernel_operator.h"
#include "../op_host/conv2d_ops_tiling.h"

using namespace AscendC;

constexpr uint32_t GN0 = 16;
constexpr uint32_t GM0 = 16;
constexpr uint32_t GK0_INT8 = 32;

constexpr uint8_t MSTEP_OFFSET = 16;
constexpr uint8_t POSM_OFFSET = 48;
constexpr uint8_t POSK_OFFSET = 32;
constexpr uint8_t STRIDEH_OFFSET = 6;
constexpr uint8_t KERNELW_OFFSET = 12;
constexpr uint8_t KERNELH_OFFSET = 20;
constexpr uint8_t KERNELW_HIGHEST_BIT_OFFSET = 36;
constexpr uint8_t KERNELH_HIGHEST_BIT_OFFSET = 37;
constexpr uint8_t DILATIONW_OFFSET = 28;
constexpr uint8_t DILATIONH_OFFSET = 36;
constexpr uint8_t CIN_OFFSET = 48;
constexpr uint64_t MASK_16 = 0xffff;
constexpr uint64_t MASK_8 = 0xff;
constexpr uint64_t MASK_6 = 0x3f;
constexpr uint64_t NINTH_BIT_MASK = 0x100;

constexpr uint8_t UNIT_FLAG_ENABLE_ONLY = 2;
constexpr uint8_t UNIT_FLAG_ENABLE_WITH_FLIP = 3;

constexpr uint32_t L0A_SIZE = 64 * 1024;
constexpr uint32_t L0B_SIZE = 64 * 1024;
constexpr uint32_t AL0_BUF_BYTES = L0A_SIZE / 2;
constexpr uint32_t BL0_BUF_BYTES = L0B_SIZE / 2;
constexpr uint32_t AL0_BUF_ELEMS = AL0_BUF_BYTES / sizeof(int8_t);
constexpr uint32_t BL0_BUF_ELEMS = BL0_BUF_BYTES / sizeof(int8_t);

static constexpr event_t EVT_MTE2_DONE = static_cast<event_t>(2);
static constexpr event_t EVT_CUBE_FIX = static_cast<event_t>(3);

__aicore__ inline uint32_t GCeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
__aicore__ inline uint32_t GAlignUp(uint32_t a, uint32_t b) { return GCeilDiv(a, b) * b; }

class Conv2dSmallKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR filter, GM_ADDR bias,
                                GM_ADDR scale, GM_ADDR y, const Conv2DOpsTiling* tiling);
    __aicore__ inline void Process();

private:
    __aicore__ inline void LoadFmapL1();
    __aicore__ inline void LoadWeightL1();
    __aicore__ inline void LoadBiasScaleL1();
    __aicore__ inline void SetupLoad3DBase();
    __aicore__ inline void DoLoadAL0(LocalTensor<int8_t>& al1, LocalTensor<int8_t>& al0,
                                      uint32_t kOff, uint32_t curK);
    __aicore__ inline void DoLoadBL0(LocalTensor<int8_t>& bl0, LocalTensor<int8_t>& bl1,
                                      uint32_t kOff, uint32_t curK);
    __aicore__ inline void DoCopyOut(LocalTensor<int32_t>& cl0);

    const Conv2DOpsTiling* tiling_;
    bool coreActive_;

    uint32_t batchIdx_;
    uint32_t nIdx_;
    uint32_t mIdx_;

    uint32_t mIdxStart_;
    uint32_t actualM_;
    uint32_t ml0_;
    uint32_t totalM_;

    uint32_t singleCoreCo_;
    uint32_t n1PerCore_;
    uint32_t n1Total_;
    uint32_t k1Total_;
    uint32_t kTotal_;

    uint32_t cinAligned_;
    uint32_t coutAligned_;
    uint32_t orgWin_;

    uint32_t al1ElemCount_;
    uint32_t bl1OffBytes_;
    uint32_t bl1ElemCount_;
    uint32_t biasL1OffBytes_;
    uint32_t scaleL1OffBytes_;

    uint32_t curHiLoadL1_;
    int32_t padTopL1_;
    int32_t padBottomL1_;
    uint32_t hiLoadStart_;

    uint64_t load3dXtBase_;
    uint64_t load3dXmTmp_;

    GlobalTensor<int8_t>   fmapGm_;
    GlobalTensor<int8_t>   filterGm_;
    GlobalTensor<int32_t>  biasGm_;
    GlobalTensor<uint64_t> scaleGm_;
    GlobalTensor<half>     outputGm_;
};

__aicore__ inline void Conv2dSmallKernel::Init(GM_ADDR x, GM_ADDR filter, GM_ADDR bias,
                                               GM_ADDR scale, GM_ADDR y,
                                               const Conv2DOpsTiling* tiling)
{
    tiling_ = tiling;
    const auto& ri = tiling_->runInfo;
    const auto& at = tiling_->apiTiling;

    uint32_t blockIdx = GetBlockIdx();
    uint32_t totalBlocks = ri.batchDim * ri.nDim * ri.hoDim;
    if (blockIdx >= totalBlocks) { coreActive_ = false; return; }
    coreActive_ = true;

    // Decompose: batch-first, then N, then M
    uint32_t nxm = ri.nDim * ri.hoDim;
    batchIdx_ = blockIdx / nxm;
    uint32_t rem = blockIdx % nxm;
    nIdx_ = rem / ri.hoDim;
    mIdx_ = rem % ri.hoDim;

    cinAligned_ = at.singleCoreCi;
    coutAligned_ = GAlignUp(ri.cout, GN0);
    singleCoreCo_ = at.singleCoreCo;
    orgWin_ = static_cast<uint32_t>(ri.win);

    // M range for this core
    totalM_ = static_cast<uint32_t>(ri.hout * ri.wout);
    uint32_t singleCoreM = static_cast<uint32_t>(at.singleCoreHo);
    mIdxStart_ = mIdx_ * singleCoreM;
    if (mIdxStart_ >= totalM_) { coreActive_ = false; return; }
    actualM_ = singleCoreM;
    if (mIdxStart_ + actualM_ > totalM_) actualM_ = totalM_ - mIdxStart_;
    ml0_ = GAlignUp(actualM_, GM0);

    // K/N dimensions
    kTotal_ = cinAligned_ * ri.kh * ri.kw;
    n1PerCore_ = singleCoreCo_ / GN0;
    n1Total_ = coutAligned_ / GN0;
    k1Total_ = GCeilDiv(kTotal_, GK0_INT8);

    // Compute fmap H range for this core's M range
    uint32_t orgWo = static_cast<uint32_t>(ri.wout);
    uint32_t hoStart = mIdxStart_ / orgWo;
    uint32_t hoEnd = (mIdxStart_ + actualM_ - 1) / orgWo;
    uint32_t hiStart = hoStart * ri.strideH;
    uint32_t hiEnd = hoEnd * ri.strideH + ri.dilationH * (ri.kh - 1);
    uint32_t hiTotal = hiEnd - hiStart + 1;

    padTopL1_ = 0;
    padBottomL1_ = 0;
    curHiLoadL1_ = hiTotal;
    hiLoadStart_ = hiStart;

    if (hiStart < at.padTop) {
        padTopL1_ = at.padTop - hiStart;
        curHiLoadL1_ -= padTopL1_;
        hiLoadStart_ = 0;
    } else {
        hiLoadStart_ = hiStart - at.padTop;
    }

    uint32_t hinVal = static_cast<uint32_t>(ri.hin);
    if (hiEnd >= hinVal + at.padTop) {
        padBottomL1_ = hiEnd - (hinVal + at.padTop) + 1;
        curHiLoadL1_ -= padBottomL1_;
    }

    // L1 layout (512KB unified): [fmap | weight | bias | scale]
    al1ElemCount_ = curHiLoadL1_ * orgWin_ * cinAligned_;
    bl1OffBytes_ = al1ElemCount_;
    bl1ElemCount_ = k1Total_ * n1PerCore_ * GN0 * GK0_INT8;
    uint32_t afterBl1 = bl1OffBytes_ + bl1ElemCount_;
    biasL1OffBytes_ = GAlignUp(afterBl1, 32);
    uint32_t afterBias = biasL1OffBytes_ + singleCoreCo_ * sizeof(int32_t);
    scaleL1OffBytes_ = GAlignUp(afterBias, 32);

    // GM pointers with batch and N offsets
    uint64_t batchFmapOff = static_cast<uint64_t>(batchIdx_) * ri.cin * ri.hin * ri.win;
    uint64_t hwOut = static_cast<uint64_t>(ri.hout) * ri.wout;
    uint64_t batchOutOff = static_cast<uint64_t>(batchIdx_) * ri.cout * hwOut;
    uint64_t nOutOff = static_cast<uint64_t>(nIdx_) * singleCoreCo_ * hwOut;

    fmapGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x) + batchFmapOff,
                            ri.cin * ri.hin * ri.win);
    filterGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(filter),
                              k1Total_ * n1Total_ * GN0 * GK0_INT8);
    biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bias) + nIdx_ * singleCoreCo_,
                            singleCoreCo_);
    scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(scale) + nIdx_ * singleCoreCo_,
                             singleCoreCo_);
    outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y) + batchOutOff + nOutOff,
                              singleCoreCo_ * hwOut);

}

__aicore__ inline void Conv2dSmallKernel::LoadFmapL1()
{
    const auto& ri = tiling_->runInfo;

    LocalTensor<int8_t> al1(TPosition::A1, 0, al1ElemCount_);
    Dn2NzParams p;
    p.dnNum = 1;
    p.nValue = curHiLoadL1_ * orgWin_;
    p.dValue = cinAligned_;
    p.srcDnMatrixStride = 0;
    p.srcDValue = static_cast<uint32_t>(ri.hin * ri.win);
    p.dstNzC0Stride = curHiLoadL1_ * orgWin_;
    p.dstNzNStride = 1;
    p.dstNzMatrixStride = 0;

    uint64_t gmOff = static_cast<uint64_t>(hiLoadStart_) * orgWin_;
    DataCopy(al1, fmapGm_[gmOff], p);
}

__aicore__ inline void Conv2dSmallKernel::LoadWeightL1()
{
    LocalTensor<int8_t> bl1(TPosition::B1, bl1OffBytes_, bl1ElemCount_);
    const auto& ri = tiling_->runInfo;

    if (ri.nDim == 1) {
        DataCopy(bl1, filterGm_[0], bl1ElemCount_);
    } else {
        uint32_t n1Start = nIdx_ * n1PerCore_;
        uint32_t tileBytes = GN0 * GK0_INT8;
        uint32_t srcGmOff = n1Start * tileBytes;
        uint16_t blkLen = static_cast<uint16_t>((n1PerCore_ * tileBytes) / 32);
        uint16_t srcGap = static_cast<uint16_t>(((n1Total_ - n1PerCore_) * tileBytes) / 32);
        DataCopyParams cp(static_cast<uint16_t>(k1Total_), blkLen, srcGap, 0);
        DataCopy(bl1, filterGm_[srcGmOff], cp);
    }
}

__aicore__ inline void Conv2dSmallKernel::LoadBiasScaleL1()
{
    if (tiling_->runInfo.hasBias) {
        LocalTensor<int32_t> biasL1(TPosition::A1, biasL1OffBytes_, singleCoreCo_);
        DataCopy(biasL1, biasGm_[0], singleCoreCo_);
    }
    {
        LocalTensor<uint64_t> scaleL1(TPosition::A1, scaleL1OffBytes_, singleCoreCo_);
        DataCopy(scaleL1, scaleGm_[0], singleCoreCo_);
    }
}

__aicore__ inline void Conv2dSmallKernel::SetupLoad3DBase()
{
    const auto& ri = tiling_->runInfo;
    const auto& at = tiling_->apiTiling;

    uint8_t padList[4] = {
        static_cast<uint8_t>(at.padLeft),
        static_cast<uint8_t>(at.padRight),
        static_cast<uint8_t>(padTopL1_),
        static_cast<uint8_t>(padBottomL1_)
    };
    Load3DSetFMatrixCal(curHiLoadL1_, orgWin_, padList);
    Load3DSetPaddingCal(0);

    load3dXtBase_ = ((static_cast<uint64_t>(ri.strideW) & MASK_6) << 0) |
                    ((static_cast<uint64_t>(ri.kw) & MASK_8) << KERNELW_OFFSET) |
                    ((static_cast<uint64_t>(ri.kh) & MASK_8) << KERNELH_OFFSET) |
                    ((static_cast<uint64_t>(ri.strideH) & MASK_6) << STRIDEH_OFFSET) |
                    ((static_cast<uint64_t>(ri.kw) & NINTH_BIT_MASK) << KERNELW_HIGHEST_BIT_OFFSET) |
                    ((static_cast<uint64_t>(ri.kh) & NINTH_BIT_MASK) << KERNELH_HIGHEST_BIT_OFFSET) |
                    ((static_cast<uint64_t>(ri.dilationW) & MASK_8) << DILATIONW_OFFSET) |
                    ((static_cast<uint64_t>(ri.dilationH) & MASK_8) << DILATIONH_OFFSET) |
                    ((static_cast<uint64_t>(cinAligned_) & MASK_16) << CIN_OFFSET);

    LoadDataRepeatParamWithStride repeatParams(0, 1, 0, static_cast<uint16_t>(ml0_ / GM0));
    SetLoadDataRepeatWithStride(repeatParams);

    uint32_t posM = mIdxStart_ % static_cast<uint32_t>(ri.wout);
    load3dXmTmp_ = ((static_cast<uint64_t>(ml0_) & MASK_16) << MSTEP_OFFSET) |
                    ((static_cast<uint64_t>(posM) & MASK_16) << POSM_OFFSET);
}

__aicore__ inline void Conv2dSmallKernel::DoLoadAL0(
    LocalTensor<int8_t>& al1, LocalTensor<int8_t>& al0, uint32_t kOff, uint32_t curK)
{
    uint64_t posK = kOff;
    uint64_t xm = static_cast<uint64_t>(curK) | (posK << POSK_OFFSET) | load3dXmTmp_;
    Load3DBitModeParam param;
    param.SetConfig0(xm);
    param.SetConfig1(load3dXtBase_);
    LoadData<TPosition::A2, TPosition::A1, int8_t>(al0, al1, param);
}

__aicore__ inline void Conv2dSmallKernel::DoLoadBL0(
    LocalTensor<int8_t>& bl0, LocalTensor<int8_t>& bl1, uint32_t kOff, uint32_t curK)
{
    uint32_t kStep = GCeilDiv(curK, GK0_INT8);
    uint32_t mStep = n1PerCore_;
    Load2DBitModeParam param;
    param.SetMStartPosition(0);
    param.SetKStartPosition(kOff / GK0_INT8);
    param.SetMStep(static_cast<uint16_t>(mStep));
    param.SetKStep(static_cast<uint16_t>(kStep));
    param.SetSrcStride(static_cast<int32_t>(n1PerCore_));
    param.SetDstStride(static_cast<uint16_t>(mStep));
    param.SetIfTranspose(false);
    LoadData<TPosition::B2, TPosition::B1, int8_t>(bl0, bl1, param);
}

__aicore__ inline void Conv2dSmallKernel::DoCopyOut(LocalTensor<int32_t>& cl0)
{
    const auto& ri = tiling_->runInfo;
    uint64_t hwOut = static_cast<uint64_t>(ri.hout) * ri.wout;

    FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> fp;
    fp.nSize = singleCoreCo_;
    fp.mSize = actualM_;
    fp.srcStride = ml0_;
    fp.dstStride = static_cast<uint32_t>(hwOut);
    fp.quantPre = QuantMode_t::VDEQF16;
    fp.reluEn = false;
    fp.unitFlag = UNIT_FLAG_ENABLE_WITH_FLIP;
    fp.params.dnNum = 1;
    fp.params.srcNzMatrixStride = 0;
    fp.params.dstDnMatrixStride = 0;
    fp.params.srcNzC0Stride = 1;

    LocalTensor<uint64_t> scaleL1(TPosition::A1, scaleL1OffBytes_, singleCoreCo_);
    Fixpipe<half, int32_t, CFG_COLUMN_MAJOR>(outputGm_[mIdxStart_], cl0, scaleL1, fp);
}

__aicore__ inline void Conv2dSmallKernel::Process()
{
    if (!coreActive_) return;
    const auto& at = tiling_->apiTiling;

    // Stage 1: Load everything to L1 (fullload, no preload overlap)
    LoadFmapL1();
    LoadWeightL1();
    LoadBiasScaleL1();

    SetFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
    WaitFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);

    // Stage 2: Setup Load3D
    SetupLoad3DBase();
    // Stage 3: L0 K-loop with ping-pong
    constexpr uint32_t L0C_ELEMS = 256 * 1024 / sizeof(int32_t);
    LocalTensor<int32_t> cl0(TPosition::CO1, 0, L0C_ELEMS);

    uint32_t kL0 = at.kL0;
    uint32_t kL0Iters = GCeilDiv(kTotal_, kL0);
    LocalTensor<int8_t> al1(TPosition::A1, 0, al1ElemCount_);
    LocalTensor<int8_t> bl1(TPosition::B1, bl1OffBytes_, bl1ElemCount_);

    MmadParams mp;
    mp.m = ml0_;
    mp.n = singleCoreCo_;
    mp.k = kL0;

    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));

    bool firstMmad = true;

    for (uint32_t kl0 = 0; kl0 < kL0Iters; kl0++) {
        uint32_t kOff = kl0 * kL0;
        uint32_t buf = kl0 % 2;
        event_t ev = static_cast<event_t>(buf);

        LocalTensor<int8_t> al0(TPosition::A2, buf * AL0_BUF_BYTES, AL0_BUF_ELEMS);
        LocalTensor<int8_t> bl0(TPosition::B2, buf * BL0_BUF_BYTES, BL0_BUF_ELEMS);

        WaitFlag<HardEvent::M_MTE1>(ev);
        // Bias → CO2 with first Load3D/Load2D, synchronized by MTE1_M event
        if (kl0 == 0 && tiling_->runInfo.hasBias) {
            constexpr uint32_t BT_ALIGN = 64;
            uint32_t btElemNum = GAlignUp(singleCoreCo_ * sizeof(int32_t), BT_ALIGN) / sizeof(int32_t);
            LocalTensor<int32_t> biasBT(TPosition::C2, 0, btElemNum);
            LocalTensor<int32_t> biasL1src(TPosition::A1, biasL1OffBytes_, singleCoreCo_);
            uint32_t blkCnt = (singleCoreCo_ * sizeof(int32_t) + 31) / 32;
            DataCopyParams cp(1, static_cast<uint16_t>(blkCnt), 0, 0);
            DataCopy(biasBT, biasL1src[0], cp);
        }
        DoLoadAL0(al1, al0, kOff, kL0);
        DoLoadBL0(bl0, bl1, kOff, kL0);
        SetFlag<HardEvent::MTE1_M>(ev);

        WaitFlag<HardEvent::MTE1_M>(ev);

        if (firstMmad) {
            mp.cmatrixInitVal = !(tiling_->runInfo.hasBias);
            mp.cmatrixSource  = (tiling_->runInfo.hasBias != 0);
            firstMmad = false;
        } else {
            mp.cmatrixInitVal = false;
            mp.cmatrixSource  = false;
        }

        mp.unitFlag = (kl0 == kL0Iters - 1) ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
        Mmad(cl0, al0, bl0, mp);
        SetFlag<HardEvent::M_MTE1>(ev);
    }

    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));

    // Stage 5: Copy out (unitflag controls CUBE→FIX sync)
    DoCopyOut(cl0);
}

#endif
