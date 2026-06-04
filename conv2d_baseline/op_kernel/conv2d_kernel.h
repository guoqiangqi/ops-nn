// Conv2D Kernel for Atlas A5 (DAV-3510), INT8 -> FP16.
// TBuf/TPipe for L1 buffer management.
// NZ weight [K1,N1,N0,K0], bias (int32), scale (uint64).
// Tiling data from GM at runtime (no constexpr propagation).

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

constexpr uint32_t L0A_BYTES = 64 * 1024;
constexpr uint32_t L0B_BYTES = 64 * 1024;
constexpr uint32_t AL0_BUF_BYTES = L0A_BYTES / 2;
constexpr uint32_t BL0_BUF_BYTES = L0B_BYTES / 2;
constexpr uint32_t AL0_BUF_ELEMS = AL0_BUF_BYTES / sizeof(int8_t);
constexpr uint32_t BL0_BUF_ELEMS = BL0_BUF_BYTES / sizeof(int8_t);

constexpr uint32_t L0C_BYTES = 256 * 1024;
constexpr uint32_t BT_ALIGN = 64;

__aicore__ inline uint32_t GCeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
__aicore__ inline uint32_t GAlignUp(uint32_t a, uint32_t b) { return GCeilDiv(a, b) * b; }

class Conv2dKernel {
public:
    __aicore__ inline Conv2dKernel() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR filter, GM_ADDR bias,
                                GM_ADDR scale, GM_ADDR y, GM_ADDR tilingGm);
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
    __aicore__ inline void DoCopyOut(LocalTensor<uint64_t>& scaleL1);

    ConvRunInfo     ri_;
    TConvApiTiling  at_;

    bool     coreActive_;
    uint32_t batchIdx_;
    uint32_t nIdx_;
    uint32_t mIdx_;
    uint32_t mIdxStart_;
    uint32_t actualM_;
    uint32_t ml0_;

    uint32_t singleCoreCo_;
    uint32_t n1PerCore_;
    uint32_t n1Total_;
    uint32_t k1Total_;
    uint32_t kTotal_;

    uint32_t cinAligned_;
    uint32_t coutAligned_;
    uint32_t orgWin_;

    uint32_t al1ElemCount_;
    uint32_t bl1ElemCount_;
    uint32_t biasL1ElemCount_;
    uint32_t scaleL1ElemCount_;
    uint32_t biasBTBytes_;

    uint32_t curHiLoadL1_;
    int32_t  padTopL1_;
    int32_t  padBottomL1_;
    uint32_t hiLoadStart_;

    uint64_t load3dXtBase_;
    uint64_t load3dXmTmp_;

    GlobalTensor<int8_t>   fmapGm_;
    GlobalTensor<int8_t>   filterGm_;
    GlobalTensor<int32_t>  biasGm_;
    GlobalTensor<uint64_t> scaleGm_;
    GlobalTensor<half>     outputGm_;

    TPipe pipe_;
    TQue<TPosition::A1, 1>  queueAL1_;     // Fmap L1
    TQue<TPosition::A1, 1>  queueBL1_;     // Weight L1
    TQue<TPosition::A2, 2>  queueAL0_;     // Fmap L0 (double buffer)
    TQue<TPosition::B2, 2>  queueBL0_;     // Weight L0 (double buffer)
    TQue<TPosition::CO1, 1> queueCL0_;     // Accumulator L0C
    TQue<TPosition::A1, 1>  queueBiasL1_;  // Bias L1
    TQue<TPosition::A1, 1>  queueScaleL1_; // Scale L1
    TQue<TPosition::C2, 1>  queueBiasBT_;  // Bias Table
};

__aicore__ inline void Conv2dKernel::Init(GM_ADDR x, GM_ADDR filter, GM_ADDR bias,
                                           GM_ADDR scale, GM_ADDR y, GM_ADDR tilingGm)
{
    // Runtime tiling: read from GM
    __gm__ uint8_t* tp = reinterpret_cast<__gm__ uint8_t*>(tilingGm);
    Conv2DOpsTiling td;
    uint8_t* dp = reinterpret_cast<uint8_t*>(&td);
    for (uint32_t i = 0; i < sizeof(Conv2DOpsTiling); i++) dp[i] = tp[i];

    ri_ = td.runInfo;
    at_ = td.apiTiling;
    const auto& ri = ri_;
    const auto& at = at_;

    uint32_t blockIdx = GetBlockIdx();
    uint32_t totalBlocks = ri.batchDim * ri.nDim * ri.hoDim;
    if (blockIdx >= totalBlocks) { coreActive_ = false; return; }
    coreActive_ = true;

    uint32_t nxm = ri.nDim * ri.hoDim;
    batchIdx_ = blockIdx / nxm;
    uint32_t rem = blockIdx % nxm;
    nIdx_ = rem / ri.hoDim;
    mIdx_ = rem % ri.hoDim;

    cinAligned_  = at.singleCoreCi;
    coutAligned_ = GAlignUp(ri.cout, GN0);
    singleCoreCo_ = at.singleCoreCo;
    orgWin_ = static_cast<uint32_t>(ri.win);

    uint32_t totalM = static_cast<uint32_t>(ri.hout * ri.wout);
    uint32_t singleCoreM = static_cast<uint32_t>(at.singleCoreHo);
    mIdxStart_ = mIdx_ * singleCoreM;
    if (mIdxStart_ >= totalM) { coreActive_ = false; return; }
    actualM_ = singleCoreM;
    if (mIdxStart_ + actualM_ > totalM) actualM_ = totalM - mIdxStart_;
    ml0_ = GAlignUp(actualM_, GM0);

    kTotal_ = cinAligned_ * ri.kh * ri.kw;
    n1PerCore_ = singleCoreCo_ / GN0;
    n1Total_ = coutAligned_ / GN0;
    k1Total_ = GCeilDiv(kTotal_, GK0_INT8);

    uint32_t orgWo = static_cast<uint32_t>(ri.wout);
    uint32_t hoStart = mIdxStart_ / orgWo;
    uint32_t hoEnd = (mIdxStart_ + actualM_ - 1) / orgWo;
    uint32_t hiStart = hoStart * ri.strideH;
    uint32_t hiEnd = hoEnd * ri.strideH + ri.dilationH * (ri.kh - 1);
    uint32_t hiTotal = hiEnd - hiStart + 1;

    padTopL1_ = 0; padBottomL1_ = 0;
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

    al1ElemCount_ = curHiLoadL1_ * orgWin_ * cinAligned_;
    bl1ElemCount_ = k1Total_ * n1PerCore_ * GN0 * GK0_INT8;
    biasL1ElemCount_ = singleCoreCo_;
    scaleL1ElemCount_ = singleCoreCo_;
    biasBTBytes_ = GAlignUp(singleCoreCo_ * sizeof(int32_t), BT_ALIGN);

    // Each on-chip buffer gets its own queue; EnQue/DeQue handle synchronization.
    pipe_.InitBuffer(queueAL1_, 1, al1ElemCount_ * sizeof(int8_t));
    pipe_.InitBuffer(queueBL1_, 1, bl1ElemCount_ * sizeof(int8_t));
    pipe_.InitBuffer(queueAL0_, 2, AL0_BUF_BYTES);
    pipe_.InitBuffer(queueBL0_, 2, BL0_BUF_BYTES);
    pipe_.InitBuffer(queueCL0_, 1, L0C_BYTES);
    pipe_.InitBuffer(queueScaleL1_, 1, scaleL1ElemCount_ * sizeof(uint64_t));
    if (ri.hasBias) {
        pipe_.InitBuffer(queueBiasL1_, 1, biasL1ElemCount_ * sizeof(int32_t));
        pipe_.InitBuffer(queueBiasBT_, 1, biasBTBytes_);
    }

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

__aicore__ inline void Conv2dKernel::LoadFmapL1()
{
    LocalTensor<int8_t> al1 = queueAL1_.AllocTensor<int8_t>();
    Dn2NzParams p;
    p.dnNum = 1;
    p.nValue = curHiLoadL1_ * orgWin_;
    p.dValue = cinAligned_;
    p.srcDnMatrixStride = 0;
    p.srcDValue = static_cast<uint32_t>(ri_.hin * ri_.win);
    p.dstNzC0Stride = curHiLoadL1_ * orgWin_;
    p.dstNzNStride = 1;
    p.dstNzMatrixStride = 0;
    uint64_t gmOff = static_cast<uint64_t>(hiLoadStart_) * orgWin_;
    DataCopy(al1, fmapGm_[gmOff], p);
    queueAL1_.EnQue(al1);
}

__aicore__ inline void Conv2dKernel::LoadWeightL1()
{
    LocalTensor<int8_t> bl1 = queueBL1_.AllocTensor<int8_t>();
    if (ri_.nDim == 1) {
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
    queueBL1_.EnQue(bl1);
}

__aicore__ inline void Conv2dKernel::LoadBiasScaleL1()
{
    if (ri_.hasBias) {
        LocalTensor<int32_t> biasL1 = queueBiasL1_.AllocTensor<int32_t>();
        DataCopy(biasL1, biasGm_[0], singleCoreCo_);
        queueBiasL1_.EnQue(biasL1);
    }
    {
        LocalTensor<uint64_t> scaleL1 = queueScaleL1_.AllocTensor<uint64_t>();
        DataCopy(scaleL1, scaleGm_[0], singleCoreCo_);
        queueScaleL1_.EnQue(scaleL1);
    }
}

__aicore__ inline void Conv2dKernel::SetupLoad3DBase()
{
    uint8_t padList[4] = {
        static_cast<uint8_t>(at_.padLeft),
        static_cast<uint8_t>(at_.padRight),
        static_cast<uint8_t>(padTopL1_),
        static_cast<uint8_t>(padBottomL1_)
    };
    Load3DSetFMatrixCal(curHiLoadL1_, orgWin_, padList);
    Load3DSetPaddingCal(0);

    load3dXtBase_ = ((static_cast<uint64_t>(ri_.strideW) & MASK_6) << 0) |
                    ((static_cast<uint64_t>(ri_.kw) & MASK_8) << KERNELW_OFFSET) |
                    ((static_cast<uint64_t>(ri_.kh) & MASK_8) << KERNELH_OFFSET) |
                    ((static_cast<uint64_t>(ri_.strideH) & MASK_6) << STRIDEH_OFFSET) |
                    ((static_cast<uint64_t>(ri_.kw) & NINTH_BIT_MASK) << KERNELW_HIGHEST_BIT_OFFSET) |
                    ((static_cast<uint64_t>(ri_.kh) & NINTH_BIT_MASK) << KERNELH_HIGHEST_BIT_OFFSET) |
                    ((static_cast<uint64_t>(ri_.dilationW) & MASK_8) << DILATIONW_OFFSET) |
                    ((static_cast<uint64_t>(ri_.dilationH) & MASK_8) << DILATIONH_OFFSET) |
                    ((static_cast<uint64_t>(cinAligned_) & MASK_16) << CIN_OFFSET);

    LoadDataRepeatParamWithStride rp(0, 1, 0, static_cast<uint16_t>(ml0_ / GM0));
    SetLoadDataRepeatWithStride(rp);

    uint32_t posM = mIdxStart_ % static_cast<uint32_t>(ri_.wout);
    load3dXmTmp_ = ((static_cast<uint64_t>(ml0_) & MASK_16) << MSTEP_OFFSET) |
                    ((static_cast<uint64_t>(posM) & MASK_16) << POSM_OFFSET);
}

__aicore__ inline void Conv2dKernel::DoLoadAL0(
    LocalTensor<int8_t>& al1, LocalTensor<int8_t>& al0, uint32_t kOff, uint32_t curK)
{
    uint64_t posK = kOff;
    uint64_t xm = static_cast<uint64_t>(curK) | (posK << POSK_OFFSET) | load3dXmTmp_;
    Load3DBitModeParam param;
    param.SetConfig0(xm);
    param.SetConfig1(load3dXtBase_);
    LoadData<TPosition::A2, TPosition::A1, int8_t>(al0, al1, param);
}

__aicore__ inline void Conv2dKernel::DoLoadBL0(
    LocalTensor<int8_t>& bl0, LocalTensor<int8_t>& bl1, uint32_t kOff, uint32_t curK)
{
    uint32_t kStep = GCeilDiv(curK, GK0_INT8);
    Load2DBitModeParam param;
    param.SetMStartPosition(0);
    param.SetKStartPosition(kOff / GK0_INT8);
    param.SetMStep(static_cast<uint16_t>(n1PerCore_));
    param.SetKStep(static_cast<uint16_t>(kStep));
    param.SetSrcStride(static_cast<int32_t>(n1PerCore_));
    param.SetDstStride(static_cast<uint16_t>(n1PerCore_));
    param.SetIfTranspose(false);
    LoadData<TPosition::B2, TPosition::A1, int8_t>(bl0, bl1, param);
}

__aicore__ inline void Conv2dKernel::DoCopyOut(LocalTensor<uint64_t>& scaleL1)
{
    uint64_t hwOut = static_cast<uint64_t>(ri_.hout) * ri_.wout;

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

    LocalTensor<int32_t> cl0Deq = queueCL0_.DeQue<int32_t>();
    Fixpipe<half, int32_t, CFG_COLUMN_MAJOR>(outputGm_[mIdxStart_], cl0Deq, scaleL1, fp);
    queueCL0_.FreeTensor(cl0Deq);
}

__aicore__ inline void Conv2dKernel::Process()
{
    if (!coreActive_) return;

    // GM -> L1 loads (producers on MTE2). EnQue/DeQue order them against L1->L0 loads.
    LoadFmapL1();
    LoadWeightL1();
    LoadBiasScaleL1();

    LocalTensor<int8_t>   al1 = queueAL1_.DeQue<int8_t>();
    LocalTensor<int8_t>   bl1 = queueBL1_.DeQue<int8_t>();
    LocalTensor<uint64_t> scaleL1 = queueScaleL1_.DeQue<uint64_t>();
    LocalTensor<int32_t>  biasL1;
    if (ri_.hasBias) {
        biasL1 = queueBiasL1_.DeQue<int32_t>();
    }

    SetupLoad3DBase();

    // Bias L1 -> Bias Table (consumed implicitly by Mmad via cmatrixSource).
    LocalTensor<int32_t> biasBT;
    if (ri_.hasBias) {
        biasBT = queueBiasBT_.AllocTensor<int32_t>();
        uint32_t blkCnt = (singleCoreCo_ * sizeof(int32_t) + 31) / 32;
        DataCopyParams cp(1, static_cast<uint16_t>(blkCnt), 0, 0);
        DataCopy(biasBT, biasL1[0], cp);
        queueBiasBT_.EnQue(biasBT);
        biasBT = queueBiasBT_.DeQue<int32_t>();
    }

    uint32_t kL0 = at_.kL0;
    uint32_t kL0Iters = GCeilDiv(kTotal_, kL0);

    LocalTensor<int32_t> cl0 = queueCL0_.AllocTensor<int32_t>();

    MmadParams mp;
    mp.m = ml0_;
    mp.n = singleCoreCo_;
    mp.k = kL0;

    bool firstMmad = true;

    for (uint32_t kl0 = 0; kl0 < kL0Iters; kl0++) {
        uint32_t kOff = kl0 * kL0;

        LocalTensor<int8_t> al0 = queueAL0_.AllocTensor<int8_t>();
        LocalTensor<int8_t> bl0 = queueBL0_.AllocTensor<int8_t>();

        DoLoadAL0(al1, al0, kOff, kL0);
        DoLoadBL0(bl0, bl1, kOff, kL0);

        queueAL0_.EnQue(al0);
        queueBL0_.EnQue(bl0);
        al0 = queueAL0_.DeQue<int8_t>();
        bl0 = queueBL0_.DeQue<int8_t>();

        if (firstMmad) {
            mp.cmatrixInitVal = !ri_.hasBias;
            mp.cmatrixSource  = (ri_.hasBias != 0);
            firstMmad = false;
        } else {
            mp.cmatrixInitVal = false;
            mp.cmatrixSource  = false;
        }
        mp.unitFlag = (kl0 == kL0Iters - 1) ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
        Mmad(cl0, al0, bl0, mp);

        queueAL0_.FreeTensor(al0);
        queueBL0_.FreeTensor(bl0);
    }

    queueCL0_.EnQue(cl0);
    DoCopyOut(scaleL1);

    queueAL1_.FreeTensor(al1);
    queueBL1_.FreeTensor(bl1);
    queueScaleL1_.FreeTensor(scaleL1);
    if (ri_.hasBias) {
        queueBiasBT_.FreeTensor(biasBT);
        queueBiasL1_.FreeTensor(biasL1);
    }
}

#endif  // CONV2D_KERNEL_H
