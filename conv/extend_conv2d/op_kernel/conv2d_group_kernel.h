// Conv2D for Atlas A5 (DAV-3510 / Ascend 950), INT8, multi-core M-split.
// fmap int8, weight int8 NZ, bias int32, scale uint64, output fp16.
// Fixpipe VDEQF16: int32 acc → per-channel vector deq → fp16.

#ifndef CONV2D_GROUP_KERNEL_H
#define CONV2D_GROUP_KERNEL_H

#include "kernel_operator.h"

using namespace AscendC;

namespace extend_conv2d_ns {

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

} // namespace extend_conv2d_ns

__aicore__ inline uint32_t GCeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
__aicore__ inline uint32_t GAlignUp(uint32_t a, uint32_t b) { return GCeilDiv(a, b) * b; }

class Conv2dGroupKernel {
    static constexpr uint32_t K0_VAL = extend_conv2d_ns::GK0_INT8;
    static constexpr uint32_t NL0 = 128;
    static constexpr uint32_t KL0 = 32;

    static constexpr uint32_t L0A_SIZE = 64 * 1024;
    static constexpr uint32_t L0B_SIZE = 64 * 1024;
    static constexpr uint32_t AL0_BUF_BYTES = L0A_SIZE / 2;
    static constexpr uint32_t BL0_BUF_BYTES = L0B_SIZE / 2;
    static constexpr uint32_t AL0_BUF_ELEMS = AL0_BUF_BYTES / sizeof(int8_t);
    static constexpr uint32_t BL0_BUF_ELEMS = BL0_BUF_BYTES / sizeof(int8_t);

public:
    __aicore__ inline Conv2dGroupKernel(const Conv2DTilingData& convTilingData) : tiling_(&convTilingData) {}
    __aicore__ inline ~Conv2dGroupKernel() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR scale, GM_ADDR y);
    __aicore__ inline const Conv2DTilingData& Tiling() const { return *tiling_; }
    __aicore__ inline void Process();

private:
    __aicore__ inline void LoadL1Buffers();
    __aicore__ inline void SetupLoad3DConfig();
    __aicore__ inline void DoLoadAL0(LocalTensor<int8_t>& al1, LocalTensor<int8_t>& al0, uint32_t kOff, uint32_t curK);
    __aicore__ inline void DoLoadBL0(LocalTensor<int8_t>& bl0, LocalTensor<int8_t>& bl1, uint32_t kOff, uint32_t curK);
    __aicore__ inline void DoCopyOut(LocalTensor<int32_t>& cl0);

    const Conv2DTilingData* tiling_;
    bool coreActive_;

    uint32_t mIdxStart_;
    uint32_t actualM_;
    uint32_t ml0_;
    uint32_t kIter_;

    uint32_t cinAligned_, coutAligned_;
    uint32_t orgWin_, orgWo_;
    uint32_t kTotal_, nzBufElems_;
    uint32_t al1ElemCount_;
    uint32_t bl1BaseBytes_;
    uint32_t biasL1OffBytes_;
    uint32_t scaleL1OffBytes_;
    bool enableBias_;

    uint32_t curHiLoadL1_;
    uint32_t padTopL1_, padBottomL1_;

    uint64_t load3dXt_;
    uint64_t load3dXmTmp_;

    GM_ADDR rawX_;
    GM_ADDR rawFilter_;
    GM_ADDR rawBias_;
    GM_ADDR rawScale_;
    GM_ADDR rawY_;
    GlobalTensor<int8_t> fmapGm_;
    GlobalTensor<int8_t> filterGm_;
    GlobalTensor<int32_t> biasGm_;
    GlobalTensor<uint64_t> scaleGm_;
    GlobalTensor<half> outputGm_;
};

__aicore__ inline void Conv2dGroupKernel::Init(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR scale, GM_ADDR y)
{
    const auto& ri = Tiling().convRunInfo;
    const auto& at = Tiling().convApiTiling;

    uint32_t blockIdx = GetBlockIdx();
    uint32_t totalBlocks = ri.batchDim * ri.hoDim;
    if (blockIdx >= totalBlocks) {
        coreActive_ = false;
        return;
    }
    coreActive_ = true;

    cinAligned_ = GAlignUp(ri.cin, K0_VAL);
    coutAligned_ = GAlignUp(ri.cout, extend_conv2d_ns::GN0);
    orgWin_ = static_cast<uint32_t>(ri.win);
    orgWo_ = static_cast<uint32_t>(ri.wout);

    uint32_t totalM = static_cast<uint32_t>(ri.hout * ri.wout);
    uint32_t singleCoreM = GAlignUp(GCeilDiv(totalM, ri.hoDim), extend_conv2d_ns::GM0);
    mIdxStart_ = blockIdx * singleCoreM;
    if (mIdxStart_ >= totalM) {
        coreActive_ = false;
        return;
    }
    actualM_ = singleCoreM;
    if (mIdxStart_ + actualM_ > totalM)
        actualM_ = totalM - mIdxStart_;
    ml0_ = GAlignUp(actualM_, extend_conv2d_ns::GM0);

    uint32_t khkw = ri.kh * ri.kw;
    kTotal_ = cinAligned_ * khkw;
    kIter_ = GCeilDiv(kTotal_, KL0);

    uint32_t K1 = GCeilDiv(kTotal_, K0_VAL);
    uint32_t N1 = GCeilDiv(coutAligned_, extend_conv2d_ns::GN0);
    nzBufElems_ = K1 * N1 * extend_conv2d_ns::GN0 * K0_VAL;

    rawX_ = x;
    rawFilter_ = filter;
    rawBias_ = bias;
    rawScale_ = scale;
    rawY_ = y;

    uint32_t hiAL1 = at.aL1SpaceSize / (orgWin_ * cinAligned_ * sizeof(int8_t));
    if (hiAL1 == 0)
        hiAL1 = 1;
    al1ElemCount_ = hiAL1 * orgWin_ * cinAligned_;

    bl1BaseBytes_ = al1ElemCount_ * sizeof(int8_t);
    uint32_t afterBl1 = bl1BaseBytes_ + nzBufElems_ * sizeof(int8_t);
    biasL1OffBytes_ = GAlignUp(afterBl1, 32);
    uint32_t afterBias = biasL1OffBytes_ + coutAligned_ * sizeof(int32_t);
    scaleL1OffBytes_ = GAlignUp(afterBias, 32);
    enableBias_ = (ri.hasBias != 0);

    uint64_t hwIn = static_cast<uint64_t>(ri.hin) * ri.win;
    uint64_t hwOut = static_cast<uint64_t>(ri.hout) * ri.wout;
    fmapGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(rawX_), ri.cin * hwIn);
    filterGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(rawFilter_), nzBufElems_);
    biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rawBias_), coutAligned_);
    scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(rawScale_), coutAligned_);
    outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rawY_), ri.cout * hwOut);
}

__aicore__ inline void Conv2dGroupKernel::LoadL1Buffers()
{
    const auto& ri = Tiling().convRunInfo;
    const auto& at = Tiling().convApiTiling;

    LocalTensor<int8_t> bl1(TPosition::B1, bl1BaseBytes_, nzBufElems_);
    DataCopy(bl1, filterGm_[0], nzBufElems_);

    uint32_t hoStart = mIdxStart_ / orgWo_;
    uint32_t hoEnd = (mIdxStart_ + actualM_ - 1) / orgWo_;
    uint32_t hiStart = hoStart * ri.strideH;
    uint32_t hiEnd = hoEnd * ri.strideH + ri.dilationH * (ri.kh - 1);
    uint32_t hiTotal = hiEnd - hiStart + 1;

    padTopL1_ = 0;
    padBottomL1_ = 0;
    curHiLoadL1_ = hiTotal;
    uint32_t hiLoadStart = hiStart;

    if (hiStart < at.padTop) {
        padTopL1_ = at.padTop - hiStart;
        curHiLoadL1_ -= padTopL1_;
        hiLoadStart = 0;
    } else {
        hiLoadStart = hiStart - at.padTop;
    }

    uint32_t hinVal = static_cast<uint32_t>(ri.hin);
    if (hiEnd >= hinVal + at.padTop) {
        padBottomL1_ = hiEnd - (hinVal + at.padTop) + 1;
        curHiLoadL1_ -= padBottomL1_;
    }

    LocalTensor<int8_t> al1(TPosition::A1, 0, al1ElemCount_);
    Dn2NzParams p;
    p.dnNum = 1;
    p.nValue = curHiLoadL1_ * orgWin_;
    p.dValue = ri.cin;
    p.srcDnMatrixStride = 0;
    p.srcDValue = static_cast<uint32_t>(ri.hin * ri.win);
    p.dstNzC0Stride = curHiLoadL1_ * orgWin_;
    p.dstNzNStride = 1;
    p.dstNzMatrixStride = 0;

    uint64_t gmOff = static_cast<uint64_t>(hiLoadStart) * ri.win;
    DataCopy(al1, fmapGm_[gmOff], p);

    if (enableBias_) {
        LocalTensor<int32_t> biasL1(TPosition::A1, biasL1OffBytes_, coutAligned_);
        DataCopy(biasL1, biasGm_[0], coutAligned_);
    }

    LocalTensor<uint64_t> scaleL1(TPosition::A1, scaleL1OffBytes_, coutAligned_);
    DataCopy(scaleL1, scaleGm_[0], coutAligned_);

    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
}

__aicore__ inline void Conv2dGroupKernel::SetupLoad3DConfig()
{
    const auto& ri = Tiling().convRunInfo;
    const auto& at = Tiling().convApiTiling;

    uint8_t padList[4] = {(uint8_t)at.padLeft, (uint8_t)at.padRight, (uint8_t)padTopL1_, (uint8_t)padBottomL1_};
    Load3DSetFMatrixCal(curHiLoadL1_, orgWin_, padList);

    load3dXt_ =
        ((static_cast<uint64_t>(ri.strideW) & extend_conv2d_ns::MASK_6) << 0) |
        ((static_cast<uint64_t>(ri.kw) & extend_conv2d_ns::MASK_8) << extend_conv2d_ns::KERNELW_OFFSET) |
        ((static_cast<uint64_t>(ri.kh) & extend_conv2d_ns::MASK_8) << extend_conv2d_ns::KERNELH_OFFSET) |
        ((static_cast<uint64_t>(ri.strideH) & extend_conv2d_ns::MASK_6) << extend_conv2d_ns::STRIDEH_OFFSET) |
        ((static_cast<uint64_t>(ri.kw) & extend_conv2d_ns::NINTH_BIT_MASK)
         << extend_conv2d_ns::KERNELW_HIGHEST_BIT_OFFSET) |
        ((static_cast<uint64_t>(ri.kh) & extend_conv2d_ns::NINTH_BIT_MASK)
         << extend_conv2d_ns::KERNELH_HIGHEST_BIT_OFFSET) |
        ((static_cast<uint64_t>(ri.dilationW) & extend_conv2d_ns::MASK_8) << extend_conv2d_ns::DILATIONW_OFFSET) |
        ((static_cast<uint64_t>(ri.dilationH) & extend_conv2d_ns::MASK_8) << extend_conv2d_ns::DILATIONH_OFFSET) |
        ((static_cast<uint64_t>(cinAligned_) & extend_conv2d_ns::MASK_16) << extend_conv2d_ns::CIN_OFFSET);

    LoadDataRepeatParamWithStride repeatParams(0, 1, 0, static_cast<uint16_t>(ml0_ / extend_conv2d_ns::GM0));
    SetLoadDataRepeatWithStride(repeatParams);

    uint32_t posM = mIdxStart_ % orgWo_;
    load3dXmTmp_ = ((static_cast<uint64_t>(ml0_) & extend_conv2d_ns::MASK_16) << extend_conv2d_ns::MSTEP_OFFSET) |
                   ((static_cast<uint64_t>(posM) & extend_conv2d_ns::MASK_16) << extend_conv2d_ns::POSM_OFFSET);
}

__aicore__ inline void Conv2dGroupKernel::DoLoadAL0(
    LocalTensor<int8_t>& al1, LocalTensor<int8_t>& al0, uint32_t kOff, uint32_t curK)
{
    uint64_t posK = kOff;
    uint64_t xm = static_cast<uint64_t>(curK) | (posK << extend_conv2d_ns::POSK_OFFSET) | load3dXmTmp_;
    Load3DBitModeParam param;
    param.SetConfig0(xm);
    param.SetConfig1(load3dXt_);
    LoadData<TPosition::A2, TPosition::A1, int8_t>(al0, al1, param);
}

__aicore__ inline void Conv2dGroupKernel::DoLoadBL0(
    LocalTensor<int8_t>& bl0, LocalTensor<int8_t>& bl1, uint32_t kOff, uint32_t curK)
{
    uint32_t kStep = GCeilDiv(curK, K0_VAL);
    uint32_t mStep = GCeilDiv(NL0, extend_conv2d_ns::GN0);
    Load2DBitModeParam param;
    param.SetMStartPosition(0);
    param.SetKStartPosition(kOff / K0_VAL);
    param.SetMStep(static_cast<uint16_t>(mStep));
    param.SetKStep(static_cast<uint16_t>(kStep));
    param.SetSrcStride(static_cast<int32_t>(GCeilDiv(coutAligned_, extend_conv2d_ns::GN0)));
    param.SetDstStride(static_cast<uint16_t>(mStep));
    param.SetIfTranspose(false);
    LoadData<TPosition::B2, TPosition::B1, int8_t>(bl0, bl1, param);
}

__aicore__ inline void Conv2dGroupKernel::DoCopyOut(LocalTensor<int32_t>& cl0)
{
    const auto& ri = Tiling().convRunInfo;
    uint64_t hwOut = static_cast<uint64_t>(ri.hout) * ri.wout;

    FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> fp;
    fp.nSize = NL0;
    fp.mSize = actualM_;
    fp.srcStride = ml0_;
    fp.dstStride = static_cast<uint32_t>(hwOut);
    fp.quantPre = QuantMode_t::VDEQF16;
    fp.reluEn = false;
    fp.params.dnNum = 1;
    fp.params.srcNzMatrixStride = 0;
    fp.params.dstDnMatrixStride = 0;
    fp.params.srcNzC0Stride = 1;

    LocalTensor<uint64_t> scaleL1(TPosition::A1, scaleL1OffBytes_, coutAligned_);
    Fixpipe<half, int32_t, CFG_COLUMN_MAJOR>(outputGm_[mIdxStart_], cl0, scaleL1, fp);
}

__aicore__ inline void Conv2dGroupKernel::Process()
{
    if (!coreActive_)
        return;

    LoadL1Buffers();
    SetupLoad3DConfig();

    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));

    LocalTensor<int8_t> al1(TPosition::A1, 0, al1ElemCount_);
    LocalTensor<int8_t> bl1(TPosition::B1, bl1BaseBytes_, nzBufElems_);

    constexpr uint32_t L0C_ELEMS = 256 * 1024 / sizeof(int32_t);
    LocalTensor<int32_t> cl0(TPosition::CO1, 0, L0C_ELEMS);

    MmadParams mp;
    mp.m = ml0_;
    mp.n = NL0;
    mp.k = KL0;
    mp.unitFlag = false;

    LocalTensor<int8_t> al0_0(TPosition::A2, 0, AL0_BUF_ELEMS);
    LocalTensor<int8_t> bl0_0(TPosition::B2, 0, BL0_BUF_ELEMS);

    if (enableBias_) {
        constexpr uint32_t BT_ALIGN = 64;
        uint32_t btElemNum = GAlignUp(NL0 * sizeof(int32_t), BT_ALIGN) / sizeof(int32_t);
        LocalTensor<int32_t> biasBT(TPosition::C2, 0, btElemNum);
        LocalTensor<int32_t> biasL1(TPosition::A1, biasL1OffBytes_, coutAligned_);
        uint32_t blkCnt = (NL0 * sizeof(int32_t) + 31) / 32;
        DataCopyParams cp(1, blkCnt, 0, 0);
        DataCopy(biasBT, biasL1[0], cp);
    }
    DoLoadAL0(al1, al0_0, 0, KL0);
    DoLoadBL0(bl0_0, bl1, 0, KL0);
    SetFlag<HardEvent::MTE1_M>(static_cast<event_t>(0));

    WaitFlag<HardEvent::MTE1_M>(static_cast<event_t>(0));
    mp.cmatrixInitVal = !enableBias_;
    mp.cmatrixSource = enableBias_;
    Mmad(cl0, al0_0, bl0_0, mp);

    mp.cmatrixInitVal = false;
    mp.cmatrixSource = false;

    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));

    for (uint32_t k = 1; k < kIter_; k++) {
        uint32_t kOff = k * KL0;
        uint32_t buf = k % 2;
        event_t ev = static_cast<event_t>(buf);

        LocalTensor<int8_t> al0(TPosition::A2, buf * AL0_BUF_BYTES, AL0_BUF_ELEMS);
        LocalTensor<int8_t> bl0(TPosition::B2, buf * BL0_BUF_BYTES, BL0_BUF_ELEMS);

        WaitFlag<HardEvent::M_MTE1>(ev);
        DoLoadAL0(al1, al0, kOff, KL0);
        DoLoadBL0(bl0, bl1, kOff, KL0);
        SetFlag<HardEvent::MTE1_M>(ev);

        WaitFlag<HardEvent::MTE1_M>(ev);
        Mmad(cl0, al0, bl0, mp);
        SetFlag<HardEvent::M_MTE1>(ev);
    }

    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));

    SetFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
    WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
    DoCopyOut(cl0);
}

#endif
