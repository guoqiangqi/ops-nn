/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#ifndef MUON_BMM_SCALE_ADD_CUBE_COMPUTE_TOOLS_H_
#define MUON_BMM_SCALE_ADD_CUBE_COMPUTE_TOOLS_H_

#include "kernel_cube_intf.h"
#include "kernel_operator.h"

namespace MuonBmmScaleAdd::Arch35 {

static constexpr AscendC::FixpipeConfig MUON_FIXPIPE_ROW_MAJOR = {AscendC::CO2Layout::ROW_MAJOR, true};

__aicore__ inline uint32_t MuonCeilAlign(uint32_t value, uint32_t align)
{
    return align == 0 ? value : (value + align - 1U) / align * align;
}

struct MuonCubeTileParams {
    uint32_t mSize{0};
    uint32_t nSize{0};
    uint32_t kSize{0};
    bool firstK{false};
    bool lastK{false};
};

template <typename DstType, typename SrcAType, typename SrcBType>
__aicore__ inline void MuonMmad(const AscendC::LocalTensor<DstType>& c, const AscendC::LocalTensor<SrcAType>& a,
                                const AscendC::LocalTensor<SrcBType>& b, const MuonCubeTileParams& params)
{
    AscendC::MmadParams mmadParams;
    mmadParams.m = params.mSize;
    mmadParams.n = params.nSize;
    mmadParams.k = MuonCeilAlign(params.kSize, 64U);
    mmadParams.cmatrixInitVal = params.firstK;
    mmadParams.disableGemv = true;
    mmadParams.unitFlag = params.lastK ? 3 : 2;
    AscendC::Mmad(c, a, b, mmadParams);
}

template <typename DstType, typename SrcType>
__aicore__ inline void MuonFixpipe(const AscendC::LocalTensor<DstType>& dst, const AscendC::LocalTensor<SrcType>& src,
                                   uint32_t mSize, uint32_t nSize)
{
    AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> params;
    params.params.ndNum = 1;
    params.mSize = MuonCeilAlign(mSize, 2U);
    params.nSize = MuonCeilAlign(nSize, 16U);
    params.srcStride = MuonCeilAlign(mSize, 16U);
    params.dstStride = 256;
    params.unitFlag = 3;
    params.quantPre = AscendC::QuantMode_t::NoQuant;
    params.dualDstCtl = 1;
    AscendC::Fixpipe<DstType, SrcType, MUON_FIXPIPE_ROW_MAJOR>(dst, src, params);
}

} // namespace MuonBmmScaleAdd::Arch35

#endif // MUON_BMM_SCALE_ADD_CUBE_COMPUTE_TOOLS_H_
