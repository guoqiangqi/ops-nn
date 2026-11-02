/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR
 * A PARTICULAR PURPOSE. See LICENSE in the root of the software repository for
 * the full text of the License.
 */

/* !
 * \file group_norm_grad_vf.h
 * \brief SIMD VF bodies (__simd_vf__) for group_norm_grad
 *        (base / common / g_full_load / recompute / small_ng_c_full_load).
 *
 * The __aicore__ entry wrappers in the host files launch these VF bodies via
 * asc_vf_call.
 *
 * Cast traits and the dtype load/store helpers stay in
 * group_norm_grad_common.h (shared by its __aicore__ helpers and
 * __simd_callee__ variants). TwoRowAdd / TwoRowAddWithTail are shared
 * __simd_callee__ definitions (their call sites all live inside __simd_vf__
 * bodies). CANN Reg APIs (LoadAlign/StoreAlign/Add/Mul/Axpy/MulDstAdd/
 * MulAddDst/Move/Duplicate/Cast/Or/Pack/UnPack/LoadUnAlign/StoreUnAlign/LoadUnAlignPre/
 * StoreUnAlignPost/UpdateMask/CreateMask/LocalMemBar/Reduce/plt_b32 ...) are
 * intrinsic
 * __simd_callee__ overloads resolved via ADL and are kept as-is.
 */

#ifndef GROUP_NORM_GRAD_VF_H
#define GROUP_NORM_GRAD_VF_H

#include "kernel_operator.h"

namespace GroupNormGrad {
using namespace AscendC;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LoadUnAlignPre;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreDist;
using AscendC::Reg::StoreUnAlignPost;
using AscendC::Reg::UnalignRegForLoad;
using AscendC::Reg::UnalignRegForStore;
using AscendC::Reg::UpdateMask;

// ======================= row helpers moved from GroupNormGradBase
// ======================= Only called inside __simd_vf__ VF bodies (all
// original call sites moved into VF bodies).
// ======================= row helpers moved from GroupNormGradBase
// ======================= Only called inside __simd_vf__ VF bodies (all
// original call sites moved into VF bodies).

__simd_callee__ inline void TwoRowAddWithTail(RegTensor<float>& dst, __ubuf__ float* input, MaskReg& preg,
                                              uint32_t offset1, uint32_t offset2, uint32_t offset3, uint32_t offset4,
                                              RegTensor<float>& rem, RegTensor<float>& nextRow,
                                              RegTensor<float>& remNextRow)
{
    LoadAlign(dst, ((__ubuf__ float*)(input) + (offset1)));
    LoadAlign(rem, ((__ubuf__ float*)(input) + (offset2)));
    Add(dst, dst, rem, preg);
    LoadAlign(nextRow, ((__ubuf__ float*)(input) + (offset3)));
    LoadAlign(remNextRow, ((__ubuf__ float*)(input) + (offset4)));
    Add(nextRow, nextRow, remNextRow, preg);
    Add(dst, dst, nextRow, preg);
}

__simd_callee__ inline void TwoRowAdd(RegTensor<float>& dst, __ubuf__ float* input, MaskReg& preg, uint32_t offset1,
                                      uint32_t offset2, RegTensor<float>& nextRow)
{
    LoadAlign(dst, ((__ubuf__ float*)(input) + (offset1)));
    LoadAlign(nextRow, ((__ubuf__ float*)(input) + (offset2)));
    Add(dst, dst, nextRow, preg);
}

// ======================= group_norm_grad_base.h =======================

// ======================= group_norm_grad_common.h =======================

// ======================= group_norm_grad_g_full_load.h =======================

// ======================= group_norm_grad_recompute.h =======================

// ======================= group_norm_grad_small_ng_c_full_load.h
// =======================

} // namespace GroupNormGrad

#endif // GROUP_NORM_GRAD_VF_H
