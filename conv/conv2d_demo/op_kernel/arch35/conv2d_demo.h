/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv2d_demo.h
 * \brief Minimal AscendC conv2d kernel built on the tensor API (asc::te), following the official
 *        conv2d_forward sample: GM(NCHW) --dn2nz--> L1(NC1HWC0) --img2col--> L0A / --load--> L0B,
 *        mmad over full K, L0C --nz2dn--> GM(NCHW). One cube core computes one batch sample.
 *        Demo shape constraints: cin == cout == 16, batch <= 32, k = kh*kw*cin <= 144,
 *        Align16(hout*wout) * k * 2B <= 32KB (L0A ping region), hin*win <= 256.
 */

#ifndef IMPL_ASCENDC_CONV2D_DEMO_H
#define IMPL_ASCENDC_CONV2D_DEMO_H

#include "kernel_operator.h"
#include "tensor_api/tensor.h"
#include "conv2d_demo_tiling_data.h"

using namespace AscendC;

// compile-time demo capacities (tiling values must fit; see header comment)
constexpr uint32_t DEMO_C0 = 16;        // fp16 fractal C0
constexpr uint32_t DEMO_MAX_CIN = 16;   // demo: cin == 16 (single c1 block)
constexpr uint32_t DEMO_MAX_COUT = 16;  // demo: cout == 16
constexpr uint32_t DEMO_MAX_K = 144;    // kh*kw*cin <= 144 (3x3x16 / 1x1x16)
constexpr uint32_t DEMO_MAX_M_ALIGN = 112; // Align16(hout*wout) bound, keeps L0A <= 32KB
constexpr uint32_t DEMO_MAX_HW = 256;   // hin*win bound (L1 fmap)

__aicore__ inline void Conv2dDefaultTiling(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
                                           const Conv2DDemoTilingData* tilingData)
{
    asc_init();
    using namespace asc::te;

    const TConv2DDemoTiling* api = &(tilingData->conv2dApiDemoTiling);
    const Conv2DDemoRunInfo* run = &(tilingData->conv2dDemoRunInfo);

    const int32_t batch = static_cast<int32_t>(run->batch);
    const int32_t cin = static_cast<int32_t>(run->cin);
    const int32_t cout = static_cast<int32_t>(run->cout);
    const int32_t hi = static_cast<int32_t>(run->hin);
    const int32_t wi = static_cast<int32_t>(run->win);
    const int32_t kh = static_cast<int32_t>(run->kh);
    const int32_t kw = static_cast<int32_t>(run->kw);
    const int32_t ho = static_cast<int32_t>(run->hout);
    const int32_t wo = static_cast<int32_t>(run->wout);
    const int32_t c1 = cin / DEMO_C0;

    // one cube core per batch sample; idle cores return
    int32_t blockIdx = static_cast<int32_t>(get_block_idx());
    if (blockIdx >= batch) {
        return;
    }

    const int32_t m = ho * wo;
    const int32_t mAlign = (m + 15) / 16 * 16;
    const int32_t k = kh * kw * cin;

    // on-chip buffers with compile-time capacities
    __cbuf__ half l1FmapBuf[DEMO_MAX_HW * DEMO_MAX_CIN];
    __cbuf__ half l1WeightBuf[DEMO_MAX_K * DEMO_MAX_COUT];
    __ca__ half l0aBuf[DEMO_MAX_M_ALIGN * DEMO_MAX_K];
    __cb__ half l0bBuf[DEMO_MAX_K * DEMO_MAX_COUT];
    __cc__ float l0cBuf[DEMO_MAX_M_ALIGN * DEMO_MAX_COUT];

    auto l1Fmap = make_tensor(make_mem_ptr(l1FmapBuf),
        make_frame_layout<nc1hwc0_layout_ptn>(1, c1, hi, wi, DEMO_C0));
    auto l1Weight = make_tensor(make_mem_ptr(l1WeightBuf), make_frame_layout<zn_layout_ptn, half>(k, cout));
    auto l0a = make_tensor(make_mem_ptr(l0aBuf), make_frame_layout<nz_layout_ptn, half>(mAlign, k));
    auto l0b = make_tensor(make_mem_ptr(l0bBuf), make_frame_layout<zn_layout_ptn, half>(k, cout));
    auto l0c = make_tensor(make_mem_ptr(l0cBuf), make_frame_layout<nz_layout_ptn>(mAlign, cout));

    auto copyGm2L1 = make_copy(copy_gm_to_l1{}, gm_to_l1_trait_default{});
    auto copyImg2col = make_copy(copy_l1_to_l0a{}, l1_to_l0a_trait_default{});
    auto copyL1ToL0b = make_copy(copy_l1_to_l0b{}, l1_to_l0b_trait_default{});
    auto copyL0c2Gm = make_copy(copy_l0c_to_gm{}, l0c_to_gm_trait_default{});
    auto mmadAtom = make_mmad(mmad_operation{}, mmad_trait_default{});

    // classic HardEvent sync (no TPipe here, so static event id 0 is safe)
    event_t evtMte2ToMte1 = static_cast<event_t>(0);

    // GM fmap (per-batch NCHW) -> L1 (NC1HWC0), routed via dn2nz
    auto gmFmap = make_tensor(make_mem_ptr(reinterpret_cast<__gm__ half*>(x) +
        static_cast<uint64_t>(blockIdx) * hi * wi * cin),
        make_frame_layout<nchw_layout_ptn>(1, cin, hi, wi));
    copy(copyGm2L1, l1Fmap, gmFmap);

    // GM weight ([K, Cout] row-major, K order = (C1, KH, KW, C0)) -> L1 (ZN)
    auto gmWeight = make_tensor(make_mem_ptr(reinterpret_cast<__gm__ half*>(filter)),
        make_frame_layout<nd_ext_layout_ptn>(k, cout));
    copy(copyGm2L1, l1Weight, gmWeight);
    SetFlag<HardEvent::MTE2_MTE1>(evtMte2ToMte1);

    // L1 -> L0A(img2col + pad) / L0B
    img2col_params<half> img2colCfg;
    img2colCfg.filter_w = kw;
    img2colCfg.filter_h = kh;
    img2colCfg.m_extension = m;
    img2colCfg.k_extension = k;
    img2colCfg.stride_w = static_cast<int32_t>(api->strideW);
    img2colCfg.stride_h = static_cast<int32_t>(api->strideH);
    img2colCfg.dilation_filter_w = static_cast<int32_t>(api->dilationW);
    img2colCfg.dilation_filter_h = static_cast<int32_t>(api->dilationH);
    img2colCfg.pad_list[0] = static_cast<int32_t>(api->padLeft);
    img2colCfg.pad_list[1] = static_cast<int32_t>(api->padRight);
    img2colCfg.pad_list[2] = static_cast<int32_t>(api->padTop);
    img2colCfg.pad_list[3] = static_cast<int32_t>(api->padBottom);
    img2colCfg.pad_value = 0;
    WaitFlag<HardEvent::MTE2_MTE1>(evtMte2ToMte1);
    copy(copyImg2col.with(img2colCfg), l0a, l1Fmap);
    copy(copyL1ToL0b, l0b, l1Weight);
    SetFlag<HardEvent::MTE1_M>(evtMte2ToMte1);

    // Mmad: L0A(NZ, M, K) x L0B(ZN, K, Cout) -> L0C(NZ, M, Cout)
    WaitFlag<HardEvent::MTE1_M>(evtMte2ToMte1);
    mmad_params mmadCfg;
    mmadCfg.m = m;
    mmadCfg.n = cout;
    mmadCfg.k = k;
    mmadCfg.init_with_zero = true;
    mmad(mmadAtom.with(mmadCfg), l0c, l0a, l0b);
    SetFlag<HardEvent::M_FIX>(evtMte2ToMte1);

    // L0C(NZ) -> GM y (NCHW), routed via nz2dn
    WaitFlag<HardEvent::M_FIX>(evtMte2ToMte1);
    auto gmOut = make_tensor(make_mem_ptr(reinterpret_cast<__gm__ half*>(y) +
        static_cast<uint64_t>(blockIdx) * ho * wo * cout),
        make_frame_layout<nchw_layout_ptn>(1, cout, ho, wo));
    copy(copyL0c2Gm, gmOut, l0c);
}
#endif // IMPL_ASCENDC_CONV2D_DEMO_H
