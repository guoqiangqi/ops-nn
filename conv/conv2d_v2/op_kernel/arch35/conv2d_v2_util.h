/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv2d_v2_util.h
 * \brief
 */

#ifndef CONV2D_V2_UTIL_H
#define CONV2D_V2_UTIL_H

#include "../../common/arch35/conv_util.h"

using namespace AscendC;

constexpr uint32_t GN0 = 16;
constexpr uint32_t GM0 = 16;
constexpr uint32_t AL0_BUF_BYTES = L0A_SIZE / 2;
constexpr uint32_t BL0_BUF_BYTES = L0B_SIZE / 2;
constexpr uint32_t AL0_BUF_ELEMS = AL0_BUF_BYTES / sizeof(int8_t);
constexpr uint32_t BL0_BUF_ELEMS = BL0_BUF_BYTES / sizeof(int8_t);

static constexpr event_t EVT_WBS_DONE  = static_cast<event_t>(0);
static constexpr event_t EVT_FMAP_BUF0 = static_cast<event_t>(1);
static constexpr event_t EVT_FMAP_BUF1 = static_cast<event_t>(2);

static constexpr event_t EVT_MTE2_DONE = static_cast<event_t>(2);
static constexpr event_t EVT_FIXM_DONE = static_cast<event_t>(4);

__aicore__ inline uint32_t GCeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
__aicore__ inline uint32_t GAlignUp(uint32_t a, uint32_t b) { return GCeilDiv(a, b) * b; }

template<typename ChannelWiseT>
__aicore__ inline void LoadChannelWiseL1FullLoad(const LocalTensor<ChannelWiseT> &tensorL1,
    const GlobalTensor<ChannelWiseT> &tensorGm, uint64_t loadNum)
{
    uint64_t byteNum = sizeof(ChannelWiseT);
    InitConstValueParams<ChannelWiseT> initParams(
        1, static_cast<uint16_t>(AlignB(loadNum, BLOCK_L0_N) * 4 / C0_SIZE), 0, 0);
    InitConstValue<ChannelWiseT>(tensorL1, initParams);
    DataCopyParams dataCopyParams(1, loadNum * byteNum, 0, 0);

    uint8_t rightPadding = (uint8_t)(AlignB(loadNum * byteNum, PADDING_ALIGN_SIZE) / byteNum - loadNum);
    DataCopyPadParams padParams(true, 0, rightPadding, 0);
    DataCopyPad<ChannelWiseT>(tensorL1, tensorGm, dataCopyParams, padParams);
}

namespace conv2d {
using namespace AscendC;
using namespace conv;

} // namespace conv2d

#endif // CONV2D_V2_UTIL_H
