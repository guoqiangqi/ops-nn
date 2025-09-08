/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file masked_softmax_with_rel_pos_bias_tiling.h
 * \brief
 */
#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_MASKED_SOFTMAX_WITH_RELPOSBIAS_TILING_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_MASKED_SOFTMAX_WITH_RELPOSBIAS_TILING_H_
#include <cstdint>
#include <vector>
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {

// tiling 要考虑字节对齐
BEGIN_TILING_DATA_DEF(MaskedSoftmaxWithRelPosBiasTilingData)
TILING_DATA_FIELD_DEF(uint32_t, tailStartCoreIdx);
TILING_DATA_FIELD_DEF(uint32_t, singleCoreSize);
TILING_DATA_FIELD_DEF(uint32_t, w);
TILING_DATA_FIELD_DEF(uint32_t, n);
TILING_DATA_FIELD_DEF(uint32_t, s1);
TILING_DATA_FIELD_DEF(uint32_t, s2);
TILING_DATA_FIELD_DEF(uint32_t, wns1s2);
TILING_DATA_FIELD_DEF(uint32_t, wns1);
TILING_DATA_FIELD_DEF(uint32_t, ws1s2);
TILING_DATA_FIELD_DEF(uint32_t, ns1s2);
TILING_DATA_FIELD_DEF(uint32_t, ws1);
TILING_DATA_FIELD_DEF(uint32_t, ns1);
TILING_DATA_FIELD_DEF(uint32_t, s1s2);
TILING_DATA_FIELD_DEF(uint32_t, wns1s2Aligned);
TILING_DATA_FIELD_DEF(uint32_t, s1s2Aligned);
TILING_DATA_FIELD_DEF(uint32_t, ns1s2Aligned);
TILING_DATA_FIELD_DEF(uint32_t, s2Aligned);
TILING_DATA_FIELD_DEF(uint32_t, s2DtypeSize);
TILING_DATA_FIELD_DEF(uint32_t, inQueueLen);
TILING_DATA_FIELD_DEF(uint32_t, maskQueueLen);
TILING_DATA_FIELD_DEF(uint32_t, attenBiasNum);
TILING_DATA_FIELD_DEF(uint32_t, stackNum);
TILING_DATA_FIELD_DEF(uint32_t, loopNum);
TILING_DATA_FIELD_DEF(uint32_t, loopTailNum);
TILING_DATA_FIELD_DEF(uint32_t, xCopyEleNum);
TILING_DATA_FIELD_DEF(uint32_t, tailXCopyEleNum);
TILING_DATA_FIELD_DEF(float, scaleValue);
TILING_DATA_FIELD_DEF(uint32_t, castTempSize);
TILING_DATA_FIELD_DEF(uint32_t, tmpXubSize);
TILING_DATA_FIELD_DEF(uint32_t, tmpMaskUbSize);
TILING_DATA_FIELD_DEF_STRUCT(SoftMaxTiling, softmaxTilingData);
TILING_DATA_FIELD_DEF_STRUCT(SoftMaxTiling, tailSoftmaxTilingData);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MaskedSoftmaxWithRelPosBias, MaskedSoftmaxWithRelPosBiasTilingData)
} // optiling
#endif