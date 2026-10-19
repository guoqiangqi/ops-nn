/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file qbmm_x2_pergroup_aic.h
 * \brief A8W8/A8W4 weight-policy aliases for the shared CMCT Cube block.
 */
#pragma once
#include "cmct/block/block_mmad_x2_pergroup.h"

namespace QuantBatchMatmulV3 {
template <class BType, bool TransB>
using QbmmX2PerGroupMmad = Cmct::Gemm::Block::BlockMmadX2PerGroup<
    Cmct::Gemm::X2PerGroupWeightTraits<BType>, TransB>;

template <bool TransB>
using QbmmX2PerGroupA8W8Mmad = QbmmX2PerGroupMmad<int8_t, TransB>;

template <bool TransB>
using QbmmX2PerGroupA8W4Mmad = QbmmX2PerGroupMmad<AscendC::int4b_t, TransB>;
} // namespace QuantBatchMatmulV3
