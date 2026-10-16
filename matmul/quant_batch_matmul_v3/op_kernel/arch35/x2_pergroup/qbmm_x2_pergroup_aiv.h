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
 * \file qbmm_x2_pergroup_aiv.h
 * \brief Compatibility alias for the shared FP16-group/FP32-reduction CMCT epilogue.
 */
#pragma once
#include "cmct/epilogue/block_epilogue_x2_pergroup.h"

namespace QuantBatchMatmulV3 {
using QbmmX2PerGroupAiv = Cmct::Gemm::Block::BlockEpilogueX2PerGroup;
} // namespace QuantBatchMatmulV3
