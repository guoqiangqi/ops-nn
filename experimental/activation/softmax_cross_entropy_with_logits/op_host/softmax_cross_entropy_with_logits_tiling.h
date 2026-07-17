/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file softmax_cross_entropy_with_logits_tiling.h
 * \brief TilingData definition for SoftmaxCrossEntropyWithLogits.
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_SOFTMAX_CROSS_ENTROPY_WITH_LOGITS_H
#define OPS_BUILT_IN_OP_TILING_RUNTIME_SOFTMAX_CROSS_ENTROPY_WITH_LOGITS_H

#include <iostream>
#include <cstring>

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "tiling/tiling_api.h"
#include "tiling/activation/softmax_tiling.h"   // SoftMaxTiling + SoftMaxTilingFunc (host)
#include "lib/reduce/reduce_tiling.h"           // GetReduceSumMaxMinTmpSize (medMode AR shTmp)

namespace optiling {
BEGIN_TILING_DATA_DEF(SoftmaxCrossEntropyWithLogitsTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, rowCount);        // N (flattened leading dims)
  TILING_DATA_FIELD_DEF(uint32_t, colCount);        // C (reduction axis, last dim)
  TILING_DATA_FIELD_DEF(uint32_t, useCoreNums);     // cores actually used
  TILING_DATA_FIELD_DEF(uint32_t, rowsPerCore);     // rows for a non-tail core
  TILING_DATA_FIELD_DEF(uint32_t, rowsPerCoreTail); // rows for the last core
  TILING_DATA_FIELD_DEF(uint32_t, bigC);            // 0 = single-pass (row fits UB), 1 = column-tiled
  TILING_DATA_FIELD_DEF(uint32_t, colTileLen);      // columns per tile in big-C mode
  TILING_DATA_FIELD_DEF(uint32_t, colLoopNum);      // number of column tiles (big-C)
  TILING_DATA_FIELD_DEF(uint32_t, colTailLen);      // columns in the last tile (big-C)
  TILING_DATA_FIELD_DEF(uint32_t, lossChunk);       // rows per loss DataCopyPad flush
  TILING_DATA_FIELD_DEF(uint32_t, rowsPerBlock);    // rows per SoftMax block (small-C)
  TILING_DATA_FIELD_DEF(uint32_t, lsWorkspace);     // bytes of UB tmp for SoftMax api
  TILING_DATA_FIELD_DEF(uint32_t, medMode);         // 1 = medium-C manual-softmax single-buffer big-R path
  TILING_DATA_FIELD_DEF_STRUCT(SoftMaxTiling, lsTiling);  // SoftMax api tiling for [rowsPerBlock, C]
  TILING_DATA_FIELD_DEF(uint32_t, rowWiseRowsPerGroup);
  TILING_DATA_FIELD_DEF(uint32_t, rowWiseBaseRowsPerCore);
  TILING_DATA_FIELD_DEF(uint32_t, rowWiseExtraCoreCount);
  TILING_DATA_FIELD_DEF(uint32_t, rowWiseMaxRowsPerCore);
  TILING_DATA_FIELD_DEF(uint32_t, rowWiseReduceTmpMin);
  TILING_DATA_FIELD_DEF(uint32_t, rowWiseReduceTmpMax);
  TILING_DATA_FIELD_DEF(uint32_t, rowWiseUbRequiredBytes);
  TILING_DATA_FIELD_DEF(uint32_t, gradUsesLabelSum);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SoftmaxCrossEntropyWithLogits, SoftmaxCrossEntropyWithLogitsTilingData)
} // namespace optiling

#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_SOFTMAX_CROSS_ENTROPY_WITH_LOGITS_H
