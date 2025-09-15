/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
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
 * \file dynamic_quant_update_scatter_tiling.h
 * \brief
 */
#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_DYNAMIC_QUANT_UPDATE_SCATTER_TILING_H
#define AIR_CXX_RUNTIME_V2_OP_IMPL_DYNAMIC_QUANT_UPDATE_SCATTER_TILING_H
#include <algorithm>
#include "tiling/tiling_api.h"
#include "tiling_base/tiling_base.h"
#include "tiling_base/tiling_util.h"
#include "register/op_def_registry.h"
#include "util/math_util.h"
#include "error_util.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(DynamicQuantUpdateScatterTilingData)
TILING_DATA_FIELD_DEF(int64_t, coreNum);         // ceil_div(updates_shape[0] * updates_shape[1], eachCoreBsNum)
TILING_DATA_FIELD_DEF(int64_t, eachCoreBsNum);   // ceil_div(updates_shape[0] * updates_shape[1], ori_core_num)
TILING_DATA_FIELD_DEF(int64_t, lastCoreBsNum);   // updates_shape[0] * updates_shape[1] - eachCoreBsNum * (core_num - 1)
TILING_DATA_FIELD_DEF(int64_t, updateAxisShape); // updates_shape[axis]
TILING_DATA_FIELD_DEF(int64_t, srcBsStride);     // updates_shape[2] * updates_shape[3]
TILING_DATA_FIELD_DEF(int64_t, dstBsStride);     // data_shape[2] *  data_shape[3]
TILING_DATA_FIELD_DEF(int64_t, indexElements);   // index_shape[0]
TILING_DATA_FIELD_DEF(int64_t, numHead);         // data_shape[1]
TILING_DATA_FIELD_DEF(int64_t, sizePerHead);     // not axis shape, data_shape[2] or data_shape[3]
TILING_DATA_FIELD_DEF(int64_t, dataAxisShape);   // data_shape of axis
TILING_DATA_FIELD_DEF(int64_t, numOneBlock);     // 32 / dtype_size
TILING_DATA_FIELD_DEF(int64_t, innerLoopEle);    // nums of ele per inner loop
TILING_DATA_FIELD_DEF(int64_t, indicesShapeRank);  // rank of indices shape
TILING_DATA_FIELD_DEF(int64_t, srcFirBsStride);    // updates_shape[1] * updates_shape[2] * updates_shape[3]
TILING_DATA_FIELD_DEF(int64_t, dstFirSecBsStride); // data_shape[1] * data_shape[2] *  data_shape[3]
TILING_DATA_FIELD_DEF(int64_t, updateDim0);        // updates_shape[0]
TILING_DATA_FIELD_DEF(int64_t, updateDim1);        // updates_shape[1]
TILING_DATA_FIELD_DEF(int64_t, varElements);
TILING_DATA_FIELD_DEF(int64_t, varScalesElements);
TILING_DATA_FIELD_DEF(int64_t, updatesElements);
TILING_DATA_FIELD_DEF(int64_t, quantReptNum);
TILING_DATA_FIELD_DEF(int64_t, varOrigLastDimSize);
TILING_DATA_FIELD_DEF(int64_t, sizeSrcPerHead); // not axis shape, data_shape[2] or data_shape[3]
TILING_DATA_FIELD_DEF(int64_t, innerLoopFullRpt);
TILING_DATA_FIELD_DEF(int64_t, innerLoopTimes); // inner loop time
TILING_DATA_FIELD_DEF(int64_t, innerLoopTail);  // nums of ele tail inner loop
TILING_DATA_FIELD_DEF(int64_t, innerLoopTimesLastCore);
TILING_DATA_FIELD_DEF(int64_t, innerLoopTailLastCore);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(DynamicQuantUpdateScatter, DynamicQuantUpdateScatterTilingData)
struct DynamicQuantUpdateScatterCompileInfo {
    int64_t coreNum;
    int64_t ubSize;
};
} // namespace optiling
#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_DYNAMIC_QUANT_TILING_H
