/**
 * Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
 * This File is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
 * Please refer to the Licence for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See
 * LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file repeat_interleave_grad_int_repeat_tiling.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_GRAD_INT_REPEAT_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_GRAD_INT_REPEAT_H_

#include "register/tilingdata_base.h"
#include "repeat_interleave_grad.h"

namespace optiling {

namespace RIGintRepeat {
ge::graphStatus Tiling4RIGIntRepeat(gert::TilingContext* context, const RepeatInterleaveGradCompileInfo* compileInfo);

bool IsIntRepeat(gert::TilingContext* context);

} // namespace RIGintRepeat

struct repeatInterleaveGradTilingKey {
    Ops::Base::ReduceTilingKey ReduceTiling;
    uint32_t templateNum;
};

} // namespace optiling
#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_GRAD_INT_REPEAT_H_