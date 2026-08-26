/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RMS_NORM_GRAD_QUANT_DTYPE_CHECK_H
#define RMS_NORM_GRAD_QUANT_DTYPE_CHECK_H

#include <string>

#include "op_common/log/log.h"
#include "rms_norm_grad_quant_tiling.h"

namespace optiling {

inline ge::graphStatus CheckRmsNormGradQuantOffsetAndOutputDtypes(gert::TilingContext* context, int64_t offsetXIndex)
{
    auto offsetXDesc = context->GetInputDesc(offsetXIndex);
    if (offsetXDesc != nullptr) {
        const auto offsetXDtype = offsetXDesc->GetDataType();
        if (offsetXDtype != ge::DataType::DT_INT32) {
            std::string dtypeMsg = Ops::Base::ToString(offsetXDtype);
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "offsetX", dtypeMsg.c_str(),
                                                  "The dtype of input offsetX should be INT32");
            return ge::GRAPH_FAILED;
        }
    }

    auto dxDesc = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, dxDesc);
    const auto dxDtype = dxDesc->GetDataType();
    OP_CHECK_IF((dxDtype != ge::DataType::DT_HIFLOAT8 && dxDtype != ge::DataType::DT_INT8),
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "dx", Ops::Base::ToString(dxDtype).c_str(),
                                           "HIFLOAT8 or INT8"),
                return ge::GRAPH_FAILED);

    auto dgammaDesc = context->GetOutputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, dgammaDesc);
    const auto dgammaDtype = dgammaDesc->GetDataType();
    OP_CHECK_IF((dgammaDtype != ge::DataType::DT_FLOAT),
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "dgamma", Ops::Base::ToString(dgammaDtype).c_str(),
                                           "FLOAT"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

#endif
