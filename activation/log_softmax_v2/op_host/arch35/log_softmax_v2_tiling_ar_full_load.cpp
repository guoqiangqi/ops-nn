/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file log_softmax_v2_tiling_ar_full_load.cpp
 * \brief
 */
#include "log_softmax_v2_tiling.h"

using namespace ge;

namespace optiling {

class LogSoftmaxV2TilingAR : public LogSoftmaxV2TilingBase, public SoftmaxV2TilingAR {
public:
    explicit LogSoftmaxV2TilingAR(gert::TilingContext* context)
        : TilingBaseClass(context),
          SoftmaxV2TilingBase(context),
          LogSoftmaxV2TilingBase(context),
          SoftmaxV2TilingAR(context)
    {}
    ~LogSoftmaxV2TilingAR() override = default;

protected:
    // log_softmax_v2 kernel仍为单轮二分累加（SecondNormComputePost要求foldPoint <= 2*VL），
    // 保留r <= 4*VL*VL安全上限；softmax_v2 kernel已支持多轮折叠故父类放开了该限制
    bool IsCapable() override
    {
        if (!SoftmaxV2TilingAR::IsCapable()) {
            return false;
        }
        const int64_t rMaxValue = CONST_FOUR * vlFp32_ * vlFp32_;
        OP_CHECK_IF(r_ > rMaxValue,
                    OP_LOGI(context_->GetNodeName(),
                            "AR full load template is not capable. actual r is %ld, larger than %ld", r_, rMaxValue),
                    return false);
        return true;
    }

    // log_softmax_v2 kernel内部仍按fp32升精度计算，临时区必须保持fp32布局，
    // 不覆写会继承父类的half缩减导致kernel越界写
    bool IsNativeB16Compute() const override { return false; }
};

REGISTER_OPS_TILING_TEMPLATE(LogSoftmaxV2, LogSoftmaxV2TilingAR, TEMPLATE_AR_FULL_LOAD_PRIORITY);

} // namespace optiling
