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
 * \file max_pool_grad_nhwc_small_kernel_tiling.h
 * \brief
 */

#ifndef MAX_POOL_GRAD_NHWC_SMALL_KERNEL_TILING_H_
#define MAX_POOL_GRAD_NHWC_SMALL_KERNEL_TILING_H_

#include "max_pool_grad_nhwc_scatter_tiling_common.h"
#include "max_pool_grad_tiling.h"

namespace optiling {

class MaxPoolGradNHWCSmallKernelTiling : public MaxPoolGradTilingBase {
public:
    explicit MaxPoolGradNHWCSmallKernelTiling(gert::TilingContext* context)
        : MaxPoolGradTilingBase(context),
          base(new MaxPoolGradNHWCScatterCommonTiling(&scatterInputData_))
    {}

    ~MaxPoolGradNHWCSmallKernelTiling() override
    {
        delete base;
    }

private:
    MaxPoolGradNHWCScatterInputInfo scatterInputData_;
    MaxPoolGradNHWCScatterCommonTiling* base;

    uint64_t GetTilingKey() const override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
};

} // namespace optiling

#endif // MAX_POOL_GRAD_NHWC_SMALL_KERNEL_TILING_H_