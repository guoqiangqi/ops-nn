/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file avg_pool3_d_grad_ndhwc_tiling.h
 * \brief NDHWC scheme entry for 3D average pooling backward (arch35).
 *        The NDHWC tiling logic has been removed: IsCapable() always returns
 *        false so the op falls back to the SIMT scheme.
 */

#ifndef OP_IMPL_AVG_POOL3_D_GRAD_NDHWC_TILING_H_
#define OP_IMPL_AVG_POOL3_D_GRAD_NDHWC_TILING_H_

#include "avg_pool3_d_grad_tiling_base.h"

namespace optiling {

class AvgPool3DGradNDHWCTiling : public AvgPool3DGradTilingBase {
public:
    explicit AvgPool3DGradNDHWCTiling(gert::TilingContext* context) : AvgPool3DGradTilingBase(context) {}
    ~AvgPool3DGradNDHWCTiling() override {}

protected:
    bool IsCapable() override;
};

} // namespace optiling

#endif // OP_IMPL_AVG_POOL3_D_GRAD_NDHWC_TILING_H_