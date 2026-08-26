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
 * \file avg_pool3_d_grad_ndhwc_tiling.cpp
 * \brief NDHWC scheme entry for 3D average pooling backward (arch35).
 *        The NDHWC tiling logic has been removed; the scheme is disabled and
 *        the op always falls back to the SIMT scheme.
 */

#include "op_host/tiling_templates_registry.h"
#include "avg_pool3_d_grad_ndhwc_tiling.h"

namespace optiling {

bool AvgPool3DGradNDHWCTiling::IsCapable() { return false; }

REGISTER_OPS_TILING_TEMPLATE(AvgPool3DGrad, AvgPool3DGradNDHWCTiling, 10);

} // namespace optiling