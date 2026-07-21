/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file smooth_l1_loss_tiling_arch35.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_SMOOTH_L1_LOSS_TILING_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_SMOOTH_L1_LOSS_TILING_H_

#include <string>
#include "register/tilingdata_base.h"
#include "atvoss/elewise/elewise_tiling.h"
#include "atvoss/reduce/reduce_tiling.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "../../op_kernel/arch35/smooth_l1_loss_tilingdata.h"

namespace optiling {

using namespace Ops::Base;

struct SmoothL1LossCompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSize = 0;
    Ops::Base::ReduceOpCompileInfo opInfo;
};

struct SmoothL1LossTilingKey {
    Ops::Base::ReduceTilingKey ReduceTiling;
    uint32_t Dtype = 20;
};

class SmoothL1LossTiling {
public:
    explicit SmoothL1LossTiling(gert::TilingContext* context) : tilingContext(context) {};
    ge::graphStatus RunTiling(const SmoothL1LossCompileInfo* compileInfo);
    SmoothL1Loss::SmoothL1LossTilingData* tiling = nullptr;

protected:
    ge::graphStatus SetTilingData();
    ge::graphStatus CheckShape();
    ge::graphStatus TilingEle();

private:
    ge::DataType outputDtype;
    gert::TilingContext* tilingContext;
    SmoothL1LossTilingKey key;
};
} // namespace optiling
#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_SMOOTH_L1_LOSS_H_
