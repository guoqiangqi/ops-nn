/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RUNTIME_V2_OP_IMPL_APPLY_ADAM_V2_TILING_H_
#define RUNTIME_V2_OP_IMPL_APPLY_ADAM_V2_TILING_H_

#include "register/tilingdata_base.h"
#include "atvoss/elewise/elewise_tiling.h"
#include "../../op_kernel/arch35/apply_adam_v2_tiling_struct.h"

namespace optiling {
struct ApplyAdamV2CompileInfo {
    uint64_t coreNum;
    uint64_t ubSize;
};

class ApplyAdamV2Tiling {
public:
    explicit ApplyAdamV2Tiling(gert::TilingContext* context) : tilingContext_(context){};

    ge::graphStatus RunTiling();
    ApplyAdamV2TilingData* tiling_ = nullptr;

protected:
    ge::graphStatus ValidateInput();
    ge::graphStatus ParseAttrs();
    ge::graphStatus PrecomputeScalars();
    ge::graphStatus CalculateTiling();
    ge::graphStatus SetTilingData();
    bool CheckIsScalar(int32_t inputIdx);
    ge::graphStatus CheckShape();

private:
    gert::TilingContext* tilingContext_ = nullptr;
    ge::DataType varDtype_;
    std::string adamMode_;
    int32_t adamModeInt_ = 0;
};

} // namespace optiling

#endif // RUNTIME_V2_OP_IMPL_APPLY_ADAM_V2_TILING_H_
