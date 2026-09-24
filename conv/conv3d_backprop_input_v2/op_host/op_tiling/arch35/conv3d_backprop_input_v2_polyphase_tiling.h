/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV3D_BACKPROP_INPUT_V2_POLYPHASE_TILING_H
#define CONV3D_BACKPROP_INPUT_V2_POLYPHASE_TILING_H

#include "conv3d_backprop_input_v2_inner_product_tiling.h"

namespace Ops {
namespace NN {
namespace Conv {

namespace Polyphase {
struct Plan;
}

class Conv3DBackpropInputV2PolyphaseTiling : public Conv3DDXV2InnerProductTiling {
public:
    explicit Conv3DBackpropInputV2PolyphaseTiling(
        gert::TilingContext* context, optiling::OpTypeV2 opType = optiling::OpTypeV2::kConv3DBackpropInputV2);
    ~Conv3DBackpropInputV2PolyphaseTiling() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;

private:
    bool PreferLegacy(const Polyphase::Plan& plan, uint64_t cores) const;
    bool BuildPlan();
    bool PreferSmallShape(uint32_t singleCoreM) const;
    static bool MultiplySmallShapeValue(uint64_t factor, uint64_t& value);
};

} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV3D_BACKPROP_INPUT_V2_POLYPHASE_TILING_H
