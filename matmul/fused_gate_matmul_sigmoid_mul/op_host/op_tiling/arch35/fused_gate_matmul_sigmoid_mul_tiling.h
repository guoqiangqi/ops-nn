/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "op_host/tiling_base.h"
#include "fused_gate_matmul_sigmoid_mul_compile_info.h"
#include "../../../op_kernel/arch35/fused_gate_matmul_sigmoid_mul_tiling_data.h"

namespace optiling::fused_gate_matmul_sigmoid_mul {

class FusedGateMatmulSigmoidMulTiling : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit FusedGateMatmulSigmoidMulTiling(gert::TilingContext* context) : TilingBaseClass(context) {}
    ~FusedGateMatmulSigmoidMulTiling() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;

private:
    ge::graphStatus SetCubeTiling();
    ge::graphStatus CheckUbSize() const;

    FusedGateMatmulSigmoidMulCompileInfo platformInfo_{};
    FGM::FusedGateMatmulSigmoidMulTilingData tilingData_{};
    uint64_t cvStages_ = 1;
    uint64_t fullLoadWeight_ = 0;
};

} // namespace optiling::fused_gate_matmul_sigmoid_mul
