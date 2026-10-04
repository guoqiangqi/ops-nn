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
 * \file fused_mat_mul_sigmoid_tiling.h
 * \brief
 */

#ifndef FUSED_MAT_MUL_SIGMOID_TILING_H_
#define FUSED_MAT_MUL_SIGMOID_TILING_H_

#include "op_host/tiling_base.h"
#include "../../op_kernel/fused_mat_mul_sigmoid_tiling_data.h"

namespace optiling {
struct FusedMatMulSigmoidCompileInfo {
    uint32_t aicNum = 0;
    uint32_t aivNum = 0;
    uint64_t l1Size = 0;
    uint64_t l0aSize = 0;
    uint64_t l0bSize = 0;
    uint64_t l0cSize = 0;
    uint64_t ubSize = 0;
    NpuArch npuArch = NpuArch::DAV_RESV;
};

void InitFusedMatMulSigmoidCompileInfo(fe::PlatFormInfos* platformInfo, FusedMatMulSigmoidCompileInfo& compileInfo);

class FusedMatMulSigmoidTiling : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit FusedMatMulSigmoidTiling(gert::TilingContext* context) : Ops::NN::Optiling::TilingBaseClass(context) {}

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
    ge::graphStatus CheckDtypeAndFormat() const;
    ge::graphStatus CheckBiasShape() const;

    FusedMatMulSigmoid::FusedMatMulSigmoidTilingData tilingData_;
    FusedMatMulSigmoidCompileInfo compileInfo_;
};
} // namespace optiling

#endif // FUSED_MAT_MUL_SIGMOID_TILING_H_
