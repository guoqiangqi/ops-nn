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
 * \file hadamard_dynamic_quant_v3_tiling.h
 * \brief HadamardDynamicQuantV3算子arch35 tiling类定义
 */
#ifndef __OP_HOST_HADAMARD_DYNAMIC_QUANT_V3_TILING_H__
#define __OP_HOST_HADAMARD_DYNAMIC_QUANT_V3_TILING_H__

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "op_host/tiling_base.h"
#include "../../op_kernel/arch35/hadamard_dynamic_quant_v3_tiling_data.h"

namespace Ops {
namespace NN {
namespace HadamardDynamicQuantV3 {

struct HadamardDynamicQuantV3AptCompileInfo {
    uint64_t l1Size{0};
    uint64_t l2Size{0};
    uint64_t l0ASize{0};
    uint64_t l0BSize{0};
    uint64_t l0CSize{0};
    uint64_t ubSize{0};
    uint64_t aicNum{0};
    uint64_t aivNum{0};
};

struct HadamardDynamicQuantV3AptInfo {
    int64_t M = 0;
    int64_t N = 0;
    int64_t K = 128;
    int64_t nKRatio = 0;
    uint64_t rotType = 0;
    bool isSignHNz = true;
    bool initFlag = false;
    ge::DataType dataType = ge::DT_BF16;
    ge::DataType dstType = ge::DT_FLOAT8_E4M3FN;
    const char* opName = "HadamardDynamicQuantV3Apt";
    uint32_t realCoreNum = 0;
};

class HadamardDynamicQuantV3AptTiling : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit HadamardDynamicQuantV3AptTiling(gert::TilingContext* context)
        : Ops::NN::Optiling::TilingBaseClass(context)
    {
        InitCompileInfo();
    };
    ~HadamardDynamicQuantV3AptTiling() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;

protected:
    void InitCompileInfo();
    ge::graphStatus CheckContext();
    ge::graphStatus AnalyzeDtype();
    ge::graphStatus AnalyzeAttrs();
    ge::graphStatus AnalyzeShapes();
    ge::graphStatus ParseAttrValues();
    ge::graphStatus ValidateSignHShape(const gert::Shape& signHShape);
    ge::graphStatus ValidateScaleShape(const gert::Shape& mxscaleShape, const gert::Shape& scaleShape);
    void PrintTilingData();
    ge::graphStatus CalcTilingData();
    bool SetMatmulTiling();

    HadamardDynamicQuantV3Opt::HadamardDynamicQuantV3TilingData tilingData_;
    HadamardDynamicQuantV3AptInfo inputParams_;
    HadamardDynamicQuantV3AptCompileInfo compileInfo_;
    size_t tilingDataSize_ = 0;
};
} // namespace HadamardDynamicQuantV3
} // namespace NN
} // namespace Ops
#endif // __OP_HOST_HADAMARD_DYNAMIC_QUANT_V3_TILING_H__
