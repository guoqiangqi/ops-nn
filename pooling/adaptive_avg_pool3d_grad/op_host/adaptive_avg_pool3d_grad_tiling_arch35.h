// /**
//  * This program is free software, you can redistribute it and/or modify.
//  * Copyright (c) 2025 Huawei Technologies Co., Ltd.
//  * This file is a part of the CANN Open Software.
//  * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */

// /*!
//  * \file adaptive_avg_pool3d_grad_tiling_arch35.h
//  * \brief
//  */
// #ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_ADAPTIVE_AVG_POOL3D_GRAD_ARCH35_H
// #define OPS_BUILD_IN_OP_TILING_RUNTIME_ADAPTIVE_AVG_POOL3D_GRAD_ARCH35_H

// #include "log/log.h"
// #include "register/op_impl_registry.h"
// #include "register/tilingdata_base.h"
// #include "tiling_base/tiling_base.h"
// #include "tiling_base/tiling_templates_registry.h"
// #include "util/math_util.h"
// #include "../op_kernel/arch35/adaptive_avg_pool3d_grad_struct.h"

// using namespace AdaptiveAvgPool3DGradOp;

// namespace optiling {
// using Ops::NN::Optiling::TilingBaseClass;

// struct AdaptiveAvgPool3DGradInputInfo {
//     int64_t nX{1};
//     int64_t cX{1};
//     int64_t dX{1};
//     int64_t hX{1};
//     int64_t wX{1};
//     int64_t nGrad{1};
//     int64_t cGrad{1};
//     int64_t dGrad{1};
//     int64_t hGrad{1};
//     int64_t wGrad{1};
//     int64_t gradShapeSize{0};
//     ge::DataType inputDtype{ge::DataType::DT_FLOAT};
//     ge::Format inputFormat{ge::Format::FORMAT_NCDHW};
//     int64_t isInt32Meet{1};
// };

// struct AdaptiveAvgPool3DGradNCDHWBaseInfo {
//     int64_t vRegSize{0};
//     int64_t ubBlockSize{0};
//     int64_t availableUb{0};
//     int64_t totalCoreNum{0};
//     int64_t coreUsedForBestPerformance{0};
//     int64_t inputNCSize{0};
//     int64_t maxDataNumInOneBlock{0};
//     int64_t proDataNumInOneBeatT2{0};
// };

// struct AdaptiveAvgPool3DGradNCDHWSplitInfo {
//     // DoUBTiling
//     int64_t isCheckRange{0};

//     int64_t highAxisInner{0};
//     int64_t highAxisTail{0};
//     int64_t highAxisOuter{0};

//     int64_t dOutputInner{0};
//     int64_t dOutputTail{0};
//     int64_t dOutputOuter{0};

//     int64_t hOutputInner{0};
//     int64_t hOutputTail{0};
//     int64_t hOutputOuter{0};

//     int64_t wOutputInner{0};
//     int64_t wOutputTail{0};
//     int64_t wOutputOuter{0};

//     // DoBlockTiling
//     int64_t normalCoreProcessNum{0};
//     int64_t tailCoreProcessNum{0};
//     int64_t usedCoreNum{0};
//     int64_t totalBaseBlockNum{0};

//     // DoBufferCalculate
//     int64_t outputBufferSize{0};
//     int64_t gradBufferSize{0};
//     int64_t totalBufferSize{0};
// };

// class AdaptiveAvgPool3DGradTilingBaseV35 : public TilingBaseClass {
// public:
//     explicit AdaptiveAvgPool3DGradTilingBaseV35(gert::TilingContext* context) : TilingBaseClass(context)
//     {}
//     ~AdaptiveAvgPool3DGradTilingBaseV35() override
//     {}

//     const std::string nodeName = "AdaptiveAvgPool3DGrad";
//     //71TilingData
//     AdaptiveAvgPool3DGradTilingDataV35* tilingData_ = context_->GetTilingData<AdaptiveAvgPool3DGradTilingDataV35>();
//     AdaptiveAvgPool3DGradInputInfo inputData;
//     int64_t coreNum_{0};
//     int64_t ubSize_{0};

//     bool CheckInputShape();
//     ge::graphStatus CheckInputDtype();
//     ge::graphStatus CheckAttrShape();
//     ge::graphStatus SetInputParams();
//     ge::graphStatus SetAttrParams();
//     void SetOtherInputParams();

// protected:
//     ge::graphStatus GetShapeAttrsInfo() override;
//     ge::graphStatus GetPlatformInfo() override;
//     bool IsCapable() override;
//     ge::graphStatus DoOpTiling() override;
//     ge::graphStatus DoLibApiTiling() override;
//     ge::graphStatus GetWorkspaceSize() override;
//     ge::graphStatus PostTiling() override;
//     uint64_t GetTilingKey() const override;
// };

// class AdaptiveAvgPool3DGradTilingSimt : public AdaptiveAvgPool3DGradTilingBaseV35 {
// public:
//     explicit AdaptiveAvgPool3DGradTilingSimt(gert::TilingContext* context)
//         : AdaptiveAvgPool3DGradTilingBaseV35(context)
//     {}
//     ~AdaptiveAvgPool3DGradTilingSimt() override
//     {}

// protected:
//     bool IsCapable() override;
//     ge::graphStatus DoOpTiling() override;
//     ge::graphStatus PostTiling() override;
//     uint64_t GetTilingKey() const override;
// };

// }  // namespace optiling

// #endif
