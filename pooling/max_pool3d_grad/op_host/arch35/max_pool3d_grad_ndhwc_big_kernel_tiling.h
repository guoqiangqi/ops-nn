/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool3d_grad_ndhwc_big_kernel_tiling.h
 * \brief NDHWC vector big-kernel tiling template for MaxPool3DGrad.
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_TILING_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_TILING_H_

#include "max_pool3d_grad_tiling.h"

namespace optiling {

class MaxPool3DGradNDHWCBigKernelTiling : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit MaxPool3DGradNDHWCBigKernelTiling(gert::TilingContext* context) : TilingBaseClass(context) {}
    ~MaxPool3DGradNDHWCBigKernelTiling() override {}

protected:
    bool IsCapable() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    void DumpTilingInfo() override;

private:
    MaxPool3DGradNDHWCBigKernelTilingData* tilingData_ = context_
                                                             ->GetTilingData<MaxPool3DGradNDHWCBigKernelTilingData>();
    InputSIMTInfo inputData;
    int64_t outShapeSize = 0;
    int64_t gradsCount_ = 0;
    int64_t coreNum = 0;
    int64_t ubSize = 0;
    int64_t wFactor_ = 1;
    int64_t hFactor_ = 1;
    int64_t onceArgmaxCnt_ = 1;
    ge::DataType dtype = ge::DataType::DT_FLOAT;
};
} // namespace optiling

#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_TILING_H_
