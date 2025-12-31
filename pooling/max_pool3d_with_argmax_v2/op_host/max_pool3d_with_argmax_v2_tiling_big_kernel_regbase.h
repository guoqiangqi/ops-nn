/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool3d_with_argmax_v2_tiling_big_kernel_regbase.h
 * \brief big kernel imply for max_pool3d_with_argmax_v2
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL3D_WITH_AGRMAX_V2_TILING_BIG_KERNEL_REGBASE_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL3D_WITH_AGRMAX_V2_TILING_BIG_KERNEL_REGBASE_H_

#include "max_pool3d_with_argmax_v2_tiling_base.h"
#include "error_util.h"
#include "op_common/op_host/util/platform_util.h"

namespace optiling
{
using Ops::NN::Optiling::TilingBaseClass;

BEGIN_TILING_DATA_DEF(MaxPool3DWithArgmaxV2BigKernelRegbaseTilingData)
TILING_DATA_FIELD_DEF(int64_t, dInDim);
TILING_DATA_FIELD_DEF(int64_t, hInDim);
TILING_DATA_FIELD_DEF(int64_t, wInDim);
TILING_DATA_FIELD_DEF(int64_t, dOutDim);
TILING_DATA_FIELD_DEF(int64_t, hOutDim);
TILING_DATA_FIELD_DEF(int64_t, wOutDim);
TILING_DATA_FIELD_DEF(int64_t, kD);
TILING_DATA_FIELD_DEF(int64_t, kW);
TILING_DATA_FIELD_DEF(int64_t, kH);
TILING_DATA_FIELD_DEF(int64_t, sD);
TILING_DATA_FIELD_DEF(int64_t, sW);
TILING_DATA_FIELD_DEF(int64_t, sH);
TILING_DATA_FIELD_DEF(int64_t, pD);
TILING_DATA_FIELD_DEF(int64_t, pW);
TILING_DATA_FIELD_DEF(int64_t, pH);
TILING_DATA_FIELD_DEF(int64_t, dD);
TILING_DATA_FIELD_DEF(int64_t, dW);
TILING_DATA_FIELD_DEF(int64_t, dH);
TILING_DATA_FIELD_DEF(int64_t, blockFactor);
TILING_DATA_FIELD_DEF(int64_t, blockTail);
TILING_DATA_FIELD_DEF(int64_t, totalIdx);
TILING_DATA_FIELD_DEF(int64_t, coreNums);
TILING_DATA_FIELD_DEF(int64_t, maxCount);
TILING_DATA_FIELD_DEF(int64_t, isSigOut);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MaxPool3DWithArgmaxV2_611110, MaxPool3DWithArgmaxV2BigKernelRegbaseTilingData);

struct BigKernelInputInfo {
    uint64_t batches;
    std::array<uint64_t, DHW_DIMS> inputShape;
    std::array<uint64_t, DHW_DIMS> outShape;
    std::array<uint64_t, DHW_DIMS> kernelSize;
    std::array<uint64_t, DHW_DIMS> stride;
    std::array<uint64_t, DHW_DIMS> pad;
    std::array<uint64_t, DHW_DIMS> dilation;
    bool ceilMode;
    ge::DataType indexDtype;
    ge::Format inputFormat;
    uint64_t nInput;
    uint64_t cInput;
};

class MaxPool3DWithArgmaxV2BigKernelRegbaseTiling : public MaxPool3DWithArgmaxV2BaseTiling {
public:
    explicit MaxPool3DWithArgmaxV2BigKernelRegbaseTiling(gert::TilingContext* context) : MaxPool3DWithArgmaxV2BaseTiling(context)
    {
    }
    ~MaxPool3DWithArgmaxV2BigKernelRegbaseTiling() override
    {
    }

private:
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    
    void DoUBTiling();
    void SetTilingData();
    uint64_t GetTilingKey() const;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    void DumpTilingInfo() override;

    MaxPool3DWithArgmaxV2BigKernelRegbaseTilingData tiling;
    int64_t totalIdx_{0};
    int64_t blockFactor_{0};
    int64_t blockTail_{0};
    int64_t maxCount_{0};
    int64_t isSigOut_{0};
    int64_t coreNums_{0};

public:
    BigKernelInputInfo inputData;
    ge::DataType dtype = ge::DataType::DT_FLOAT;
    uint32_t coreNum = 1;
    uint32_t ubSize = 0;
};

}
#endif  // CANN_MAX_POOL_3D_WITH_ARGMAX_V2_TILING_BIG_KERNEL_REGBASE