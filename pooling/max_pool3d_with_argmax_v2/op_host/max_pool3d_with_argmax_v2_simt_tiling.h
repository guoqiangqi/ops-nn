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
 * \file max_pool3d_with_argmax_v2_simt_tiling.h
 * \brief simt imply for max_pool3d_with_argmax
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL3D_WITH_ARGMAX_V2_SIMT_TILING_H
#define AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL3D_WITH_ARGMAX_V2_SIMT_TILING_H

#include "max_pool3d_with_argmax_v2_tiling_base_arch35.h"
#include "../op_kernel/arch35/max_pool3d_with_argmax_v2_tiling_struct.h"

namespace optiling
{
constexpr int64_t SIMT_MAX_INT32 = 2147483647;
constexpr uint64_t SIMT_NCDHW_TILING_KEY_INT32_T256 = 600001;
constexpr uint64_t SIMT_NDHWC_TILING_KEY_INT32_T256 = 600002;
constexpr uint64_t SIMT_NCDHW_TILING_KEY_INT64_T256 = 600011;
constexpr uint64_t SIMT_NDHWC_TILING_KEY_INT64_T256 = 600012;
constexpr uint64_t SIMT_NCDHW_TILING_KEY_INT32_T512 = 600101;
constexpr uint64_t SIMT_NDHWC_TILING_KEY_INT32_T512 = 600102;
constexpr int64_t SIMT_MAX_THREAD_NUM = 512;
constexpr int64_t SIMT_DEFAULT_THREAD_NUM = 256;
constexpr int64_t SIMT_KERNEL_SIZE_THRESHOLD = 64;
constexpr uint64_t SIMT_H_LOCATION = 1;
constexpr uint64_t SIMT_W_LOCATION = 2;
constexpr uint64_t SIMT_DATA_TYPE_NUM = 2;
constexpr uint64_t SIMT_ONE_TEMPLATE_NUM = 4;
constexpr uint64_t SIMT_TWO_TEMPLATE_NUM = 8;
constexpr size_t SIMT_SYS_WORKSPACE_SIZE = 16 * 1024 * 1024;

struct InputSIMTInfo {
    array<uint64_t, MP3D_NCDHW_DIMS> inputShape;
    array<uint64_t, MP3D_NCDHW_DIMS> outShape;
    array<uint64_t, DHW_DIMS> kernelSize;
    array<uint64_t, DHW_DIMS> stride;
    array<uint64_t, DHW_DIMS> pad;
    array<uint64_t, DHW_DIMS> dilation;
    bool ceilMode;
    std::string data_format;
};

class MaxPool3DWithArgmaxV2TilingSIMT : public MaxPool3DWithArgmaxV2Arch35BaseTiling
{
public:
    explicit MaxPool3DWithArgmaxV2TilingSIMT(gert::TilingContext* context) : MaxPool3DWithArgmaxV2Arch35BaseTiling(context)
    {
    }

    ~MaxPool3DWithArgmaxV2TilingSIMT() override
    {
    }

protected:
    bool IsCapable() override;
    // Override GetShapeAttrsInfo because SIMT supports both NCDHW and NDHWC formats
    ge::graphStatus GetShapeAttrsInfo() override;
    // 计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 计算TilingKey
    uint64_t GetTilingKey() const override;
    // 分配workspace
    ge::graphStatus GetWorkspaceSize() override;
    // 保存Tiling数据
    ge::graphStatus PostTiling() override;
    // tiling信息打屏
    void DumpTilingInfo() override;

private:
    uint64_t GenerateTilingKey(uint64_t innerKey);
    MaxPool3DWithArgmaxV2Tiling::MaxPool3DWithArgmaxV2SimtTilingData* tilingData_ =
        context_->GetTilingData<MaxPool3DWithArgmaxV2Tiling::MaxPool3DWithArgmaxV2SimtTilingData>();
    InputSIMTInfo inputData;
    int nDimPos = 0;
    int cDimPos = 1;
    int dDimPos = 2;
    int hDimPos = 3;
    int wDimPos = 4;
    int64_t outputDataCount = 0;
    bool isThreadNum512 = false;
};

}  // namespace optiling
#endif  // MAX_POOL3D_WITH_ARGMAX_V2_SIMT_TILING_H