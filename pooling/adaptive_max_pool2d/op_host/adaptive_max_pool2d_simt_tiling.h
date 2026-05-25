/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_max_pool2d_simt_tiling.h
 * \brief simt imply for adaptive_max_pool2d
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_ADAPTIVE_MAX_POOL2D_SIMT_TILING_H
#define AIR_CXX_RUNTIME_V2_OP_IMPL_ADAPTIVE_MAX_POOL2D_SIMT_TILING_H

#include "adaptive_max_pool2d_tiling_base.h"
#include "../op_kernel/arch35/adaptive_max_pool2d_tiling_data_simt.h"

namespace optiling
{
constexpr int64_t MAX_THREAD_NUM = 256;

class AdaMaxPool2dTilingSIMT : public AdaMaxPool2dBaseTiling
{
public:
    explicit AdaMaxPool2dTilingSIMT(gert::TilingContext* context) : AdaMaxPool2dBaseTiling(context)
    {
    }

    ~AdaMaxPool2dTilingSIMT() override
    {
    }

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    void DumpTilingInfo() override;

private:
    AdaptiveMaxPool2dTilingDataSimt tilingData_;
};

}  // namespace optiling
#endif  // AIR_CXX_RUNTIME_V2_OP_IMPL_ADAPTIVE_MAX_POOL2D_SIMT_TILING_H