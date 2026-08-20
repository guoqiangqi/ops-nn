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
 * \file pool_3d_ncdhw_ksize_stride_tiling.h
 * \brief ksize==stride(无重叠精确切块)NCDHW 池化的专有模板 tiling。
 *
 * 仅在窗口刚好不重叠切分输入(stride==kernel, 无 pad, dilation==1)时启用:
 * 每个输出窗的输入区间互不重叠, 可按"整行连续搬运 + 向量窗和 + 逐行整块写回"特化。
 * 复用 Pool3DNcdhwBigKernelTilingData 结构, 独立 TilingKey 511120。
 */

#ifndef POOL_3D_NCDHW_KSIZE_STRIDE_TILING_H_
#define POOL_3D_NCDHW_KSIZE_STRIDE_TILING_H_

#include "pool_3d_ncdhw_big_kernel_tiling.h"

namespace optiling {

REGISTER_TILING_DATA_CLASS(AvgPool3D_511120, Pool3DNcdhwBigKernelTilingData);

class AvgPool3DNcdhwKsizeStrideTiling : public AvgPool3DNcdhwBigKernelTiling {
public:
    explicit AvgPool3DNcdhwKsizeStrideTiling(gert::TilingContext* context)
        : AvgPool3DNcdhwBigKernelTiling(context)
    {
    }
    ~AvgPool3DNcdhwKsizeStrideTiling() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;

private:
    static constexpr uint64_t POOL_3D_TILING_KEY_KSIZE_STRIDE_NCDHW = 511120;
};

} // namespace optiling

#endif // POOL_3D_NCDHW_KSIZE_STRIDE_TILING_H_