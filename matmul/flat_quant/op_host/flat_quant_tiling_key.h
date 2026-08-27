/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FLAT_QUANT_TILING_KEY_BUILDER_H
#define FLAT_QUANT_TILING_KEY_BUILDER_H

#include "../op_kernel/flat_quant_tiling_key_public.h"

namespace optiling {

class FlatQuantTilingKey {
public:
    FlatQuantTilingKey& SetVersion(FlatQuantVersion version)
    {
        version_ = version;
        return *this;
    }

    FlatQuantTilingKey& SetKernelType(FlatQuantKernelType kernelType)
    {
        kernelType_ = kernelType;
        return *this;
    }

    FlatQuantTilingKey& SetOutDtype(FlatQuantOutDtype outDtype)
    {
        outDtype_ = outDtype;
        return *this;
    }

    FlatQuantTilingKey& SetShapeMode(FlatQuantShapeMode shapeMode)
    {
        shapeMode_ = shapeMode;
        return *this;
    }

    uint64_t GetTilingKey() const;

private:
    FlatQuantVersion version_ = FlatQuantVersion::ARCH22;
    FlatQuantKernelType kernelType_ = FlatQuantKernelType::BASIC;
    FlatQuantOutDtype outDtype_ = FlatQuantOutDtype::INT4;
    FlatQuantShapeMode shapeMode_ = FlatQuantShapeMode::DEFAULT;
};

} // namespace optiling

#endif // FLAT_QUANT_TILING_KEY_BUILDER_H
