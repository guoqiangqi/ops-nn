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

#include "matmul/gemm_symm/op_kernel/arch35/gemm_symm_tiling_key.h"

namespace optiling {
namespace gemm_symm {

class GemmSymmTilingKey {
public:
    GemmSymmTilingKey& SetTransA(bool trans)
    {
        transA_ = trans ? GEMM_SYMM_TRANS_TRUE : GEMM_SYMM_TRANS_FALSE;
        return *this;
    }

    GemmSymmTilingKey& SetTransB(bool trans)
    {
        transB_ = trans ? GEMM_SYMM_TRANS_TRUE : GEMM_SYMM_TRANS_FALSE;
        return *this;
    }

    GemmSymmTilingKey& SetHighPrec(bool highPrec)
    {
        highPrec_ = highPrec ? GEMM_SYMM_HIGH_PREC_TRUE : GEMM_SYMM_HIGH_PREC_FALSE;
        return *this;
    }

    uint64_t GetTilingKey() const { return GET_TPL_TILING_KEY(transA_, transB_, highPrec_); }

private:
    uint64_t transA_{GEMM_SYMM_TRANS_FALSE};
    uint64_t transB_{GEMM_SYMM_TRANS_FALSE};
    uint64_t highPrec_{GEMM_SYMM_HIGH_PREC_FALSE};
};

} // namespace gemm_symm
} // namespace optiling
