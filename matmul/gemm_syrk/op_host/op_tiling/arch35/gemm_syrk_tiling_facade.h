/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file gemm_syrk_tiling_facade.h
 * \brief GemmSyrk tiling facade, inherits BatchMatMulV3Tiling (arch35).
 *
 * GemmSyrk has a single matrix input a of shape [..., m, k] and the in-place
 * c of shape [..., m, m]. The facade maps them onto the matmul arg model with
 * n == m and B == A (the kernel reuses a's address as the transposed B).
 */
#pragma once

#include "matmul/batch_mat_mul_v3/op_host/op_tiling/arch35/batch_matmul_v3_tiling_advanced.h"

namespace optiling {
namespace gemm_syrk {
using namespace batch_matmul_v3_advanced;

class GemmSyrkTiling : public BatchMatMulV3Tiling {
public:
    explicit GemmSyrkTiling(gert::TilingContext* context) : BatchMatMulV3Tiling(context) {};

    ~GemmSyrkTiling() override = default;

protected:
    ge::graphStatus ValidateInputsNotNull() override;
    ge::graphStatus DetectOptionalInputs() override;
    void ExtractFormat() override;
    void ExtractDtype() override;
    ge::graphStatus ExtractTranspose() override;
    ge::graphStatus ExtractMKN() override;
    ge::graphStatus ValidateFormat() override;
    ge::graphStatus ValidateShape() override;
    ge::graphStatus ValidateBias() override;
    ge::graphStatus ValidateDtype() override;
    ge::graphStatus ValidateOpSpecific() override;
    ge::graphStatus ExtractMatrixBatchInfo() override;
    ge::graphStatus ValidateMatrixBatchInfo() override;
    ge::graphStatus ExtractOptionalBatchInfo() override;
    ge::graphStatus ValidateOptionalBatchInfo() override;
    const char* GetRegistryOpType() const override;
    std::vector<int32_t> GetRegistryPriorities(NpuArch npuArch) const override;
    std::vector<std::vector<ge::DataType>> GetDtypeSupportList() const override;
};
} // namespace gemm_syrk
} // namespace optiling
