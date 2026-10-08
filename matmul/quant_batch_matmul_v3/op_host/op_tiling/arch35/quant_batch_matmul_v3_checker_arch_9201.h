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
 * \file quant_batch_matmul_v3_checker_arch_9201.h
 * \brief MX-only input checker for QuantBatchMatmulV3 on Ascend960 DAV_9201/DAV_9202.
 */
#pragma once

#include <cstdint>
#include <vector>

#include "quant_batch_matmul_v3_checker_base.h"

namespace optiling {

// Input checker used by the Ascend960 MX routes (ASWT on DAV_9201/DAV_9202 and StreamK on DAV_9201).
// Scope is intentionally limited to MXFP8/MXFP4 + FLOAT8_E8M0 per-group inputs; the MX-only gate is
// enforced in CheckDtype(). INT8, HIFLOAT8, 4-bit float and per-block inputs are not validated here -
// those routes are not delivered for Ascend960 and keep using the existing per-arch checkers elsewhere.
class QuantBatchMatmulV3CheckerArch9201 : public QuantBatchMatmulV3CheckerBase {
public:
    QuantBatchMatmulV3CheckerArch9201(gert::TilingContext* context, const QuantBatchMatmulInfo& inputParams)
        : QuantBatchMatmulV3CheckerBase(context, inputParams)
    {}

    ~QuantBatchMatmulV3CheckerArch9201() override = default;

    bool CheckDtype() const override;
    bool CheckShape(const std::vector<gert::Shape*>& mandtoryShape, const gert::StorageShape* biasShape,
                    const gert::StorageShape* pertokenShape, const std::vector<int64_t>& dimValueOfMKN) const override;

protected:
    bool CheckABDtypes() const;
    bool CheckScaleDtypeWithPertoken() const;
    bool CheckScalesDtype() const;
    bool CheckBiasDtype() const;
    bool CheckOutputDtype() const;
    bool CheckDtypesInRange() const;
    bool CheckDtype4WeightNz() const;
    bool CheckWeightNzAbDtypes() const;
    bool CheckWeightNzDtype4Fp4() const;
    bool CheckWeightNzDtype4Fp8E4M3() const;
    bool MxPertokenScaleShapeCheck(const gert::StorageShape* pertokenShape) const;
    bool MxScaleShapeCheck(const gert::Shape& scaleShape) const;
    bool CheckInputValidInMxPerGroupMode(const gert::Shape& scaleShape, const gert::StorageShape* pertokenShape,
                                         const gert::Shape& x1Shape, const gert::Shape& x2Shape,
                                         const std::vector<int64_t>& dimValueOfMKN) const;
    bool CheckBatchValidInMxPerGroupMode(const gert::Shape& scaleShape, const gert::Shape& pertoken,
                                         const gert::Shape& x1Shape, const gert::Shape& x2Shape) const;
    bool CheckShapeInRangeForOptionalInputs(const gert::Shape& scaleShape, const gert::StorageShape* biasShape,
                                            const gert::StorageShape* pertokenShape,
                                            const gert::StorageShape* offsetShape, size_t outDimNum) const;
    bool CheckDimValue(const gert::Shape& scaleShape, const gert::StorageShape* biasShape,
                       const gert::StorageShape* pertokenShape, const gert::StorageShape* offsetShape,
                       const std::vector<int64_t>& dimValueOfMKN) const;
    bool CheckShapeInBoundary(const gert::Shape& shape, uint32_t shapeIdx) const;
    bool BiasShapeCheck(const gert::Shape& biasShape, const gert::Shape& scaleShape,
                        const gert::StorageShape* pertokenShape) const;
    bool ExtraInputCheck() const;
    bool PerTokenDimValueCheck(const gert::Shape& scaleShape, const gert::StorageShape* pertokenShape) const;
    bool LogicXOR(bool cond1, bool cond2) const;
};
} // namespace optiling
