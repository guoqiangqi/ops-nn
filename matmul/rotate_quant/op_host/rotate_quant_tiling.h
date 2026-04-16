/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __OP_HOST_ROTATE_QUANT_TILING_H
#define __OP_HOST_ROTATE_QUANT_TILING_H

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "../op_kernel/rotate_quant_tiling_data.h"
#include "../../../common/inc/tiling_base/tiling_base.h"

namespace optiling {

struct RotateQuantCompileInfo {
    uint64_t aicNum{0UL};
    uint64_t aivNum{0UL};
    uint64_t ubSize{0UL};
    uint64_t l1Size{0UL};
    uint64_t l2Size{0UL};
    uint64_t l0CSize{0UL};
    uint64_t l0ASize{0UL};
    uint64_t l0BSize{0UL};
};

class RotateQuantTilingClass {
public:
    explicit RotateQuantTilingClass(gert::TilingContext* context) : tilingContext(context)
    {}

    ge::graphStatus RunTiling();

private:
    ge::graphStatus ParseInputAndAttr();
    ge::graphStatus CheckOpParams();
    ge::graphStatus CheckInputDtype();
    ge::graphStatus CheckOutputDtype();
    ge::graphStatus CheckOpShape();
    ge::graphStatus CheckInputShape();
    ge::graphStatus CheckOutputShape();
    ge::graphStatus CaclVecTilingData();
    void FillVecTilingData();
    ge::graphStatus DoMatmulTiling();
    void PrintTilingData();

    gert::TilingContext* tilingContext = nullptr;
    RotateQuantOpt::RotateQuantTilingData tilingData_;

    int32_t M_ = 0;
    int32_t N_ = 0;
    int32_t K_ = 0;

    uint32_t headCoreNum_ = 0;
    uint32_t rowPerHeadCore_ = 0;
    uint32_t rowPerVectorTailCore_ = 0;
    uint32_t rowPerVectorLastCore_ = 0;
    uint32_t rowPerCubeTailCore_ = 0;
    uint32_t rowPerCubeHeadCore_ = 0;
    uint32_t maxHandleRowsPerUb_ = 0;
    uint32_t ub_size_ = 0;
    uint32_t loopM_ = 0;
    uint32_t usedAicCoreNum_ = 0;
    uint32_t usedAivCoreNum_ = 0;
    uint32_t lastUbRows_ = 0;

    int64_t yDtype_ = ge::DataType::DT_INT8;
    int64_t xDtype_ = ge::DataType::DT_BF16;
    int32_t numBlocks_ = 0;
    int32_t stepLoop_ = 0;

    size_t workspaceSize_ = 0;
};

} // namespace optiling

#endif // __OP_HOST_ROTATE_QUANT_TILING_H
