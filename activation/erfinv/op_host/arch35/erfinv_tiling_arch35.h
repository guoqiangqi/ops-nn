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
 * \file erfinv_regbase_optiling.h
 * \brief
 */
#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_ERFINV_REGBASE_OPTILING_H
#define OPS_BUILD_IN_OP_TILING_RUNTIME_ERFINV_REGBASE_OPTILING_H

#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"

namespace optiling {
using namespace Ops::Base;

// BEGIN_TILING_DATA_DEF(ErfinvTilingData)
// TILING_DATA_FIELD_DEF_STRUCT(EleBaseTilingData, baseTiling);
// END_TILING_DATA_DEF;

// REGISTER_TILING_DATA_CLASS(Erfinv, ErfinvTilingData)

class ErfinvTiling {
public:
    explicit ErfinvTiling(gert::TilingContext* context) : tilingContext(context){};
    ge::graphStatus RunTiling();

protected:
    ge::graphStatus CalcOutputDtype();
    ge::graphStatus CalcInputDtype();
    ge::graphStatus CheckShape();
    ge::graphStatus SetTilingData();

private:
    EleBaseTilingDataV2* tiling;
    gert::TilingContext* tilingContext;
    ge::DataType outputDtype;
    ge::DataType inputDtype;
    uint64_t dType = 0;
};
} // namespace optiling
#endif // OPS_BUILD_IN_OP_TILING_RUNTIME_ERFINV_REGBASE_OPTILING_H