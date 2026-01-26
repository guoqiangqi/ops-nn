/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file mish_grad_tiling.h
 * \brief
 */
#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_MISHGRAD_TILING_ARCH35_H
#define OPS_BUILD_IN_OP_TILING_RUNTIME_MISHGRAD_TILING_ARCH35_H

#include "register/tilingdata_base.h"
#include "tiling_base/tiling_base.h"
#include "atvoss/elewise/elewise_tiling.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(MishGradTilingData)
TILING_DATA_FIELD_DEF_STRUCT(MishGradTilingData, baseTiling);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MishGrad, MishGradTilingData)

class MishGradTiling
{
public:
    explicit MishGradTiling(gert::TilingContext* context) : tilingContext(context) {};
    ge::graphStatus RunTiling();
    MishGradTilingData tiling;

protected:
    ge::graphStatus CalcOutputDtype();
    ge::graphStatus CalcInputDtype();
    ge::graphStatus CheckShape();
    ge::graphStatus SetTilingData();

private:
    gert::TilingContext* tilingContext;
    ge::DataType outputDtype;
    ge::DataType inputDtype;
    ge::DataType inputDtype1;
    ge::DataType inputDtype2;
    bool unfullCompute = true;
    uint64_t dType = 0;
};
}  // namespace optiling
#endif  // OPS_BUILD_IN_OP_TILING_RUNTIME_MISHGRAD_TILING_H