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
 * \file scatter_update.cpp
 * \brief scatter_update
 */
#include "register/op_def_registry.h"

namespace ops {
static const std::vector<ge::DataType> SUPPORT_DTYPE = {
    ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_INT32, ge::DT_INT64, ge::DT_UINT8, ge::DT_INT8, ge::DT_UINT32, ge::DT_UINT64,
    ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E8M0,
    ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_INT32, ge::DT_INT64, ge::DT_UINT8, ge::DT_INT8, ge::DT_UINT32, ge::DT_UINT64,
    ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E8M0
};
static const std::vector<ge::DataType> INDICES_SUPPORT_DTYPE = {
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64
};
static const std::vector<ge::Format> SUPPORT_FORMAT = {
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND
};
class ScatterUpdate : public OpDef {
public:
    explicit ScatterUpdate(const char* name) : OpDef(name) {
        this->Input("var")
            .ParamType(REQUIRED)
            .AutoContiguous()
            .DataType(SUPPORT_DTYPE)
            .Format(SUPPORT_FORMAT)
            .UnknownShapeFormat(SUPPORT_FORMAT);
        this->Input("indices")
            .ParamType(REQUIRED)
            .AutoContiguous()
            .DataType(INDICES_SUPPORT_DTYPE)
            .Format(SUPPORT_FORMAT)
            .UnknownShapeFormat(SUPPORT_FORMAT);
        this->Input("updates")
            .ParamType(REQUIRED)
            .AutoContiguous()
            .DataType(SUPPORT_DTYPE)
            .Format(SUPPORT_FORMAT)
            .UnknownShapeFormat(SUPPORT_FORMAT);
        this->Output("var")
            .ParamType(REQUIRED)
            .DataType(SUPPORT_DTYPE)
            .Format(SUPPORT_FORMAT)
            .UnknownShapeFormat(SUPPORT_FORMAT);
        this->Attr("use_locking").AttrType(OPTIONAL).Bool(false);
        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "scatter_update_apt");
        this->AICore().AddConfig("ascend950", aicore_config);
    }
};

OP_ADD(ScatterUpdate);
}