/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file non_zero_def.cpp
 * \brief
 */
#include "register/op_def_registry.h"

namespace ops {
static const std::vector<ge::DataType> inputDataType = {
    ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,  ge::DT_BOOL,    ge::DT_INT8,  ge::DT_UINT8, ge::DT_INT16, ge::DT_UINT16,
    ge::DT_INT32, ge::DT_UINT32,  ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,  ge::DT_BOOL,  ge::DT_INT8,  ge::DT_UINT8,
    ge::DT_INT16, ge::DT_UINT16,  ge::DT_INT32, ge::DT_UINT32,  ge::DT_INT64, ge::DT_INT64};

static const std::vector<ge::DataType> outPutDataType = {
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT32, ge::DT_INT64};

static const std::vector<ge::Format> NonZeroFormat = {
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

class NonZero : public OpDef {
public:
    explicit NonZero(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(inputDataType)
            .Format(NonZeroFormat)
            .UnknownShapeFormat(NonZeroFormat);
        this->Output("y")
            .OutputShapeDependOnCompute()
            .ParamType(REQUIRED)
            .DataType(outPutDataType)
            .Format(NonZeroFormat)
            .UnknownShapeFormat(NonZeroFormat);
        this->Attr("transpose").AttrType(OPTIONAL).Bool(false);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("opFile.value", "non_zero_apt");
        this->AICore().AddConfig("ascend950", aicoreConfig);
        this->AICore().AddConfig("ascend960dt", aicoreConfig);
        this->AICore().AddConfig("ascend960pr", aicoreConfig);
        this->AICore().AddConfig("ascend350", aicoreConfig);
        // dav-516r2 (Ascend5162A)：AICore 不支持 INT64 计算（07-dtype-pruning），
        // 剔除 x 的 DT_INT64 组合（末尾 2 项）；y 的 INT64 坐标输出仅为写出（类比 arg_max indices）保留
        OpAICoreConfig config5162a = Get5162aCoreConfig();
        this->AICore().AddConfig("ascend5162a", config5162a);

        OpAICoreConfig aicoreConfigArch22;
        aicoreConfigArch22.Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BOOL, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_INT8, ge::DT_UINT8, ge::DT_BOOL,
                       ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_INT8, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND});
        aicoreConfigArch22.Output("y")
            .OutputShapeDependOnCompute()
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT64,
                       ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND});
        aicoreConfigArch22.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("opFile.value", "non_zero");
        this->AICore().AddConfig("ascend910b", aicoreConfigArch22);
        this->AICore().AddConfig("ascend910_93", aicoreConfigArch22);
    }

private:
    // dav-516r2 (Ascend5162A)：x 剔除 DT_INT64 组合（inputDataType 末尾 2 项），
    // y 同步删对应 2 项保持组合等长；y 中段 INT64 坐标输出仅为写出无算术，保留
    static std::vector<ge::DataType> GetInputDtype5162a()
    {
        std::vector<ge::DataType> dtypes = inputDataType;
        dtypes.resize(dtypes.size() - 2); // 去掉末尾 DT_INT64, DT_INT64
        return dtypes;
    }

    static std::vector<ge::DataType> GetOutputDtype5162a()
    {
        std::vector<ge::DataType> dtypes = outPutDataType;
        dtypes.resize(dtypes.size() - 2); // 去掉末尾 DT_INT64, DT_INT64
        return dtypes;
    }

    OpAICoreConfig Get5162aCoreConfig() const
    {
        OpAICoreConfig config5162a;
        config5162a.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("opFile.value", "non_zero_apt");
        std::vector<ge::DataType> inputDtypes = GetInputDtype5162a();
        std::vector<ge::DataType> outputDtypes = GetOutputDtype5162a();
        std::vector<ge::Format> fmts(inputDtypes.size(), ge::FORMAT_ND);
        config5162a.Input("x").ParamType(REQUIRED).DataType(inputDtypes).Format(fmts).UnknownShapeFormat(fmts);
        config5162a.Output("y")
            .OutputShapeDependOnCompute()
            .ParamType(REQUIRED)
            .DataType(outputDtypes)
            .Format(fmts)
            .UnknownShapeFormat(fmts);
        return config5162a;
    }
};

OP_ADD(NonZero);
} // namespace ops
