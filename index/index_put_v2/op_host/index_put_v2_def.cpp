/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file index_put_v2.cpp
 * \brief IndexPutV2 ophost
 */
#include "register/op_def_registry.h"
#include "graph/ge_local_context.h"
#include "common/ge_common/ge_types.h"
namespace {
static const std::vector<ge::Format> format = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                               ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                               ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                               ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

static const std::vector<ge::DataType> valueType = {
    ge::DT_INT64, ge::DT_INT32, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT8, ge::DT_UINT8, ge::DT_BOOL,
    ge::DT_INT64, ge::DT_INT32, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT8, ge::DT_UINT8, ge::DT_BOOL};

static const std::vector<ge::DataType> constType = {
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64};

static const std::vector<ge::DataType> indicesType = {
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32};
}
namespace ops {

static ge::graphStatus CheckSupport(const ge::Operator& op, ge::AscendString& result) {
  std::string deterministic_str = "";
  std::string resultJsonStr;
  ge::graphStatus status = ge::GetThreadLocalContext().GetOption(ge::DETERMINISTIC, deterministic_str);
  if (status == ge::GRAPH_SUCCESS) {
    if (deterministic_str == "1") {
        resultJsonStr = R"({"isSupported": "False", "dynamicCompileStatic": "True", "reason": "Aicore not support Deterministr"})";
        result = ge::AscendString(resultJsonStr.c_str());
        return ge::GRAPH_FAILED;
    } else {
        resultJsonStr = R"({"isSupported": "True", "dynamicCompileStatic": "True", "reason": "No Deterministr"})";
        result = ge::AscendString(resultJsonStr.c_str()); 
        return ge::GRAPH_SUCCESS;       
    }
  }
    resultJsonStr = R"({"isSupported": "True", "dynamicCompileStatic": "True", "reason": "No Deterministr"})";
    result = ge::AscendString(resultJsonStr.c_str()); 
    return ge::GRAPH_SUCCESS;
}
class IndexPutV2 : public OpDef {
public:
    explicit IndexPutV2(const char *name) : OpDef(name) {
        this->Input("x").ParamType(REQUIRED).DataType(valueType).Format(format).UnknownShapeFormat(format);
        this->Input("value").ParamType(REQUIRED).DataType(valueType).Format(format).UnknownShapeFormat(format);
        this->Input("indexed_sizes")
            .ParamType(REQUIRED)
            .ValueDepend(OPTIONAL)
            .DataType(constType)
            .Format(format)
            .UnknownShapeFormat(format);
        this->Input("indexed_strides")
            .ParamType(REQUIRED)
            .DataType(constType)
            .Format(format)
            .UnknownShapeFormat(format);
        this->Input("indices").ParamType(DYNAMIC).DataType(indicesType).Format(format).UnknownShapeFormat(format);
        this->Output("x").ParamType(REQUIRED).DataType(valueType).Format(format).UnknownShapeFormat(format);

        this->Attr("accumulate").AttrType(OPTIONAL).Bool(false);
        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(true)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "index_put_v2_apt");
        this->AICore().AddConfig("ascend950", aicore_config);
    }
};

OP_ADD(IndexPutV2);
// 手动注册opDef.AICore()里设置的CheckSupport函数
// 需要当前目录下的CMakeLists.txt将本_def.cpp加入${OPHOST_NAME}_tiling_obj编译目标内
static int UNIQUE_CONSECUTIVE_REGISTERED = [](const char* name) {
    UniqueConsecutive opDef(name);
    optiling::OpCheckFuncHelper(FUNC_CHECK_SUPPORTED, name, opDef.AICore().GetCheckSupport());
    return 0;
}("IndexPutV2");
} // namespace ops