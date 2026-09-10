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
 * \file conv2d_v2_5162_def.cpp
 * \brief
 */

#include <cstring>
#include "register/op_config_registry.h"

namespace ops {
static const std::vector<ge::DataType> conv2dv2FmapDataTypeListForArch5162 = {
    ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16};
static const std::vector<ge::DataType> conv2dv2WeightDataTypeListForArch5162 = {
    ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16};
static const std::vector<ge::DataType> conv2dv2BiasDataTypeListForArch5162 = {
    ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16};
static const std::vector<ge::DataType> conv2dv2OffsetWDataTypeListForArch5162 = {
    ge::DT_INT8, ge::DT_INT8, ge::DT_INT8};
static const std::vector<ge::DataType> conv2dv2OutputDataTypeListForArch5162 = {
    ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16};
static const std::vector<ge::Format> conv2dV2FmapFormatListForArch5162 = {
    ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_NCHW};
static const std::vector<ge::Format> conv2dV2WeightFormatListForArch5162 = {
    ge::FORMAT_FRACTAL_Z, ge::FORMAT_FRACTAL_Z, ge::FORMAT_NCHW};
static const std::vector<ge::Format> conv2dV2BiasFormatListForArch5162 = {
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
static const std::vector<ge::Format> conv2dV2OffsetWFormatListForArch5162 = {
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
static const std::vector<ge::Format> conv2dV2OutputFormatListForArch5162 = {
    ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_NCHW};

REGISTER_OP_AICORE_CONFIG(Conv2DV2, ascend5162a, [](){
    OpAICoreConfig aicoreConfig("ascend5162a");
    aicoreConfig.Input("x")
        .ParamType(REQUIRED)
        .DataType(conv2dv2FmapDataTypeListForArch5162)
        .Format(conv2dV2FmapFormatListForArch5162)
        .UnknownShapeFormat(conv2dV2FmapFormatListForArch5162);
    aicoreConfig.Input("filter")
        .ParamType(REQUIRED)
        .DataType(conv2dv2WeightDataTypeListForArch5162)
        .Format(conv2dV2WeightFormatListForArch5162)
        .UnknownShapeFormat(conv2dV2WeightFormatListForArch5162);
    aicoreConfig.Input("bias")
        .ParamType(OPTIONAL)
        .DataType(conv2dv2BiasDataTypeListForArch5162)
        .Format(conv2dV2BiasFormatListForArch5162)
        .UnknownShapeFormat(conv2dV2BiasFormatListForArch5162);
    aicoreConfig.Input("offset_w")
        .ParamType(OPTIONAL)
        .DataType(conv2dv2OffsetWDataTypeListForArch5162)
        .Format(conv2dV2OffsetWFormatListForArch5162)
        .UnknownShapeFormat(conv2dV2OffsetWFormatListForArch5162);
    aicoreConfig.Output("y")
        .ParamType(REQUIRED)
        .DataType(conv2dv2OutputDataTypeListForArch5162)
        .Format(conv2dV2OutputFormatListForArch5162)
        .UnknownShapeFormat(conv2dV2OutputFormatListForArch5162);
    aicoreConfig.DynamicCompileStaticFlag(true)
                .DynamicFormatFlag(true)
                .DynamicRankSupportFlag(true)
                .DynamicShapeSupportFlag(true)
                .NeedCheckSupportFlag(false)
                .PrecisionReduceFlag(true)
                .ExtendCfgInfo("opFile.value", "conv2d_v2")
                .ExtendCfgInfo("kernelSrc.value", "conv2d_v2_5162")
                .ExtendCfgInfo("opInterface.value", "conv2dv2")
                .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
                .ExtendCfgInfo("jitCompile.flag", "false");
    return aicoreConfig;
});
}