/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file extend_conv2d_modena_def.cpp
 * \brief
 */

#include <cstdint>
#include "register/op_config_registry.h"

namespace ops {
static const std::vector<ge::DataType> extendConv2dFmpDataTypeListFor5162 = {
    ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8, ge::DT_FLOAT16};

static const std::vector<ge::DataType> extendConv2dWeightDataTypeListFor5162 = {
    ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8, ge::DT_FLOAT16};

static const std::vector<ge::DataType> extendConv2dBiasDataTypeListFor5162 = {
    ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT16};

static const std::vector<ge::DataType> extendConv2dOffsetWDataTypeListFor5162 = {
    ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8};

static const std::vector<ge::DataType> extendConv2dScaleAttrDataTypeListFor5162 = {
    ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64};

static const std::vector<ge::DataType> extendConv2dReluWeightDataTypeListFor5162 = {
    ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};

static const std::vector<ge::DataType> extendConv2dClipValue0DataTypeListFor5162 = {
    ge::DT_FLOAT16, ge::DT_INT8, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_FLOAT16};

static const std::vector<ge::DataType> extendConv2dClipValue1DataTypeListFor5162 = {
    ge::DT_FLOAT16, ge::DT_INT8, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_FLOAT16};

static const std::vector<ge::DataType> extendConv2dOutput0DataTypeListFor5162 = {
    ge::DT_FLOAT16, ge::DT_INT8, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_FLOAT16};

static const std::vector<ge::DataType> extendConv2dOutput1DataTypeListFor5162 = {
    ge::DT_FLOAT16, ge::DT_INT8, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_FLOAT16};

static const std::vector<ge::Format> extendConv2dFmapAndOutputFormatListFor5162 = {
    ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW};

static const std::vector<ge::Format> extendConv2dWeightFormatListFor5162 = {
    ge::FORMAT_FRACTAL_Z, ge::FORMAT_FRACTAL_Z, ge::FORMAT_FRACTAL_Z, ge::FORMAT_FRACTAL_Z, ge::FORMAT_NCHW};

static const std::vector<ge::Format> extendConv2dNDFormatListFor5162 = {
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

REGISTER_OP_AICORE_CONFIG(ExtendConv2D, ascend5162a, []() {
    OpAICoreConfig aicoreConfig("ascend5162a");
    aicoreConfig.Input("x")
        .ParamType(REQUIRED)
        .DataType(extendConv2dFmpDataTypeListFor5162)
        .Format(extendConv2dFmapAndOutputFormatListFor5162)
        .UnknownShapeFormat(extendConv2dFmapAndOutputFormatListFor5162);
    aicoreConfig.Input("filter")
        .ParamType(REQUIRED)
        .DataType(extendConv2dWeightDataTypeListFor5162)
        .Format(extendConv2dWeightFormatListFor5162)
        .UnknownShapeFormat(extendConv2dWeightFormatListFor5162);
    aicoreConfig.Input("bias")
        .ParamType(OPTIONAL)
        .DataType(extendConv2dBiasDataTypeListFor5162)
        .Format(extendConv2dNDFormatListFor5162)
        .UnknownShapeFormat(extendConv2dNDFormatListFor5162);
    aicoreConfig.Input("offset_w")
        .ParamType(OPTIONAL)
        .DataType(extendConv2dOffsetWDataTypeListFor5162)
        .Format(extendConv2dNDFormatListFor5162)
        .UnknownShapeFormat(extendConv2dNDFormatListFor5162);
    aicoreConfig.Input("scale0")
        .ParamType(OPTIONAL)
        .DataType(extendConv2dScaleAttrDataTypeListFor5162)
        .Format(extendConv2dNDFormatListFor5162)
        .UnknownShapeFormat(extendConv2dNDFormatListFor5162);
    aicoreConfig.Input("relu_weight0")
        .ParamType(OPTIONAL)
        .DataType(extendConv2dReluWeightDataTypeListFor5162)
        .Format(extendConv2dNDFormatListFor5162)
        .UnknownShapeFormat(extendConv2dNDFormatListFor5162);
    aicoreConfig.Input("clip_value0")
        .ParamType(OPTIONAL)
        .DataType(extendConv2dClipValue0DataTypeListFor5162)
        .Format(extendConv2dNDFormatListFor5162)
        .UnknownShapeFormat(extendConv2dNDFormatListFor5162);
    aicoreConfig.Input("scale1")
        .ParamType(OPTIONAL)
        .DataType(extendConv2dScaleAttrDataTypeListFor5162)
        .Format(extendConv2dNDFormatListFor5162)
        .UnknownShapeFormat(extendConv2dNDFormatListFor5162);
    aicoreConfig.Input("relu_weight1")
        .ParamType(OPTIONAL)
        .DataType(extendConv2dReluWeightDataTypeListFor5162)
        .Format(extendConv2dNDFormatListFor5162)
        .UnknownShapeFormat(extendConv2dNDFormatListFor5162);
    aicoreConfig.Input("clip_value1")
        .ParamType(OPTIONAL)
        .DataType(extendConv2dClipValue1DataTypeListFor5162)
        .Format(extendConv2dNDFormatListFor5162)
        .UnknownShapeFormat(extendConv2dNDFormatListFor5162);
    aicoreConfig.Output("y0")
        .ParamType(REQUIRED)
        .DataType(extendConv2dOutput0DataTypeListFor5162)
        .Format(extendConv2dFmapAndOutputFormatListFor5162)
        .UnknownShapeFormat(extendConv2dFmapAndOutputFormatListFor5162);
    aicoreConfig.Output("y1")
        .ParamType(REQUIRED)
        .DataType(extendConv2dOutput1DataTypeListFor5162)
        .Format(extendConv2dFmapAndOutputFormatListFor5162)
        .UnknownShapeFormat(extendConv2dFmapAndOutputFormatListFor5162);
    aicoreConfig.DynamicCompileStaticFlag(true)
                .DynamicFormatFlag(true)
                .DynamicRankSupportFlag(true)
                .DynamicShapeSupportFlag(true)
                .NeedCheckSupportFlag(false)
                .PrecisionReduceFlag(true)
                .ExtendCfgInfo("opFile.value", "extend_conv2d")
                .ExtendCfgInfo("kernelSrc.value", "extend_conv2d_5162")
                .ExtendCfgInfo("opInterface.value", "extend_conv2d")
                .ExtendCfgInfo("jitCompile.flag", "false");

    return aicoreConfig;
});
}