/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV3D_BACKPROP_FUSION_UTILS_PASS_H
#define CONV3D_BACKPROP_FUSION_UTILS_PASS_H

#include <map>
#include <set>
#include <string>
#include <vector>

#include "platform/soc_spec.h"
#include "ge/es_graph_builder.h"
#include "ge/es_tensor_holder.h"

namespace ops {
namespace Conv3DBackpropFusionUtils {

using ge::AscendString;
using ge::DataType;
using ge::Format;
using ge::GNode;
using ge::Shape;
using ge::TensorDesc;

const std::map<std::string, NpuArch> SUPPORT_SOC_LIST = {
    {"Ascend950", NpuArch::DAV_3510}, {"MC62CM12A", NpuArch::DAV_3510}};

const std::set<DataType> SUPPORTED_DTYPES = {DataType::DT_BF16, DataType::DT_FLOAT16, DataType::DT_FLOAT};

constexpr int32_t CONV3D_DIM_LENGTH = 5;
constexpr int32_t OUT_BACKPROP_INDEX = 2;
constexpr int32_t OUTPUT_INDEX = 0;

constexpr int64_t HF32_PRECISION_MODE_INT = 0x40;

constexpr int64_t N_DIM_NDHWC_INDEX = 0;
constexpr int64_t H_DIM_NDHWC_INDEX = 2;
constexpr int64_t W_DIM_NDHWC_INDEX = 3;

const std::string UTIL_NAME = "Conv3DBackpropFusionUtilsPass";

#define FUSION_PASS_CHECK(condition, log_func, return_expr)                                                      \
    static_assert(std::is_same<bool, std::decay<decltype(condition)>::type>::value, "condition should be bool"); \
    do {                                                                                                         \
        if (condition) {                                                                                         \
            log_func;                                                                                            \
            return_expr;                                                                                         \
        }                                                                                                        \
    } while (0)

struct BackpropDescInfo {
    ge::TensorDesc input0Desc;
    ge::TensorDesc input1Desc;
    ge::TensorDesc outBackpropDesc;
    ge::TensorDesc outputDesc;
    bool isDynamic = false;
};

struct BackpropBaseAttrs {
    std::vector<int64_t> strides = {};
    std::vector<int64_t> pads = {};
    std::vector<int64_t> dilations = {};
    int64_t groups = 0;
    std::string dataFormat = "";
    int64_t opImplModeEnum = 0;
};

inline std::string DtypeToShortString(DataType dtype)
{
    switch (dtype) {
        case DataType::DT_BF16:
            return "BF16";
        case DataType::DT_FLOAT16:
            return "FP16";
        case DataType::DT_FLOAT:
            return "FP32";
        default:
            return "UNKNOWN";
    }
}

class Conv3DBackpropFusionUtilsPass {
public:
    static void SetFullTensorDesc(TensorDesc& desc, const TensorDesc& src);
    static void SetPlaceholderDesc(GNode* producer, int64_t idx, const TensorDesc& src);

    static std::vector<int64_t> CalcTransposeShape(
        const std::vector<int64_t>& inShape, const std::vector<int32_t>& perm);

    static bool CheckSocAndIntrinsic(
        const std::map<std::string, NpuArch>& socList, const std::string& intrinsicName, NpuArch& npuArch);

    static bool IsSupportedDtype(DataType dtype);

    static bool GetNodeAttrs(
        const GNode& node, BackpropBaseAttrs& attrs, const std::string& defaultFormat);

    static bool CreateTransposeNode(
        ge::es::EsGraphBuilder& builder, ge::es::EsTensorHolder& output,
        const ge::es::EsTensorHolder& input, const std::vector<int32_t>& perm, const std::string& name,
        Format descFormat);
};

} // namespace Conv3DBackpropFusionUtils
} // namespace ops

#endif // CONV3D_BACKPROP_FUSION_UTILS_PASS_H