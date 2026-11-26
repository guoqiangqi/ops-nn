/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <nlohmann/json.hpp>
#include <vector>
#include <sstream>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace OpCheckHelper {

// QuantBatchMatmulV4 column order (proto): x1, x2, bias, x1_scale, x2_scale, y_scale,
// x1_offset, x2_offset, y_offset, x2_table, y.
static const size_t X1 = 0;
static const size_t X2 = 1;
static const size_t BIAS = 2;
static const size_t X1_SCALE = 3;
static const size_t X2_SCALE = 4;
static const size_t Y_SCALE = 5;
static const size_t X1_OFFSET = 6;
static const size_t X2_OFFSET = 7;
static const size_t Y_OFFSET = 8;
static const size_t X2_TABLE = 9;
static const size_t Y = 10;
static const size_t END = 11;

const std::string INT1 = "uint1";
const std::string INT2 = "int2";
const std::string INT4 = "int4";
const std::string INT8 = "int8";
const std::string INT32 = "int32";
const std::string INT64 = "int64";
const std::string UINT64 = "uint64";
const std::string FP16 = "float16";
const std::string FP32 = "float32";
const std::string BF16 = "bfloat16";
const std::string ND = "ND";
const std::string NZ = "FRACTAL_NZ";

struct TensorSpec {
    std::string classify;
    struct {
        std::string name;
        std::vector<std::string> dtypes;
        std::vector<std::string> formats;
        std::vector<std::string> dynFormats;
    } desc;
};

struct DtFmtSpec {
    std::string dtype;
    std::string format;
    std::string unknownshapeFormat;
};

template <typename T>
std::string Join(const std::vector<T>& sequence, std::string const& separator)
{
    std::ostringstream result;
    typename std::vector<T>::const_iterator iter = sequence.begin();
    if (iter != sequence.end()) {
        result << *iter++;
    }
    while (iter != sequence.end()) {
        result << separator << *iter++;
    }
    return result.str();
}

static void ToJson(nlohmann::json& j, const std::vector<TensorSpec>& result)
{
    for (auto& op : result) {
        j[op.classify] = {
            {"name", op.desc.name},
            {"dtype", Join(op.desc.dtypes, ",")},
            {"format", Join(op.desc.formats, ",")},
            {"unknownshape_format", Join(op.desc.dynFormats, ",")},
        };
    }
}

// 1952 delivery surface. Unlike qbmmv3 there is no weightND data flow (both the LUT and
// the X2 per-group routes require FRACTAL_NZ weights), so a single list serves const and
// non-const x2 alike: a const ND weight is folded to NZ by GE, and no dual-list trick is
// needed.
// {{[X1],        [X2],      [BIAS],  [X1_SCALE], [X2_SCALE], [Y_SCALE], [X1_OFFSET], [X2_OFFSET],
//   [Y_OFFSET],  [X2_TABLE],[Y]}}
const std::vector<std::array<DtFmtSpec, END>> listQbmmV41952 = {
    // ---- 1952 X2 per-group (+ requant): a8w8 / a8w4 NZ, FP32 multi-dim scale (AIV-side
    // dequant route; the UINT64 FixPipe route stays qbmmv3-only), FP16/FP32 bias (D7
    // revision: FP32 loads straight into the FP32 UB buffer, no cast; dtype rows are
    // separate because the merged dtype lists are per input), FP32[1] y_scale (requant,
    // y INT8) or absent y_scale (y FP16) ----
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {FP16, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {INT8, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {FP16, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {FP16, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {INT8, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {FP16, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {INT8, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {INT8, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND}}},
    // ---- 1952 LUT (A8W1/W2/W4, x2Table required) ----
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {BF16, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {INT8, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {BF16, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {BF16, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {INT8, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {BF16, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT2, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {BF16, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {INT8, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT2, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {BF16, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT2, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {BF16, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {INT8, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT2, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {BF16, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT1, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {BF16, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {INT8, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT1, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {BF16, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT1, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {BF16, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {INT8, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT1, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {BF16, ND, ND},
      {FP32, ND, ND},
      {BF16, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND}}}};

ge::graphStatus QbmmV4OpSelectFormat(const gert::OpCheckContext* context, ge::AscendString& result)
{
    (void)context;
    const auto& dtFmtSpecList = listQbmmV41952;
    auto getDtypeList = [&dtFmtSpecList](size_t idx) -> std::vector<std::string> {
        std::vector<std::string> output;
        for (auto& spec : dtFmtSpecList) {
            output.push_back(spec[idx].dtype);
        }
        return output;
    };
    auto getFormatList = [&dtFmtSpecList](size_t idx) -> std::vector<std::string> {
        std::vector<std::string> output;
        for (auto& spec : dtFmtSpecList) {
            output.push_back(spec[idx].format);
        }
        return output;
    };
    auto getUnknownShapeFormatList = [&dtFmtSpecList](size_t idx) -> std::vector<std::string> {
        std::vector<std::string> output;
        for (auto& spec : dtFmtSpecList) {
            output.push_back(spec[idx].unknownshapeFormat);
        }
        return output;
    };

    auto genTensorSpec = [getDtypeList, getFormatList, getUnknownShapeFormatList](
                             std::string classify, std::string name, size_t idx) -> TensorSpec {
        TensorSpec spec = {.classify = classify,
                           .desc = {.name = name,
                                    .dtypes = getDtypeList(idx),
                                    .formats = getFormatList(idx),
                                    .dynFormats = getUnknownShapeFormatList(idx)}};
        return spec;
    };
    std::vector<TensorSpec> opInfo;
    opInfo.push_back(genTensorSpec("input0", "x1", X1));
    opInfo.push_back(genTensorSpec("input1", "x2", X2));
    opInfo.push_back(genTensorSpec("input2", "bias", BIAS));
    opInfo.push_back(genTensorSpec("input3", "x1_scale", X1_SCALE));
    opInfo.push_back(genTensorSpec("input4", "x2_scale", X2_SCALE));
    opInfo.push_back(genTensorSpec("input5", "y_scale", Y_SCALE));
    opInfo.push_back(genTensorSpec("input6", "x1_offset", X1_OFFSET));
    opInfo.push_back(genTensorSpec("input7", "x2_offset", X2_OFFSET));
    opInfo.push_back(genTensorSpec("input8", "y_offset", Y_OFFSET));
    opInfo.push_back(genTensorSpec("input9", "x2_table", X2_TABLE));
    opInfo.push_back(genTensorSpec("output0", "y", Y));

    nlohmann::json jsonResult;
    ToJson(jsonResult, opInfo);
    result = ge::AscendString(jsonResult.dump().c_str());
    return ge::GRAPH_SUCCESS;
}
} // namespace OpCheckHelper

namespace optiling {
// OpSelectFormat仅在算子信息库为format、unknownShapeFormat为空时生效；当前只应用于
// supportMmadS8S4（1952）场景。
IMPL_OP(QuantBatchMatmulV4).OpSelectFormat(OpCheckHelper::QbmmV4OpSelectFormat);
} // namespace optiling
