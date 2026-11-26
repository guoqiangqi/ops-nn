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

// FusedQuantMatMul column order (proto): x1, x2, bias, x1_scale, x2_scale, y_scale,
// x1_offset, x2_offset, y_offset, x2_table, x3, y.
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
static const size_t X3 = 10;
static const size_t Y = 11;
static const size_t END = 12;

const std::string INT4 = "int4";
const std::string INT8 = "int8";
const std::string INT32 = "int32";
const std::string UINT64 = "uint64";
const std::string FP16 = "float16";
const std::string FP32 = "float32";
const std::string ND = "ND";
const std::string NZ = "FRACTAL_NZ";

struct FqmmTensorSpec {
    std::string classify;
    struct {
        std::string name;
        std::vector<std::string> dtypes;
        std::vector<std::string> formats;
        std::vector<std::string> dynFormats;
    } desc;
};

struct FqmmDtFmtSpec {
    std::string dtype;
    std::string format;
    std::string unknownshapeFormat;
};

template <typename T>
std::string FqmmJoin(const std::vector<T>& sequence, std::string const& separator)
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

void FqmmToJson(nlohmann::json& j, const std::vector<FqmmTensorSpec>& result)
{
    for (auto& op : result) {
        j[op.classify] = {
            {"name", op.desc.name},
            {"dtype", FqmmJoin(op.desc.dtypes, ",")},
            {"format", FqmmJoin(op.desc.formats, ",")},
            {"unknownshape_format", FqmmJoin(op.desc.dynFormats, ",")},
        };
    }
}

// Dual info-lib pattern borrowed from qbmmv3 (issue 3518): when x2 is a Const weight, the
// list only offers FRACTAL_NZ so GE folds the ND weight to NZ at graph-compile time and
// the om run saves the per-call format conversion; a non-const x2 keeps the ND option.
// Perchannel rows follow the 1952 checker contract (UINT64 scale, INT32 bias); pergroup
// rows carry the FP16 bias + FP32[1] y_scale requant surface with an FP32 multi-dim scale
// (AIV-side dequant route - the UINT64 FixPipe per-group route stays qbmmv3-only for its
// already-delivered capability).

// ---- const x2: NZ only ----
// {{[X1],      [X2],     [BIAS],   [X1_SCALE], [X2_SCALE], [Y_SCALE], [X1_OFFSET], [X2_OFFSET],
//   [Y_OFFSET], [X2_TABLE], [X3],     [Y]}}
const std::vector<std::array<FqmmDtFmtSpec, END>> listFqmmWeightNZ = {
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP32, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP32, ND, ND},
      {FP16, ND, ND}}},
    // 1952 X2 per-group + relu (+ requant): FP16/FP32 bias (D7 revision: the Add-derived
    // bias keeps its original dtype; FP32 loads straight into the FP32 UB buffer, no cast),
    // FP32[1] y_scale.
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {FP16, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {FP16, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP32, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {FP16, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {FP16, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP32, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP32, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP32, ND, ND},
      {FP16, ND, ND}}}};

// ---- non-const x2: keeps ND, plus the a8w8 NZ supplement ----
const std::vector<std::array<FqmmDtFmtSpec, END>> listFqmm = {{{{INT8, ND, ND},
                                                                {INT8, ND, ND},
                                                                {INT32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {UINT64, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {INT8, ND, ND},
                                                                {FP32, ND, ND},
                                                                {INT8, ND, ND}}},
                                                              {{{INT8, ND, ND},
                                                                {INT8, ND, ND},
                                                                {INT32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {UINT64, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {INT8, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP16, ND, ND}}},
                                                              {{{INT8, ND, ND},
                                                                {INT8, NZ, NZ},
                                                                {INT32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {UINT64, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {INT8, ND, ND},
                                                                {FP32, ND, ND},
                                                                {INT8, ND, ND}}},
                                                              {{{INT8, ND, ND},
                                                                {INT8, NZ, NZ},
                                                                {INT32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {UINT64, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {INT8, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP16, ND, ND}}},
                                                              {{{INT8, ND, ND},
                                                                {INT4, ND, ND},
                                                                {INT32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {UINT64, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {INT8, ND, ND},
                                                                {FP32, ND, ND},
                                                                {INT8, ND, ND}}},
                                                              {{{INT8, ND, ND},
                                                                {INT4, ND, ND},
                                                                {INT32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {UINT64, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {INT8, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP16, ND, ND}}},
                                                              {{{INT8, ND, ND},
                                                                {INT4, NZ, NZ},
                                                                {INT32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {UINT64, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {INT8, ND, ND},
                                                                {FP32, ND, ND},
                                                                {INT8, ND, ND}}},
                                                              {{{INT8, ND, ND},
                                                                {INT4, NZ, NZ},
                                                                {INT32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {UINT64, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {INT8, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP16, ND, ND}}},
                                                              // 1952 X2 per-group + relu (+ requant).
                                                              {{{INT8, ND, ND},
                                                                {INT8, NZ, NZ},
                                                                 {FP16, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {INT8, ND, ND},
                                                                {FP32, ND, ND},
                                                                {INT8, ND, ND}}},
                                                              {{{INT8, ND, ND},
                                                                {INT8, NZ, NZ},
                                                                 {FP16, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {INT8, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP16, ND, ND}}},
                                                              {{{INT8, ND, ND},
                                                                {INT4, NZ, NZ},
                                                                 {FP16, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {FP32, ND, ND},
                                                                {INT8, ND, ND},
                                                                {FP32, ND, ND},
                                                                {INT8, ND, ND}}},
                                                               {{{INT8, ND, ND},
                                                                 {INT4, NZ, NZ},
                                                                  {FP16, ND, ND},
                                                                  {FP32, ND, ND},
                                                                  {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {INT8, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP16, ND, ND}}},
                                                               // 1952 X2 per-group + relu (+ requant),
                                                               // FP32 bias rows (D7 revision).
                                                               {{{INT8, ND, ND},
                                                                 {INT8, NZ, NZ},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {INT8, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {INT8, ND, ND}}},
                                                               {{{INT8, ND, ND},
                                                                 {INT8, NZ, NZ},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {INT8, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP16, ND, ND}}},
                                                               {{{INT8, ND, ND},
                                                                 {INT4, NZ, NZ},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {INT8, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {INT8, ND, ND}}},
                                                               {{{INT8, ND, ND},
                                                                 {INT4, NZ, NZ},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {INT8, ND, ND},
                                                                 {FP32, ND, ND},
                                                                 {FP16, ND, ND}}}};

class FqmmOpCheckHelper {
public:
    explicit FqmmOpCheckHelper(const gert::OpCheckContext* context)
    {
        const ge::AscendString weight = "x2";
        if (context != nullptr && context->IsConstInput(weight)) {
            dtFmtSpecList_ = listFqmmWeightNZ;
        } else {
            dtFmtSpecList_ = listFqmm;
        }
    }
    ~FqmmOpCheckHelper() = default;
    using DtFmtSpecList = std::vector<std::array<FqmmDtFmtSpec, END>>;

    ge::graphStatus OpSelectFormat(ge::AscendString& result) const
    {
        const auto& dtFmtSpecList = dtFmtSpecList_;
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
                                 std::string classify, std::string name, size_t idx) -> FqmmTensorSpec {
            FqmmTensorSpec spec = {.classify = classify,
                                   .desc = {.name = name,
                                            .dtypes = getDtypeList(idx),
                                            .formats = getFormatList(idx),
                                            .dynFormats = getUnknownShapeFormatList(idx)}};
            return spec;
        };
        std::vector<FqmmTensorSpec> opInfo;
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
        opInfo.push_back(genTensorSpec("input10", "x3", X3));
        opInfo.push_back(genTensorSpec("output0", "y", Y));

        nlohmann::json jsonResult;
        FqmmToJson(jsonResult, opInfo);
        result = ge::AscendString(jsonResult.dump().c_str());
        return ge::GRAPH_SUCCESS;
    }

private:
    DtFmtSpecList dtFmtSpecList_;
};
} // namespace OpCheckHelper

namespace optiling {
ge::graphStatus FqmmOpSelectFormat(const gert::OpCheckContext* context, ge::AscendString& result)
{
    OpCheckHelper::FqmmOpCheckHelper fqmmOpCheckHelper(context);
    return fqmmOpCheckHelper.OpSelectFormat(result);
}

// OpSelectFormat仅在算子信息库为format、unknownShapeFormat为空时生效；当前只应用于
// supportMmadS8S4（1952）场景。
IMPL_OP(FusedQuantMatMul).OpSelectFormat(FqmmOpSelectFormat);
} // namespace optiling
