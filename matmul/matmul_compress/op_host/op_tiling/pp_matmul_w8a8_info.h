/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
 * \file pp_matmul_w8a8_info.h
 * \brief
 */
#ifndef __OP_HOST_PP_MATMUL_W8A8_INFO_H__
#define __OP_HOST_PP_MATMUL_W8A8_INFO_H__

#include <array>
#include <iostream>
#include <map>
#include "tiling/platform/platform_ascendc.h"
#include "op_host/tiling_base.h"

namespace optiling {
namespace pp_matmul_w8a8 {
enum class QuantMode : uint32_t {
    PER_CHANNEL_SYMM = 0,
    PER_CHANNEL_ASYMM,
    PER_TOKEN_SYMM
};
struct MatMulInfo {
    uint64_t batchSize{0};
    uint64_t m{0}; // 实际输入的 m
    uint64_t n{0}; // 实际输入的 n
    uint64_t k{0}; // 实际输入的 k
    ge::DataType dtypeA = ge::DT_INT8;
    ge::DataType dtypeB = ge::DT_INT8;
    ge::DataType dtypeC = ge::DT_BF16;
    ge::Format formatA = ge::FORMAT_ND;
    ge::Format formatB = ge::FORMAT_ND;
    ge::Format formatC = ge::FORMAT_ND;
    bool transA{0}; // false: 0, true: 1
    bool transB{0}; // false: 0, true: 1
    bool biasFlag{0}; // false: 0, true: 1
    bool isInt8{1}; // 是否 int8融合
    QuantMode quantMode = QuantMode::PER_CHANNEL_SYMM;
    float inDtype{0};
    float outDtype{0};
    bool isCompress{0};
    uint32_t tilingK{0};
    uint32_t tilingN{0};
};

struct HardwareInfo {
    uint64_t coreNum{0};
    uint64_t l2Size{0};
    uint64_t l1Size{0};
    uint64_t l0aSize{0};
    uint64_t l0bSize{0};
    uint64_t l0cSize{0};
    uint64_t hbmBandWidth{1};
    uint64_t l2BandWidth{5};// 5x faster than hbm.
    platform_ascendc::SocVersion socVersion;
    std::string socVersionStr = "";
};

struct OpShape {
    uint64_t batchSize{0};
    uint64_t m{0};
    uint64_t k{0};
    uint64_t n{0};
    uint64_t m0{0};
    uint64_t k0{0};
    uint64_t n0{0};
};

struct PpMatmulW8A8DefaultTilingData {
    OpShape opShape{};
    uint64_t mLoop{1};
    uint64_t kLoop{1};
    uint64_t nLoop{1};
    uint64_t coreLoop{1};
    uint64_t swizzlCount{1};
    uint32_t tilingKey{0};
    uint64_t blockDim{1};
    uint64_t swizzlDirect{0};
    uint64_t splitk{0};
    uint64_t enShuffleK{0};
    uint64_t quantMode{0};
    bool is310pFlag{0};
    uint32_t tilingK{0};
    uint32_t tilingN{0};
    uint32_t compressOverlapN{0};
    bool needApplyWorkspace{0};

    void SetBaseShape(uint64_t batchSize, uint64_t m, uint64_t k, uint64_t n);
    void SetBaseOp(uint64_t coreNum, uint64_t l0cSize, uint64_t mBase, uint64_t nBase, const MatMulInfo &mmInfo);
    void SetBaseOp910b(uint64_t coreNum, uint64_t l0cSize, uint64_t mBase, uint64_t nBase, const MatMulInfo &mmInfo);
    void SetBaseOp310p(uint64_t coreNum, uint64_t l0cSize, uint64_t mBase, uint64_t nBase, const MatMulInfo &mmInfo);
    void SetTilingKey(const MatMulInfo &mmInfo, uint64_t swizzleDirect, uint64_t enSplitK);
    void End(const MatMulInfo &mmInfo);
    void End910b(const MatMulInfo &mmInfo);
    void End310p(const MatMulInfo &mmInfo);
};

} // namespace pp_matmul_w8a8
} // namespace optiling
#endif