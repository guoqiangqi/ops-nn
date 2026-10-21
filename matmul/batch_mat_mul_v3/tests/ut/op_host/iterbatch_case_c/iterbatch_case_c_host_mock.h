// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Minimal Host framework types for compiling the actual Case C class/methods.
// SDK integration is separately covered by the standard Host UT target.
#pragma once
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <iostream>
#define OP_LOGI(...)
#define OP_LOGE(...)
#define MM_REGISTER_TILING_TEMPLATE(op, cls, arch, priority) class MockRegister_##op##_##cls##_##arch##_##priority {};
namespace ge {
enum graphStatus { GRAPH_SUCCESS, GRAPH_FAILED };
enum DataType { DT_FLOAT16, DT_BF16, DT_FLOAT };
enum Format { FORMAT_ND, FORMAT_FRACTAL_NZ };
} // namespace ge
enum class NpuArch { DAV_3510, DAV_RESV };
namespace gert {
struct TilingContext {
    const char* node = "BatchMatMulV3";
    bool nonContiguous[2]{};
    const char* GetNodeType() const { return node; }
};
} // namespace gert
namespace optiling {
namespace matmul_v3_advanced {
struct MatmulV3CompileInfo {
    NpuArch npuArch = NpuArch::DAV_3510;
    uint64_t aicNum = 32, l1Size = 524288, l0ASize = 65536, l0BSize = 65536, l0CSize = 262144;
};
struct MatMulV3BatchInfo {
    uint64_t batchA = 128, batchB = 128, batchC = 128;
    uint64_t batchA0 = 1, batchA1 = 1, batchA2 = 1, batchA3 = 128;
    uint64_t batchB0 = 1, batchB1 = 1, batchB2 = 1, batchB3 = 128;
};
struct MatMulV3Args {
    const char* opName = "BatchMatMulV3";
    uint64_t mValue = 512, kValue = 512, nValue = 128;
    ge::DataType aType = ge::DT_FLOAT16, bType = ge::DT_FLOAT16, cType = ge::DT_FLOAT16;
    ge::Format aFormat = ge::FORMAT_ND, bFormat = ge::FORMAT_ND, outFormat = ge::FORMAT_ND;
    bool isAvoidTensorApi = false, isATrans = false, isBTrans = false, hasBias = false;
    const MatMulV3BatchInfo* batchInfo = nullptr;
};
} // namespace matmul_v3_advanced
struct TilingResult {
    std::shared_ptr<void> tilingData;
    size_t tilingDataSize = 0;
};
struct MatMulTilingCfg {
    const matmul_v3_advanced::MatmulV3CompileInfo* compileInfo;
    const matmul_v3_advanced::MatMulV3Args* args;
};
namespace matmul_v3_advanced {
class MatMulV3BaseTiling {
public:
    MatMulV3BaseTiling(gert::TilingContext* c, MatMulTilingCfg& cfg)
        : context_(c), compileInfo_(*cfg.compileInfo), args_(*cfg.args), batchInfo_(args_.batchInfo)
    {}
    virtual ~MatMulV3BaseTiling() = default;

protected:
    virtual bool IsCapable() = 0;
    virtual ge::graphStatus DoOpTiling() = 0;
    virtual uint64_t GetTilingKey() const = 0;
    virtual uint64_t GetNumBlocks() const = 0;
    virtual ge::graphStatus GetTilingData(TilingResult&) const = 0;
    gert::TilingContext* context_;
    const MatmulV3CompileInfo& compileInfo_;
    const MatMulV3Args& args_;
    const MatMulV3BatchInfo* batchInfo_;
};
} // namespace matmul_v3_advanced
namespace batch_matmul_v3_advanced {
namespace strategy {}
inline bool IsInputNonContiguousTranspose(const gert::TilingContext* c, uint64_t i) { return c->nonContiguous[i]; }
} // namespace batch_matmul_v3_advanced
} // namespace optiling
// Match template_argument packing (4,2,2,4,4,4,4 bits). The test extracts the
// MAT_MUL_* constants from the production template declaration, not duplicates.
inline uint64_t TestTilingKey(uint64_t api, uint64_t at, uint64_t bt, uint64_t batch, uint64_t model, uint64_t full,
                              uint64_t out)
{
    return api | (at << 4) | (bt << 6) | (batch << 8) | (model << 12) | (full << 16) | (out << 20);
}
#define GET_TPL_TILING_KEY(...) TestTilingKey(__VA_ARGS__)
