/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "exe_graph/runtime/tensor.h"
#include "exe_graph/runtime/runtime_attrs.h"
#include "exe_graph/runtime/compute_node_info.h"
#include "ge/ge_api_types.h"
#include "graph/types.h"

// KernelRunContext and AsyncAnyValue are C structs defined in the global namespace
extern "C" {
#include "exe_graph/runtime/kernel_run_context.h"
}

// Include the real op_fallback.h first so its include guard is set; then replace the
// synchronous aclnn dispatch macro with a recording stub. When the fallback source below
// includes op_fallback.h again the guard prevents redefinition, so the stub stays active
// and the dispatch logic can be verified deterministically.
#include "op_fallback.h"
#undef CANN_OPS_OPB_SYN_EXEC_ACLNN

namespace qbmmv4_ut {
// Records every parameter the fallback forwards to aclnnQuantMatmulV5.
struct ExecAclnnRecord {
    int32_t callCount = 0;
    std::string apiName;
    const gert::Tensor* x1 = nullptr;
    const gert::Tensor* x2 = nullptr;
    const gert::Tensor* x1Scale = nullptr;
    const gert::Tensor* x2Scale = nullptr;
    const gert::Tensor* yScale = nullptr;
    const gert::Tensor* x1Offset = nullptr;
    const gert::Tensor* x2Offset = nullptr;
    const gert::Tensor* yOffset = nullptr;
    const gert::Tensor* bias = nullptr;
    bool transposeX1 = false;
    bool transposeX2 = false;
    int64_t groupSize = 0;
    const gert::Tensor* output = nullptr;
    ge::graphStatus retToReturn = ge::GRAPH_SUCCESS;

    void Reset()
    {
        callCount = 0;
        apiName.clear();
        x1 = nullptr;
        x2 = nullptr;
        x1Scale = nullptr;
        x2Scale = nullptr;
        yScale = nullptr;
        x1Offset = nullptr;
        x2Offset = nullptr;
        yOffset = nullptr;
        bias = nullptr;
        transposeX1 = false;
        transposeX2 = false;
        groupSize = 0;
        output = nullptr;
        retToReturn = ge::GRAPH_SUCCESS;
    }
};

inline ExecAclnnRecord g_execRecord;

inline ge::graphStatus StubExecAclnn(gert::OpExecuteContext* ctx, const char* apiName, const gert::Tensor* x1,
                                     const gert::Tensor* x2, const gert::Tensor* x1Scale, const gert::Tensor* x2Scale,
                                     const gert::Tensor* yScale, const gert::Tensor* x1Offset,
                                     const gert::Tensor* x2Offset, const gert::Tensor* yOffset,
                                     const gert::Tensor* bias, const bool transposeX1, const bool transposeX2,
                                     const int64_t groupSize, const gert::Tensor* output)
{
    (void)ctx;
    auto& record = g_execRecord;
    ++record.callCount;
    record.apiName = apiName;
    record.x1 = x1;
    record.x2 = x2;
    record.x1Scale = x1Scale;
    record.x2Scale = x2Scale;
    record.yScale = yScale;
    record.x1Offset = x1Offset;
    record.x2Offset = x2Offset;
    record.yOffset = yOffset;
    record.bias = bias;
    record.transposeX1 = transposeX1;
    record.transposeX2 = transposeX2;
    record.groupSize = groupSize;
    record.output = output;
    return record.retToReturn;
}
} // namespace qbmmv4_ut

// UT stub for the synchronous aclnn execution: records the arguments and returns a
// configurable status instead of loading the real opapi library.
#define CANN_OPS_OPB_SYN_EXEC_ACLNN(ctx, aclnnApi, ...) qbmmv4_ut::StubExecAclnn((ctx), #aclnnApi, ##__VA_ARGS__)

// Include the fallback source to make the static function accessible
#include "../../../op_graph/quant_batch_matmul_v4_fallback.cpp"

using namespace fallback;
using namespace ge;

// Override RuntimeAttrs::GetPointerByIndex with a simple layout so we can
// set up attribute data without the full library RuntimeAttrs machinery.
// The build uses --allow-multiple-definition, so this overrides the library version.
namespace gert {
const void* RuntimeAttrs::GetPointerByIndex(size_t index) const
{
    // Layout: [placeholder_ (8 bytes)] [attr_num (8)] [reserved_ (40)] [offsets[]] [data]
    // Total before offsets: 8 + 8 + 40 = 56 bytes
    auto* bytePtr = reinterpret_cast<const uint8_t*>(this);
    auto* offsets = reinterpret_cast<const size_t*>(bytePtr + 56);
    // Sentinel value (-1) indicates a null attribute pointer
    if (offsets[index] == static_cast<size_t>(-1)) {
        return nullptr;
    }
    return bytePtr + 8 + offsets[index];
}
} // namespace gert

namespace {

// IR definition of QuantBatchMatmulV4 (proto): 10 inputs (x1, x2, bias, x1_scale, x2_scale,
// y_scale, x1_offset, x2_offset, y_offset, x2_table) and 1 output (y).
constexpr size_t kIrInputs = 10;
constexpr size_t kIrOutputs = 1;
constexpr size_t kIrBiasIdx = 2;
constexpr size_t kIrX1ScaleIdx = 3;
constexpr size_t kIrX2ScaleIdx = 4;
constexpr size_t kIrYScaleIdx = 5;
// Attr indices in the proto order: dtype(0), compute_type(1), transpose_x1(2), transpose_x2(3),
// group_size(4).
constexpr size_t kAttrNum = 5;

gert::Tensor MakeTensor(std::initializer_list<int64_t> dims, DataType dtype, Format format = FORMAT_ND)
{
    gert::StorageShape storageShape{dims, dims};
    gert::StorageFormat storageFormat;
    storageFormat.SetOriginFormat(format);
    storageFormat.SetStorageFormat(format);
    void* dummyAddr = reinterpret_cast<void*>(0xDEADBEEF);
    return gert::Tensor(storageShape, storageFormat, gert::kOnDeviceHbm, dtype, dummyAddr);
}

// Which optional inputs are instantiated on the compute node.
struct OptionalInputs {
    bool bias = false;
    bool x1Scale = false;
    bool x2Scale = false;
    bool yScale = false;
};

// Build a ComputeNodeInfo for QuantBatchMatmulV4 with RuntimeAttrs holding the five proto attrs.
// nullAttrIdxs marks attr indices whose pointer resolves to null (sentinel offset).
struct ComputeNodeInfoHelper {
    std::vector<uint8_t> buffer;
    gert::ComputeNodeInfo* nodeInfo = nullptr;
    // instance start slot in the context values for each instantiated ir input, keyed by ir index
    std::vector<size_t> instanceStarts;
    size_t actualInputs = 0;

    ComputeNodeInfoHelper(const bool transposeX1, const bool transposeX2, const int64_t groupSize,
                          const OptionalInputs& optionals, const std::vector<size_t>& nullAttrIdxs = {},
                          const char* nodeType = "QuantBatchMatmulV4")
    {
        // Count actual inputs: x1 and x2 are always instantiated.
        size_t runningSlot = 0;
        instanceStarts.assign(kIrInputs, 0);
        std::vector<uint32_t> instanceNums(kIrInputs, 0);
        auto instantiate = [&](const size_t irIdx) {
            instanceStarts[irIdx] = runningSlot;
            instanceNums[irIdx] = 1;
            ++runningSlot;
        };
        instantiate(0); // x1
        instantiate(1); // x2
        if (optionals.bias) {
            instantiate(kIrBiasIdx);
        }
        if (optionals.x1Scale) {
            instantiate(kIrX1ScaleIdx);
        }
        if (optionals.x2Scale) {
            instantiate(kIrX2ScaleIdx);
        }
        if (optionals.yScale) {
            instantiate(kIrYScaleIdx);
        }
        actualInputs = runningSlot;
        const size_t actualOutputs = 1;

        // Attr data area layout (relative to attrData = attrs + sizeof(uint64_t)):
        //   [attr_num (8)] [reserved (40)] [offsets[5] (40)] [data]
        constexpr size_t kOffsetsArea = sizeof(size_t) + 40;          // 48
        constexpr size_t kDataStart = 56 + sizeof(size_t) * kAttrNum; // 96
        constexpr size_t kAttrAreaSize = 160;                         // generous, keeps int64 aligned slots
        size_t baseSize = 0;
        auto status = gert::ComputeNodeInfo::CalcSize(kIrInputs, kIrOutputs, actualInputs, actualOutputs, baseSize);
        EXPECT_EQ(status, GRAPH_SUCCESS);
        const size_t totalSize = baseSize + kAttrAreaSize;
        buffer.resize(totalSize);
        std::memset(buffer.data(), 0, totalSize);
        nodeInfo = reinterpret_cast<gert::ComputeNodeInfo*>(buffer.data());
        nodeInfo->Init(kIrInputs, kIrOutputs, actualInputs, actualOutputs, kAttrAreaSize, nodeType, nodeType);

        for (size_t i = 0; i < kIrInputs; ++i) {
            auto* insInfo = nodeInfo->MutableInputInstanceInfo(i);
            insInfo->SetInstanceStart(static_cast<uint32_t>(instanceStarts[i]));
            insInfo->SetInstantiationNum(instanceNums[i]);
        }
        for (size_t i = 0; i < kIrOutputs; ++i) {
            auto* insInfo = nodeInfo->MutableOutputInstanceInfo(i);
            insInfo->SetInstanceStart(static_cast<uint32_t>(i));
            insInfo->SetInstantiationNum(1);
        }
        for (size_t i = 0; i < actualInputs; ++i) {
            auto* td = nodeInfo->MutableInputTdInfo(i);
            td->SetDataType(DT_INT8);
            td->SetStorageFormat(FORMAT_ND);
            td->SetOriginFormat(FORMAT_ND);
        }
        for (size_t i = 0; i < actualOutputs; ++i) {
            auto* td = nodeInfo->MutableOutputTdInfo(i);
            td->SetDataType(DT_BF16);
            td->SetStorageFormat(FORMAT_ND);
            td->SetOriginFormat(FORMAT_ND);
        }

        auto* attrs = nodeInfo->MutableAttrs();
        uint8_t* attrData = reinterpret_cast<uint8_t*>(attrs) + sizeof(uint64_t);
        *reinterpret_cast<size_t*>(attrData) = kAttrNum;
        auto* offsets = reinterpret_cast<size_t*>(attrData + kOffsetsArea);

        // Keep each int64 value 8-byte aligned against the real attrs address.
        auto alignOffset = [&attrData](const size_t relOffset) -> size_t {
            const uintptr_t abs = reinterpret_cast<uintptr_t>(attrData) + relOffset;
            const uintptr_t aligned = (abs + 7UL) & ~static_cast<uintptr_t>(7UL);
            return static_cast<size_t>(aligned - reinterpret_cast<uintptr_t>(attrData));
        };
        const size_t dtypeOff = alignOffset(kDataStart);
        const size_t computeTypeOff = alignOffset(dtypeOff + sizeof(int64_t));
        const size_t transposeX1Off = computeTypeOff + sizeof(int64_t);
        const size_t transposeX2Off = transposeX1Off + sizeof(bool);
        const size_t groupSizeOff = alignOffset(transposeX2Off + sizeof(bool));

        offsets[0] = dtypeOff;       // dtype (unused by the fallback)
        offsets[1] = computeTypeOff; // compute_type (unused by the fallback)
        offsets[2] = transposeX1Off; // transpose_x1
        offsets[3] = transposeX2Off; // transpose_x2
        offsets[4] = groupSizeOff;   // group_size
        for (const size_t nullIdx : nullAttrIdxs) {
            offsets[nullIdx] = static_cast<size_t>(-1);
        }
        *reinterpret_cast<int64_t*>(attrData + dtypeOff) = 1; // float16
        *reinterpret_cast<int64_t*>(attrData + computeTypeOff) = -1;
        attrData[transposeX1Off] = transposeX1 ? 1 : 0;
        attrData[transposeX2Off] = transposeX2 ? 1 : 0;
        *reinterpret_cast<int64_t*>(attrData + groupSizeOff) = groupSize;
    }

    void* AsVoidPtr() { return buffer.data(); }
};

// Constructs a mock OpExecuteContext on a KernelRunContext layout:
//   values = [actual inputs..., actual outputs...,
//             extend inputs (kAllocate/kStream/kExecuteOption/kExecuteFunc/kFwkData),
//             extend outputs (kBlockMemory)]
struct MockExecContext {
    std::vector<uint8_t> buffer;
    std::vector<gert::Chain*> chains;
    gert::OpExecuteContext* ctx = nullptr;

    MockExecContext(std::vector<gert::Tensor*> inputs, std::vector<gert::Tensor*> outputs, void* computeNodeInfo)
    {
        const size_t numInputs = inputs.size();
        const size_t numOutputs = outputs.size();
        constexpr size_t kExtendInputs = static_cast<size_t>(gert::OpExecuteInputExtendIndex::kNum);
        constexpr size_t kExtendOutputs = static_cast<size_t>(gert::OpExecuteOutputIndex::kNum);
        const size_t totalValues = numInputs + numOutputs + kExtendInputs + kExtendOutputs;

        const size_t ctxSize = sizeof(KernelRunContext) + (totalValues > 1 ? (totalValues - 1) * sizeof(void*) : 0);
        buffer.resize(ctxSize);
        std::memset(buffer.data(), 0, ctxSize);

        auto krc = reinterpret_cast<KernelRunContext*>(buffer.data());
        krc->input_size = numInputs + numOutputs + kExtendInputs;
        krc->output_size = kExtendOutputs;
        krc->compute_node_info = computeNodeInfo;
        krc->kernel_extend_info = nullptr;
        krc->output_start = nullptr;

        for (size_t i = 0; i < numInputs; ++i) {
            krc->values[i] = MakeChainOrNull(inputs[i]);
        }
        for (size_t i = 0; i < numOutputs; ++i) {
            krc->values[numInputs + i] = MakeChainOrNull(outputs[i]);
        }
        // Extend inputs/outputs stay null: the stubbed dispatch macro never touches them.

        ctx = reinterpret_cast<gert::OpExecuteContext*>(buffer.data());
    }

    ~MockExecContext()
    {
        for (auto* chain : chains) {
            chain->Set(nullptr, nullptr);
            delete chain;
        }
    }

private:
    AsyncAnyValue* MakeChainOrNull(gert::Tensor* tensor)
    {
        if (tensor == nullptr) {
            return nullptr;
        }
        auto* chain = new gert::Chain();
        chains.push_back(chain);
        chain->Set(tensor, nullptr);
        return reinterpret_cast<AsyncAnyValue*>(chain);
    }
};

// Bundles the node info and the context so both share the same instantiation decisions.
struct FallbackEnv {
    ComputeNodeInfoHelper cnih;
    gert::Tensor x1;
    gert::Tensor x2;
    gert::Tensor bias;
    gert::Tensor x1Scale;
    gert::Tensor x2Scale;
    gert::Tensor yScale;
    gert::Tensor output;
    std::unique_ptr<MockExecContext> ctx;

    FallbackEnv(const bool transposeX1, const bool transposeX2, const int64_t groupSize,
                const OptionalInputs& optionals, const std::vector<size_t>& nullAttrIdxs = {})
        : cnih(transposeX1, transposeX2, groupSize, optionals, nullAttrIdxs),
          x1(MakeTensor({16, 128}, DT_INT8)),
          x2(MakeTensor({256, 128}, DT_INT4)),
          bias(MakeTensor({1, 256}, DT_FLOAT16)),
          x1Scale(MakeTensor({16, 8}, DT_FLOAT16)),
          x2Scale(MakeTensor({256, 8}, DT_BF16)),
          yScale(MakeTensor({1, 256}, DT_UINT64)),
          output(MakeTensor({16, 256}, DT_BF16))
    {
        // Slot order must match ComputeNodeInfoHelper: x1, x2, then instantiated optionals in
        // IR order (bias, x1_scale, x2_scale, y_scale), then the output.
        std::vector<gert::Tensor*> inputs = {&x1, &x2};
        if (optionals.bias) {
            inputs.push_back(&bias);
        }
        if (optionals.x1Scale) {
            inputs.push_back(&x1Scale);
        }
        if (optionals.x2Scale) {
            inputs.push_back(&x2Scale);
        }
        if (optionals.yScale) {
            inputs.push_back(&yScale);
        }
        ctx = std::make_unique<MockExecContext>(inputs, std::vector<gert::Tensor*>{&output}, cnih.AsVoidPtr());
    }
};

} // namespace

class QuantBatchMatmulV4FallbackTest : public ::testing::Test {
protected:
    void SetUp() override { qbmmv4_ut::g_execRecord.Reset(); }
    void TearDown() override {}
};

// Error-handling branches
TEST_F(QuantBatchMatmulV4FallbackTest, NullContext)
{
    EXPECT_EQ(QuantBatchMatmulV4ExecuteFunc(nullptr), GRAPH_FAILED);
    EXPECT_EQ(qbmmv4_ut::g_execRecord.callCount, 0);
}

TEST_F(QuantBatchMatmulV4FallbackTest, X1IsNull)
{
    FallbackEnv env(false, true, 64, OptionalInputs{});
    // Drop x1 from the context values.
    auto& krc = *reinterpret_cast<KernelRunContext*>(env.ctx->buffer.data());
    krc.values[0] = nullptr;
    EXPECT_EQ(QuantBatchMatmulV4ExecuteFunc(env.ctx->ctx), GRAPH_FAILED);
    EXPECT_EQ(qbmmv4_ut::g_execRecord.callCount, 0);
}

TEST_F(QuantBatchMatmulV4FallbackTest, X2IsNull)
{
    FallbackEnv env(false, true, 64, OptionalInputs{});
    auto& krc = *reinterpret_cast<KernelRunContext*>(env.ctx->buffer.data());
    krc.values[1] = nullptr;
    EXPECT_EQ(QuantBatchMatmulV4ExecuteFunc(env.ctx->ctx), GRAPH_FAILED);
    EXPECT_EQ(qbmmv4_ut::g_execRecord.callCount, 0);
}

TEST_F(QuantBatchMatmulV4FallbackTest, OutputIsNull)
{
    FallbackEnv env(false, true, 64, OptionalInputs{});
    // Output sits right after the actual inputs.
    auto& krc = *reinterpret_cast<KernelRunContext*>(env.ctx->buffer.data());
    krc.values[env.cnih.actualInputs] = nullptr;
    EXPECT_EQ(QuantBatchMatmulV4ExecuteFunc(env.ctx->ctx), GRAPH_FAILED);
    EXPECT_EQ(qbmmv4_ut::g_execRecord.callCount, 0);
}

TEST_F(QuantBatchMatmulV4FallbackTest, AttrsIsNull)
{
    // No ComputeNodeInfo: GetAttrs() returns null and the func fails before dispatch.
    gert::Tensor x1 = MakeTensor({16, 128}, DT_INT8);
    gert::Tensor x2 = MakeTensor({256, 128}, DT_INT4);
    gert::Tensor output = MakeTensor({16, 256}, DT_BF16);
    MockExecContext mc({&x1, &x2}, {&output}, nullptr);
    EXPECT_EQ(QuantBatchMatmulV4ExecuteFunc(mc.ctx), GRAPH_FAILED);
    EXPECT_EQ(qbmmv4_ut::g_execRecord.callCount, 0);
}

TEST_F(QuantBatchMatmulV4FallbackTest, AclnnExecuteFailed)
{
    FallbackEnv env(false, true, 64, OptionalInputs{});
    qbmmv4_ut::g_execRecord.retToReturn = GRAPH_FAILED;
    EXPECT_EQ(QuantBatchMatmulV4ExecuteFunc(env.ctx->ctx), GRAPH_FAILED);
    EXPECT_EQ(qbmmv4_ut::g_execRecord.callCount, 1);
}

// Dispatch: only the required inputs are present, all optional tensors resolve to null.
TEST_F(QuantBatchMatmulV4FallbackTest, ExecWithoutOptionalInputs)
{
    FallbackEnv env(false, true, 64, OptionalInputs{});
    EXPECT_EQ(QuantBatchMatmulV4ExecuteFunc(env.ctx->ctx), GRAPH_SUCCESS);
    const auto& record = qbmmv4_ut::g_execRecord;
    EXPECT_EQ(record.callCount, 1);
    EXPECT_EQ(record.apiName, "aclnnQuantMatmulV5");
    EXPECT_EQ(record.x1, &env.x1);
    EXPECT_EQ(record.x2, &env.x2);
    EXPECT_EQ(record.output, &env.output);
    EXPECT_EQ(record.bias, nullptr);
    EXPECT_EQ(record.x1Scale, nullptr);
    EXPECT_EQ(record.x2Scale, nullptr);
    EXPECT_EQ(record.yScale, nullptr);
    EXPECT_EQ(record.x1Offset, nullptr);
    EXPECT_EQ(record.x2Offset, nullptr);
    EXPECT_EQ(record.yOffset, nullptr);
    EXPECT_FALSE(record.transposeX1);
    EXPECT_TRUE(record.transposeX2);
    EXPECT_EQ(record.groupSize, 64);
}

// Dispatch: every optional input is instantiated and forwarded.
TEST_F(QuantBatchMatmulV4FallbackTest, ExecWithAllOptionalInputs)
{
    OptionalInputs optionals;
    optionals.bias = true;
    optionals.x1Scale = true;
    optionals.x2Scale = true;
    optionals.yScale = true;
    FallbackEnv env(true, true, 128, optionals);
    EXPECT_EQ(QuantBatchMatmulV4ExecuteFunc(env.ctx->ctx), GRAPH_SUCCESS);
    const auto& record = qbmmv4_ut::g_execRecord;
    EXPECT_EQ(record.callCount, 1);
    EXPECT_EQ(record.x1, &env.x1);
    EXPECT_EQ(record.x2, &env.x2);
    EXPECT_EQ(record.bias, &env.bias);
    EXPECT_EQ(record.x1Scale, &env.x1Scale);
    EXPECT_EQ(record.x2Scale, &env.x2Scale);
    EXPECT_EQ(record.yScale, &env.yScale);
    EXPECT_EQ(record.output, &env.output);
    EXPECT_TRUE(record.transposeX1);
    EXPECT_TRUE(record.transposeX2);
    EXPECT_EQ(record.groupSize, 128);
}

// Dispatch: a subset of the optional inputs is instantiated, the rest stay null.
TEST_F(QuantBatchMatmulV4FallbackTest, ExecWithPartialOptionalInputs)
{
    OptionalInputs optionals;
    optionals.bias = true;
    optionals.x2Scale = true;
    FallbackEnv env(false, true, 32, optionals);
    EXPECT_EQ(QuantBatchMatmulV4ExecuteFunc(env.ctx->ctx), GRAPH_SUCCESS);
    const auto& record = qbmmv4_ut::g_execRecord;
    EXPECT_EQ(record.callCount, 1);
    EXPECT_EQ(record.bias, &env.bias);
    EXPECT_EQ(record.x2Scale, &env.x2Scale);
    EXPECT_EQ(record.x1Scale, nullptr);
    EXPECT_EQ(record.yScale, nullptr);
}

// Attr defaults: transpose pointers null -> both flags fall back to false.
TEST_F(QuantBatchMatmulV4FallbackTest, TransposeAttrsNullUseDefaults)
{
    FallbackEnv env(true, true, 64, OptionalInputs{}, {2, 3});
    EXPECT_EQ(QuantBatchMatmulV4ExecuteFunc(env.ctx->ctx), GRAPH_SUCCESS);
    const auto& record = qbmmv4_ut::g_execRecord;
    EXPECT_EQ(record.callCount, 1);
    EXPECT_FALSE(record.transposeX1);
    EXPECT_FALSE(record.transposeX2);
    EXPECT_EQ(record.groupSize, 64);
}

// Attr default: group_size pointer null -> default 32 is forwarded.
TEST_F(QuantBatchMatmulV4FallbackTest, GroupSizeAttrNullUsesDefault)
{
    FallbackEnv env(false, true, 128, OptionalInputs{}, {4});
    EXPECT_EQ(QuantBatchMatmulV4ExecuteFunc(env.ctx->ctx), GRAPH_SUCCESS);
    const auto& record = qbmmv4_ut::g_execRecord;
    EXPECT_EQ(record.callCount, 1);
    EXPECT_EQ(record.groupSize, 32);
}

// Attr defaults: all quant-related attrs missing -> false/false/32.
TEST_F(QuantBatchMatmulV4FallbackTest, AllQuantAttrsNullUseDefaults)
{
    FallbackEnv env(true, true, 128, OptionalInputs{}, {2, 3, 4});
    EXPECT_EQ(QuantBatchMatmulV4ExecuteFunc(env.ctx->ctx), GRAPH_SUCCESS);
    const auto& record = qbmmv4_ut::g_execRecord;
    EXPECT_EQ(record.callCount, 1);
    EXPECT_FALSE(record.transposeX1);
    EXPECT_FALSE(record.transposeX2);
    EXPECT_EQ(record.groupSize, 32);
}

// Attr values: explicit transpose/group_size combinations are forwarded unchanged.
TEST_F(QuantBatchMatmulV4FallbackTest, TransposeAndGroupSizeValuesForwarded)
{
    FallbackEnv env(false, true, 64, OptionalInputs{});
    EXPECT_EQ(QuantBatchMatmulV4ExecuteFunc(env.ctx->ctx), GRAPH_SUCCESS);
    EXPECT_EQ(qbmmv4_ut::g_execRecord.transposeX1, false);
    EXPECT_EQ(qbmmv4_ut::g_execRecord.transposeX2, true);
    EXPECT_EQ(qbmmv4_ut::g_execRecord.groupSize, 64);

    qbmmv4_ut::g_execRecord.Reset();
    FallbackEnv env2(true, false, 16, OptionalInputs{});
    EXPECT_EQ(QuantBatchMatmulV4ExecuteFunc(env2.ctx->ctx), GRAPH_SUCCESS);
    EXPECT_EQ(qbmmv4_ut::g_execRecord.transposeX1, true);
    EXPECT_EQ(qbmmv4_ut::g_execRecord.transposeX2, false);
    EXPECT_EQ(qbmmv4_ut::g_execRecord.groupSize, 16);
}
