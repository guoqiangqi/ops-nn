// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

using namespace optiling;
using namespace optiling::matmul_v3_advanced;
using namespace optiling::batch_matmul_v3_advanced;
class HostTest : public BatchMatMulV3IterBatchBasicApiTiling {
public:
    using BatchMatMulV3IterBatchBasicApiTiling::BatchMatMulV3IterBatchBasicApiTiling;
    using BatchMatMulV3IterBatchBasicApiTiling::DoOpTiling;
    using BatchMatMulV3IterBatchBasicApiTiling::GetNumBlocks;
    using BatchMatMulV3IterBatchBasicApiTiling::GetTilingData;
    using BatchMatMulV3IterBatchBasicApiTiling::GetTilingKey;
    using BatchMatMulV3IterBatchBasicApiTiling::IsCapable;
};
void Check(bool ok, const char* msg)
{
    if (!ok)
        throw std::runtime_error(msg);
}
int main()
{
    gert::TilingContext context;
    MatmulV3CompileInfo caps;
    MatMulV3BatchInfo batch;
    MatMulV3Args args;
    args.batchInfo = &batch;
    MatMulTilingCfg cfg{&caps, &args};
    HostTest host(&context, cfg);
    TilingResult result;
    Check(host.DoOpTiling() == ge::GRAPH_FAILED && host.GetTilingData(result) == ge::GRAPH_FAILED,
          "uninitialized plan");
    for (auto type : {ge::DT_FLOAT16, ge::DT_BF16})
        for (uint32_t b : {1U, 7U, 32U, 33U, 58U, 128U}) {
            args.aType = args.bType = args.cType = type;
            batch.batchA = batch.batchB = batch.batchC = batch.batchA3 = batch.batchB3 = b;
            Check(host.IsCapable() && host.DoOpTiling() == ge::GRAPH_SUCCESS, "valid Host route");
            Check(host.GetTilingData(result) == ge::GRAPH_SUCCESS, "serialization failed");
            Check(host.GetTilingKey() == 0x102 && result.tilingDataSize == 72, "Host key/ABI mismatch");
            auto t = std::static_pointer_cast<BatchMatMulV3IterBatchTilingData>(result.tilingData);
            Check(t->basic.b == b && host.GetNumBlocks() == std::min(b, 32U), "block dimension");
            Check(t->residentPrefetch == uint32_t(b > 32), "prefetch serialization");
        }
    args.aType = args.bType = args.cType = ge::DT_FLOAT16;
    auto reject = [&] {
        Check(!host.IsCapable(), "unsupported route accepted");
        Check(host.DoOpTiling() == ge::GRAPH_FAILED, "rejection retained a stale plan");
    };
    for (auto f :
         {&MatMulV3Args::isAvoidTensorApi, &MatMulV3Args::isATrans, &MatMulV3Args::isBTrans, &MatMulV3Args::hasBias}) {
        args.*f = true;
        reject();
        args.*f = false;
    }
    for (auto f : {&MatMulV3Args::aFormat, &MatMulV3Args::bFormat, &MatMulV3Args::outFormat}) {
        args.*f = ge::FORMAT_FRACTAL_NZ;
        reject();
        args.*f = ge::FORMAT_ND;
    }
    for (auto f : {&MatMulV3Args::aType, &MatMulV3Args::bType, &MatMulV3Args::cType}) {
        args.*f = ge::DT_FLOAT;
        reject();
        args.*f = ge::DT_FLOAT16;
        args.*f = ge::DT_BF16;
        reject();
        args.*f = ge::DT_FLOAT16;
    }
    for (uint32_t i = 0; i < 2; ++i) {
        context.nonContiguous[i] = true;
        reject();
        context.nonContiguous[i] = false;
    }
    context.node = "FusedMatMul";
    reject();
    context.node = "BatchMatMulV3";
    caps.npuArch = NpuArch::DAV_RESV;
    reject();
    caps.npuArch = NpuArch::DAV_3510;
    caps.aicNum = 0;
    reject();
    caps.aicNum = 32;
    for (auto f : {&MatMulV3BatchInfo::batchA, &MatMulV3BatchInfo::batchC, &MatMulV3BatchInfo::batchA0,
                   &MatMulV3BatchInfo::batchA1, &MatMulV3BatchInfo::batchA2, &MatMulV3BatchInfo::batchA3}) {
        ++(batch.*f);
        reject();
        --(batch.*f);
    }
    for (auto f : {&MatMulV3Args::mValue, &MatMulV3Args::nValue, &MatMulV3Args::kValue}) {
        auto value = args.*f;
        args.*f = (1ULL << 32) + 128;
        reject();
        args.*f = 0;
        reject();
        args.*f = value;
    }
    caps.l1Size = 524287;
    reject();
    caps.l1Size = 524288;
    Check(host.IsCapable(), "valid route after rejected probes");
    // Reuse the same Host object across resident, Case A, legacy, MIX and Basic probes.
    args.mValue = 16;
    args.kValue = 128;
    args.nValue = 512;
    for (uint32_t b : {32U, 128U}) {
        batch.batchA = batch.batchB = batch.batchC = batch.batchA3 = batch.batchB3 = b;
        Check(host.IsCapable() && host.DoOpTiling() == ge::GRAPH_SUCCESS, "full-input route lost");
        Check(host.GetTilingData(result) == ge::GRAPH_SUCCESS && result.tilingDataSize == 72 &&
                  host.GetTilingKey() == 258,
              "full-input extended ABI");
        auto t = std::static_pointer_cast<BatchMatMulV3IterBatchTilingData>(result.tilingData);
        Check(t->mode == 0 && t->kL1 == 0 && t->streamPanel == 0 && t->residentPrefetch == 0,
              "resident state leaked into full-input route");
        Check(t->basic.m == 16 && t->basic.k == 128 && t->basic.n == 512 && t->basic.b == b,
              "legacy prefix shape changed");
    }
    // Transposed, Basic API and MIX paths must still serialize the original 56-byte ABI.
    args.isATrans = true;
    Check(host.IsCapable() && host.DoOpTiling() == ge::GRAPH_SUCCESS &&
              host.GetTilingData(result) == ge::GRAPH_SUCCESS && result.tilingDataSize == 56 &&
              host.GetTilingKey() == 274,
          "transposed ABI changed");
    args.isATrans = false;
    args.isAvoidTensorApi = true;
    Check(host.IsCapable() && host.DoOpTiling() == ge::GRAPH_SUCCESS &&
              host.GetTilingData(result) == ge::GRAPH_SUCCESS && result.tilingDataSize == 56 &&
              host.GetTilingKey() == 257,
          "Basic ABI changed");
    args.isAvoidTensorApi = false;
    args.nValue = 511;
    Check(host.IsCapable() && host.DoOpTiling() == ge::GRAPH_SUCCESS &&
              host.GetTilingData(result) == ge::GRAPH_SUCCESS && result.tilingDataSize == 56 &&
              host.GetTilingKey() == 0x200102,
          "MIX ABI changed");
    args.mValue = 0;
    Check(!host.IsCapable() && host.DoOpTiling() == ge::GRAPH_FAILED && host.GetTilingData(result) == ge::GRAPH_FAILED,
          "stale full-input plan");
    std::cout << "PASS: actual Host eligibility, tiling key, serialization and stale-plan rejection.\n";
}
