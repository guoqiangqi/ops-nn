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
class HostTest : public BatchMatMulV3IterBatchCaseCTiling {
public:
    using BatchMatMulV3IterBatchCaseCTiling::BatchMatMulV3IterBatchCaseCTiling;
    using BatchMatMulV3IterBatchCaseCTiling::DoOpTiling;
    using BatchMatMulV3IterBatchCaseCTiling::GetNumBlocks;
    using BatchMatMulV3IterBatchCaseCTiling::GetTilingData;
    using BatchMatMulV3IterBatchCaseCTiling::GetTilingKey;
    using BatchMatMulV3IterBatchCaseCTiling::IsCapable;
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
            Check(host.GetTilingKey() == 0x802 && result.tilingDataSize == 84, "Host key/ABI mismatch");
            auto t = std::static_pointer_cast<BatchMatMulV3IterBatchCaseCTilingData>(result.tilingData);
            Check(t->batch == b && t->blocks == host.GetNumBlocks() && t->blocks == std::min(b, 32U),
                  "block dimension");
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
    std::cout << "PASS: actual Host eligibility, tiling key, serialization and stale-plan rejection.\n";
}
