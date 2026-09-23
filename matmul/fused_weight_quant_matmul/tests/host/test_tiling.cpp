/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cassert>
#include <iostream>
#include "base/context_builder/op_tiling_context_builder.h"
#include "../../op_host/fused_weight_quant_matmul_tiling.cpp"

void Run(bool nz, int64_t group, bool badBroadcast, bool quantOffset, bool badScale, bool valid,
         bool explicitNz = false)
{
    fe::PlatFormInfos platform;
    assert(platform.Init());
    std::map<std::string, std::string> intrinsics{{"Intrinsic_mmad", "f16,s8s4"}};
    std::map<std::string, std::string> soc{{"ai_core_cnt", "16"},
                                           {"cube_core_cnt", "16"},
                                           {"vector_core_cnt", "16"},
                                           {"core_type_list", "CubeCore,VectorCore"}};
    platform.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    platform.SetPlatformRes("SoCInfo", soc);
    platform.SetCoreNumByCoreType("AICore");
    gert::Tensor a, w, s, q, y;
    a.MutableOriginShape() = {2, 1, 35, 131};
    a.MutableStorageShape() = a.GetOriginShape();
    w.MutableOriginShape() = {badBroadcast ? 3 : 1, 3, 131, 17};
    w.MutableStorageShape() = nz ? gert::Shape{1, 3, 2, 9, 16, 16} : w.GetOriginShape();
    s.MutableOriginShape() = {badScale ? 8 : 7, 17};
    s.MutableStorageShape() = s.GetOriginShape();
    q.MutableOriginShape() = {1};
    q.MutableStorageShape() = q.GetOriginShape();
    y.MutableOriginShape() = {2, 3, 35, 17};
    y.MutableStorageShape() = y.GetOriginShape();
    a.SetDataType(ge::DT_FLOAT16);
    w.SetDataType(ge::DT_INT4);
    s.SetDataType(ge::DT_FLOAT);
    q.SetDataType(ge::DT_FLOAT);
    y.SetDataType(ge::DT_FLOAT16);
    for (auto t : {&a, &w, &s, &q, &y}) {
        t->SetOriginFormat(ge::FORMAT_ND);
        t->SetStorageFormat(ge::FORMAT_ND);
    }
    if (nz)
        w.SetStorageFormat(explicitNz ? ge::FORMAT_FRACTAL_NZ_C0_16 : ge::FORMAT_FRACTAL_NZ);
    std::vector<gert::Tensor*> inputs{&a, &w, &s};
    if (quantOffset)
        inputs.push_back(&q);
    uint32_t unusedCompileInfo = 0;
    auto workspace = gert::ContinuousVector::Create<size_t>(1);
    auto holder = gert::OpTilingContextBuilder()
                      .OpName("FusedWeightQuantMatmul")
                      .OpType("FusedWeightQuantMatmul")
                      .IOInstanceNum({1, 1, 1, 0, 0, uint32_t(quantOffset), 0}, {1})
                      .InputTensors(inputs)
                      .OutputTensors({&y})
                      .AppendAttr(false)
                      .AppendAttr(false)
                      .AppendAttr(group)
                      .AppendAttr(int64_t(-1))
                      .AppendAttr(ge::AscendString(""))
                      .Workspace(reinterpret_cast<const gert::ContinuousVector*>(workspace.get()))
                      .CompileInfo(&unusedCompileInfo)
                      .PlatformInfo(&platform)
                      .TilingDataSize(sizeof(FusedWeightQuantMatmul::TilingData))
                      .Build();
    auto ctx = holder.GetContext();
    assert(ctx);
    auto status = optiling::Tiling(ctx);
    assert((status == ge::GRAPH_SUCCESS) == valid);
    if (valid) {
        auto t = static_cast<const FusedWeightQuantMatmul::TilingData*>(ctx->GetRawTilingData()->GetData());
        assert(t->batchCount == 6 && t->groups == 7 && t->m == 35 && t->k == 131 && t->n == 17);
        assert(t->xBatchStrides[0] == 1 && t->xBatchStrides[1] == 0);
        assert(t->weightBatchStrides[0] == 0 && t->weightBatchStrides[1] == 1);
        assert(t->weightMatrixStride == (nz ? 4608 : 2227));
        assert(t->usedCoreNum == 12 && ctx->GetTilingKey() == 0);
    }
}
int main()
{
    Run(false, 19, false, false, false, true);
    Run(true, 19, false, false, false, true);
    Run(true, 19, false, false, false, true, true);
    Run(false, 0, false, false, false, false);
    Run(false, 131, false, false, false, false);
    Run(false, 19, true, false, false, false);
    Run(false, 19, false, true, false, false);
    Run(false, 19, false, false, true, false);
    std::cout << "PASS 8 real SDK tiling contexts with 16C:16V platform stub\n";
}
