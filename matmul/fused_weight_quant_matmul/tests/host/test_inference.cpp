/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Standalone SDK-context test. Includes the production implementation so the
// exact callbacks can be exercised without installing a custom OPP package.
#include <cassert>
#include <iostream>
#include "base/context_builder/op_infer_shape_context_builder.h"
#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "base/context_builder/op_infer_shape_range_context_builder.h"
#include "../../op_host/fused_weight_quant_matmul_infershape.cpp"

void ShapeCase(gert::Shape a, gert::Shape b, bool tx, bool tw, int64_t group, gert::Shape expected, bool valid = true,
               ge::Format weightOrigin = ge::FORMAT_ND, gert::Shape scaleShape = {})
{
    gert::Tensor at, bt, scale;
    at.MutableOriginShape() = a;
    at.MutableStorageShape() = a;
    bt.MutableOriginShape() = b;
    bt.MutableStorageShape() = b;
    bt.SetOriginFormat(weightOrigin);
    bt.SetStorageFormat(weightOrigin);
    scale.MutableOriginShape() = scaleShape;
    scale.MutableStorageShape() = scaleShape;
    at.SetDataType(ge::DT_FLOAT16);
    bt.SetDataType(ge::DT_INT4);
    scale.SetDataType(ge::DT_FLOAT);
    auto holder = gert::OpInferShapeContextBuilder()
                      .OpName("FusedWeightQuantMatmul")
                      .OpType("FusedWeightQuantMatmul")
                      .IOInstanceNum({1, 1, 1, 0, 0, 0, 0}, {1})
                      .InputTensors({&at, &bt, &scale})
                      .OutputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .AppendAttr(tx)
                      .AppendAttr(tw)
                      .AppendAttr(group)
                      .AppendAttr(int64_t(-1))
                      .AppendAttr(ge::AscendString(""))
                      .Build();
    auto ctx = holder.GetContext();
    assert(ctx);
    assert((InferShape(ctx) == ge::GRAPH_SUCCESS) == valid);
    if (valid)
        assert(*ctx->GetOutputShape(0) == expected);
}
void DtypeCase(bool quant, bool offset, int64_t dtype, bool valid)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpName("FusedWeightQuantMatmul")
        .OpType("FusedWeightQuantMatmul")
        .IOInstanceNum({1, 1, 1, 0, uint32_t(quant), uint32_t(offset), 0}, {1})
        .InputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .InputTensorDesc(1, ge::DT_INT4, ge::FORMAT_ND, ge::FORMAT_ND)
        .InputTensorDesc(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND)
        .AppendAttr(false)
        .AppendAttr(false)
        .AppendAttr(int64_t(3))
        .AppendAttr(dtype)
        .AppendAttr(ge::AscendString(""));
    if (quant)
        builder.InputTensorDesc(3, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND);
    if (offset)
        builder.InputTensorDesc(quant ? 4 : 3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto ctx = holder.GetContext();
    assert(ctx);
    assert((InferDtype(ctx) == ge::GRAPH_SUCCESS) == valid);
    if (valid)
        assert(ctx->GetOutputDataType(0) == (quant ? ge::DT_INT8 : ge::DT_FLOAT16));
}
void RangeCase(bool nz, bool tw)
{
    gert::Tensor amin, amax, bmin, bmax, smin, smax;
    auto set = [](gert::Tensor& t, gert::Shape shape, ge::DataType dtype, ge::Format format) {
        t.MutableOriginShape() = shape;
        t.MutableStorageShape() = shape;
        t.SetDataType(dtype);
        t.SetOriginFormat(ge::FORMAT_ND);
        t.SetStorageFormat(format);
    };
    set(amin, {2, 1, 37, 2}, ge::DT_FLOAT16, ge::FORMAT_ND);
    set(amax, {2, 1, 54, 3}, ge::DT_FLOAT16, ge::FORMAT_ND);
    set(bmin, nz ? gert::Shape{1, 3, 2, 3, 16, 16} : gert::Shape{1, 3, 37, 19}, ge::DT_INT4,
        nz ? ge::FORMAT_FRACTAL_NZ_C0_16 : ge::FORMAT_ND);
    set(bmax, nz ? gert::Shape{1, 3, 2, 4, 16, 16} : gert::Shape{1, 3, 54, 22}, ge::DT_INT4,
        nz ? ge::FORMAT_FRACTAL_NZ_C0_16 : ge::FORMAT_ND);
    set(smin, tw ? gert::Shape{19, 6} : gert::Shape{6, 19}, ge::DT_FLOAT, ge::FORMAT_ND);
    set(smax, tw ? gert::Shape{22, 8} : gert::Shape{8, 22}, ge::DT_FLOAT, ge::FORMAT_ND);
    gert::Range<gert::Tensor> ar(&amin, &amax), br(&bmin, &bmax), sr(&smin, &smax);
    auto holder = gert::OpInferShapeRangeContextBuilder()
                      .OpName("FusedWeightQuantMatmul")
                      .OpType("FusedWeightQuantMatmul")
                      .IOInstanceNum({1, 1, 1, 0, 0, 0, 0}, {1})
                      .InputTensorsRange({&ar, &br, &sr})
                      .OutputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .AppendAttr(true)
                      .AppendAttr(tw)
                      .AppendAttr(int64_t(7))
                      .AppendAttr(int64_t(-1))
                      .AppendAttr(ge::AscendString(""))
                      .Build();
    auto ctx = holder.GetContext();
    assert(ctx);
    assert(InferRange(ctx) == ge::GRAPH_SUCCESS);
    assert(*ctx->GetOutputShapeRange(0)->GetMin() == (gert::Shape{2, 3, 2, 19}));
    assert(*ctx->GetOutputShapeRange(0)->GetMax() == (gert::Shape{2, 3, 3, 22}));
}
int main()
{
    ShapeCase({2, 1, 35, 131}, {1, 3, 131, 17}, false, false, 19, {2, 3, 35, 17});
    ShapeCase({131, 35}, {17, 131}, true, true, 3, {35, 17});
    ShapeCase({-1, 35, 131}, {3, 131, 17}, false, false, 7, {3, 35, 17});
    ShapeCase({-2}, {131, 17}, false, false, 7, {-2});
    ShapeCase({35, 131}, {131, 17}, false, false, 131, {}, false);
    ShapeCase({2, 35, 131}, {3, 131, 17}, false, false, 7, {}, false);
    ShapeCase({129, 131}, {131, 17}, false, false, 7, {}, false);
    ShapeCase({35, 131}, {130, 17}, false, false, 7, {}, false);
    ShapeCase({35, 131}, {131, 0}, false, false, 7, {}, false);
    DtypeCase(false, false, -1, true);
    DtypeCase(false, false, 1, true);
    DtypeCase(true, false, -1, true);
    DtypeCase(true, false, 2, true);
    DtypeCase(false, false, 2, false);
    DtypeCase(true, false, 1, false);
    DtypeCase(true, true, 2, false);
    DtypeCase(false, true, -1, false);
    RangeCase(false, false);
    RangeCase(true, false);
    RangeCase(true, true);
    std::cout << "PASS 20 real SDK inference contexts\n";
}
