/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software and you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

class MaskedFillRangeTiling : public testing::Test {
public:
    static void SetUpTestCase() { cout << "MaskedFillRangeTiling SetUp" << endl; }
    static void TearDownTestCase() { cout << "MaskedFillRangeTiling TearDown" << endl; }
};

struct MaskedFillRangeCompileInfo {};

// 属性构造辅助：axis 必填
static vector<gert::AttrPara> MakeAxisAttr(int64_t axis)
{
    gert::AttrPara attrPara;
    attrPara.name = "axis";
    attrPara.attrType = ge::DT_INT64;
    attrPara.values = {axis};
    return {attrPara};
}

// 2D [4,8] fp32，num=2、B=4：Win=1（rounds*batches=8<=64），blockDim=min(core,4)
TEST_F(MaskedFillRangeTiling, basic_2d_fp32)
{
    MaskedFillRangeCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MaskedFillRange",
                                              {
                                                  {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 4}, {2, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2, 4}, {2, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              MakeAxisAttr(-1), &compileInfo, 16, 262144, 4096);
    // TilingKey = Dtype(0=FP32, bit1-0) + Win(1, bit2) = 0b100 = 4
    uint64_t expectTilingKey = 4;
    // TilingData: rows cols rounds batches repeat chanD chanB
    string expectTilingData = "4 8 2 4 1 1 1 ";
    vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 3D [2,7,5] fp32 axis=1（通道填充扁平化）：rows=N=2, cols=C*D=35,
// rounds=num=2、batches=B=2（与普通路径语义一致，不折叠）, repeat=2,
// chanD=D=5, chanB=B=2（kernel 内层遍历全部窗口）；rounds*batches=4<=64
// 且 fp32 -> Win=1，key=4
TEST_F(MaskedFillRangeTiling, three_d_axis1_channel_flatten)
{
    MaskedFillRangeCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MaskedFillRange",
                                              {
                                                  {{{2, 7, 5}, {2, 7, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 7, 5}, {2, 7, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              MakeAxisAttr(1), &compileInfo, 16, 262144, 4096);
    uint64_t expectTilingKey = 4; // Dtype=0(FP32), Win=1
    string expectTilingData = "2 35 2 2 2 5 2 ";
    vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 3D [16,32,5] fp16 axis=2：rows=512, repeat=32, batches=16；Win=0（fp16），key=Dtype1
TEST_F(MaskedFillRangeTiling, three_d_fp16_last_axis)
{
    MaskedFillRangeCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MaskedFillRange",
                                              {
                                                  {{{16, 32, 5}, {16, 32, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{2, 16}, {2, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2, 16}, {2, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2}, {2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 32, 5}, {16, 32, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              MakeAxisAttr(2), &compileInfo, 16, 262144, 4096);
    uint64_t expectTilingKey = 1; // Dtype=1(FP16), Win=0
    string expectTilingData = "512 5 2 16 32 1 1 ";
    vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// int8：Dtype=3，Win=0
TEST_F(MaskedFillRangeTiling, int8_key)
{
    MaskedFillRangeCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MaskedFillRange",
                                              {
                                                  {{{8, 64}, {8, 64}}, ge::DT_INT8, ge::FORMAT_ND},
                                                  {{{2, 8}, {2, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2, 8}, {2, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2}, {2}}, ge::DT_INT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{8, 64}, {8, 64}}, ge::DT_INT8, ge::FORMAT_ND},
                                              },
                                              MakeAxisAttr(-1), &compileInfo, 16, 262144, 4096);
    uint64_t expectTilingKey = 3;
    string expectTilingData = "8 64 2 8 1 1 1 ";
    vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// int32：Dtype=2，rounds*batches=16<=64 -> Win=1，key = 2 | (1<<2) = 6
TEST_F(MaskedFillRangeTiling, int32_win1_key)
{
    MaskedFillRangeCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MaskedFillRange",
                                              {
                                                  {{{8, 64}, {8, 64}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2, 8}, {2, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2, 8}, {2, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{8, 64}, {8, 64}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              MakeAxisAttr(-1), &compileInfo, 16, 262144, 4096);
    uint64_t expectTilingKey = 6;
    string expectTilingData = "8 64 2 8 1 1 1 ";
    vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// fp32 但 rounds*batches>64：退到 Win=0，key = 0
TEST_F(MaskedFillRangeTiling, fp32_large_meta_win0)
{
    MaskedFillRangeCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MaskedFillRange",
                                              {
                                                  {{{100, 64}, {100, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 100}, {2, 100}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2, 100}, {2, 100}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{100, 64}, {100, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              MakeAxisAttr(-1), &compileInfo, 16, 262144, 4096);
    uint64_t expectTilingKey = 0; // Dtype=0, Win=0（rounds*batches=200>64）
    string expectTilingData = "100 64 2 100 1 1 1 ";
    vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 1D：rows=1、batches=min(B,1)
TEST_F(MaskedFillRangeTiling, one_d)
{
    MaskedFillRangeCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MaskedFillRange",
                                              {
                                                  {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{4, 1}, {4, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{4, 1}, {4, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              MakeAxisAttr(0), &compileInfo, 16, 262144, 4096);
    uint64_t expectTilingKey = 0; // rounds*batches=4<=64 但 1D 走 fp32 -> Win=1? 4<=64 => Win=1
    expectTilingKey = 4;
    string expectTilingData = "1 1024 4 1 1 1 1 ";
    vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// dtype 不一致（value 为 int32 而 x 为 float）：拒绝
TEST_F(MaskedFillRangeTiling, value_dtype_mismatch)
{
    MaskedFillRangeCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MaskedFillRange",
                                              {
                                                  {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 4}, {2, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2, 4}, {2, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              MakeAxisAttr(-1), &compileInfo, 16, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// start/end 非同形：拒绝
TEST_F(MaskedFillRangeTiling, start_end_shape_mismatch)
{
    MaskedFillRangeCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MaskedFillRange",
                                              {
                                                  {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 4}, {2, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2, 8}, {2, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              MakeAxisAttr(-1), &compileInfo, 16, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// axis 越界：拒绝
TEST_F(MaskedFillRangeTiling, axis_out_of_range)
{
    MaskedFillRangeCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MaskedFillRange",
                                              {
                                                  {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 4}, {2, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2, 4}, {2, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              MakeAxisAttr(2), &compileInfo, 16, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// 负 axis 归一化（axis=-dim 合法，修复老实现 abs 误杀缺陷）
TEST_F(MaskedFillRangeTiling, negative_axis_full_range)
{
    MaskedFillRangeCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MaskedFillRange",
                                              {
                                                  {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 4}, {2, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2, 4}, {2, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              MakeAxisAttr(-2), &compileInfo, 16, 262144, 4096);
    uint64_t expectTilingKey = 4;
    string expectTilingData = "4 8 2 4 1 1 1 ";
    vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 4D 不支持：拒绝
TEST_F(MaskedFillRangeTiling, four_d_rejected)
{
    MaskedFillRangeCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MaskedFillRange",
                                              {
                                                  {{{2, 2, 2, 2}, {2, 2, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 2, 2, 2}, {2, 2, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              MakeAxisAttr(-1), &compileInfo, 16, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}
