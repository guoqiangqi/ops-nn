/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_conv2d_v2_ascendc_repo_extra_tiling.cpp
 * \brief conv2d_v2_base_tiling_repo.cpp 分支补测：与现有 repo tiling 用例(默认路径)互补，
 *        覆盖 SetUbTiling 的 C04/WeightUbTrans 分支、enlarge>0 的组卷积优化分支、
 *        DMA 降级路径(L1超限)、conv1d 特判路径与 iterateMNOrder=0 分支。
 *        框架复刻 test_conv2d_v2_ascendc_repo_tiling.cpp，PrepareKnowledge 扩充
 *        enlarge/isWeightUbTransFlag/multiNBL1/khL1/kwL1/innerBatch 字段解析。
 */

#include <iostream>
#include <vector>
#include <cstdio>
#include <map>
#include <sstream>
#include <string>
#include <nlohmann/json.hpp>
#include <gtest/gtest.h>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <unistd.h>

#include "log/log.h"
#include "array_ops.h"
#include "tests/ut/common/ut_op_util.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"

#include "runtime_kb_api.h"
#include "test_cube_util.h"
#include "../../../op_host/op_tiling/arch35/conv2d_v2_tuning_tiling.h"
#include "../../../op_host/op_tiling/arch35/conv2d_v2_base_tiling.h"
#include "../../../../common/op_host/op_tiling/arch35/conv_base.h"
#include "test_conv2d_v2_ascendc_utils_tiling.h"

using namespace std;
using namespace ge;
using namespace ut_util;
using namespace conv_tiling_utils;

namespace {
struct Conv2DTilingTestParamRepoExtra {
    string case_name;
    string op_type;
    string tiling_data;
    string info_dict;
};
} // namespace

Conv2DTilingTestParamRepoExtra repo_extra_params[] = {
    // C04路径：isC04Flag=1走SetUbTiling的C04分支(CalcC04UbLoadNsize)
    {"Conv2D_repo_extra_c04", "Conv2DV2",
     R"({"groups":1,"orgCi":4,"orgHi":56,"orgWi":56,"orgCo":128,"orgHo":56,"orgWo":56,"kernelH":3,"kernelW":3,
    "singleCoreCi":4,"singleCoreCo":128,"singleCoreHo":56,"singleCoreWo":56,"strideH":1,"strideW":1,"dilationH":1,
    "dilationW":1,"padTop":1,"padBottom":1,"padLeft":1,"padRight":1,"biasFullLoadFlag":1,"fixpParamsFullLoadFlag":1,
    "offsetx":0,"hf32Enable":0,"hf32TransMode":0,"isC04Flag":1,"roundMode":0,"batchDim":1,"hoDim":1,"woDim":1,
    "nDim":1,"groupDim":1,"mMode":0,"woL1":56,"woL0":56,"kAL1":36,"kBL1":36,"hoL1":56,"nBL1":128,"kL0":16,
    "nL0":128,"hoL0":56,"iterateMNOrder":1,"pBufferFlag":25})",
     R"({"aDtype":1,"bDtype":1,"cDtype":1,"biasDtype":1,"aShapeN":1,
    "aShapeH":56,"aShapeW":56,"bShapeN":128,"bShapeC":4,"bShapeH":3,"bShapeW":3,
    "cShapeH":56,"cShapeW":56,"aFormat":0,"bFormat":0,"cFormat":0,"groups":1,"strideH":1,"strideW":1,"dilationH":1,
    "dilationW":1,"padTop":1,"padBottom":1,"padLeft":1,"padRight":1,"biasFlag":true,"hf32Flag":false})"},
    // 权重UB搬运路径：isWeightUbTransFlag=1走GetWeightUBTiling分支
    {"Conv2D_repo_extra_weight_ub_trans", "Conv2DV2",
     R"({"groups":1,"orgCi":64,"orgHi":56,"orgWi":56,"orgCo":128,"orgHo":56,"orgWo":56,"kernelH":1,"kernelW":1,
    "singleCoreCi":64,"singleCoreCo":128,"singleCoreHo":56,"singleCoreWo":56,"strideH":1,"strideW":1,"dilationH":1,
    "dilationW":1,"padTop":0,"padBottom":0,"padLeft":0,"padRight":0,"biasFullLoadFlag":1,"fixpParamsFullLoadFlag":1,
    "offsetx":0,"hf32Enable":0,"hf32TransMode":0,"isC04Flag":0,"roundMode":0,"batchDim":1,"hoDim":1,"woDim":1,
    "nDim":1,"groupDim":1,"mMode":0,"woL1":56,"woL0":56,"kAL1":64,"kBL1":64,"hoL1":56,"nBL1":128,"kL0":16,
    "nL0":128,"hoL0":56,"iterateMNOrder":1,"pBufferFlag":25,"isWeightUbTransFlag":1})",
     R"({"aDtype":1,"bDtype":1,"cDtype":1,"biasDtype":1,"aShapeN":1,
    "aShapeH":56,"aShapeW":56,"bShapeN":128,"bShapeC":64,"bShapeH":1,"bShapeW":1,
    "cShapeH":56,"cShapeW":56,"aFormat":0,"bFormat":0,"cFormat":0,"groups":1,"strideH":1,"strideW":1,"dilationH":1,
    "dilationW":1,"padTop":0,"padBottom":0,"padLeft":0,"padRight":0,"biasFlag":false,"hf32Flag":false})"},
    // 组卷积优化：enlarge=2且groups=4，走TranslateApiTiling/TranslateRunInfo的enlarge分支
    {"Conv2D_repo_extra_enlarge_group", "Conv2DV2",
     R"({"groups":4,"orgCi":256,"orgHi":56,"orgWi":56,"orgCo":256,"orgHo":56,"orgWo":56,"kernelH":3,"kernelW":3,
    "singleCoreCi":64,"singleCoreCo":64,"singleCoreHo":56,"singleCoreWo":56,"strideH":1,"strideW":1,"dilationH":1,
    "dilationW":1,"padTop":1,"padBottom":1,"padLeft":1,"padRight":1,"biasFullLoadFlag":1,"fixpParamsFullLoadFlag":1,
    "offsetx":0,"hf32Enable":0,"hf32TransMode":0,"isC04Flag":0,"roundMode":0,"batchDim":1,"hoDim":1,"woDim":1,
    "nDim":1,"groupDim":1,"mMode":0,"woL1":56,"woL0":56,"kAL1":576,"kBL1":576,"hoL1":56,"nBL1":64,"kL0":16,
    "nL0":64,"hoL0":56,"iterateMNOrder":1,"pBufferFlag":25,"enlarge":2,"multiNBL1":1})",
     R"({"aDtype":1,"bDtype":1,"cDtype":1,"biasDtype":1,"aShapeN":1,
    "aShapeH":56,"aShapeW":56,"bShapeN":256,"bShapeC":64,"bShapeH":3,"bShapeW":3,
    "cShapeH":56,"cShapeW":56,"aFormat":0,"bFormat":0,"cFormat":0,"groups":4,"strideH":1,"strideW":1,"dilationH":1,
    "dilationW":1,"padTop":1,"padBottom":1,"padLeft":1,"padRight":1,"biasFlag":false,"hf32Flag":false})"},
    // DMA降级路径：超大kernel使L1超限，featureFlagInfo_=IS_DMA_FLAG，走khL1/kwL1与DMA UB分支
    {"Conv2D_repo_extra_dma", "Conv2DV2",
     R"({"groups":1,"orgCi":1024,"orgHi":8,"orgWi":8,"orgCo":64,"orgHo":8,"orgWo":8,"kernelH":7,"kernelW":7,
    "singleCoreCi":1024,"singleCoreCo":64,"singleCoreHo":8,"singleCoreWo":8,"strideH":1,"strideW":1,"dilationH":1,
    "dilationW":1,"padTop":0,"padBottom":0,"padLeft":0,"padRight":0,"biasFullLoadFlag":0,"fixpParamsFullLoadFlag":0,
    "offsetx":0,"hf32Enable":0,"hf32TransMode":0,"isC04Flag":0,"roundMode":0,"batchDim":1,"hoDim":1,"woDim":1,
    "nDim":1,"groupDim":1,"mMode":0,"woL1":8,"woL0":8,"kAL1":1024,"kBL1":1024,"hoL1":8,"nBL1":64,"kL0":16,
    "nL0":64,"hoL0":8,"iterateMNOrder":1,"pBufferFlag":9,"khL1":7,"kwL1":7,"multiNBL1":1})",
     R"({"aDtype":1,"bDtype":1,"cDtype":1,"biasDtype":1,"aShapeN":1,
    "aShapeH":8,"aShapeW":8,"bShapeN":64,"bShapeC":1024,"bShapeH":7,"bShapeW":7,
    "cShapeH":2,"cShapeW":2,"aFormat":0,"bFormat":0,"cFormat":0,"groups":1,"strideH":1,"strideW":1,"dilationH":1,
    "dilationW":1,"padTop":0,"padBottom":0,"padLeft":0,"padRight":0,"biasFlag":false,"hf32Flag":false})"},
    // conv1d特判路径：hi=1且kh=1且无H向pad，featureFlagInfo_=IS_CONV1D_FLAG
    {"Conv2D_repo_extra_conv1d", "Conv2DV2",
     R"({"groups":1,"orgCi":64,"orgHi":1,"orgWi":1024,"orgCo":64,"orgHo":1,"orgWo":1024,"kernelH":1,"kernelW":3,
    "singleCoreCi":64,"singleCoreCo":64,"singleCoreHo":1,"singleCoreWo":1024,"strideH":1,"strideW":1,"dilationH":1,
    "dilationW":1,"padTop":0,"padBottom":0,"padLeft":0,"padRight":0,"biasFullLoadFlag":1,"fixpParamsFullLoadFlag":1,
    "offsetx":0,"hf32Enable":0,"hf32TransMode":0,"isC04Flag":0,"roundMode":0,"batchDim":1,"hoDim":1,"woDim":16,
    "nDim":1,"groupDim":1,"mMode":0,"woL1":1024,"woL0":1024,"kAL1":192,"kBL1":192,"hoL1":1,"nBL1":64,"kL0":16,
    "nL0":64,"hoL0":1,"iterateMNOrder":1,"pBufferFlag":9})",
     R"({"aDtype":1,"bDtype":1,"cDtype":1,"biasDtype":1,"aShapeN":1,
    "aShapeH":1,"aShapeW":1024,"bShapeN":64,"bShapeC":64,"bShapeH":1,"bShapeW":3,
    "cShapeH":1,"cShapeW":1022,"aFormat":0,"bFormat":0,"cFormat":0,"groups":1,"strideH":1,"strideW":1,"dilationH":1,
    "dilationW":1,"padTop":0,"padBottom":0,"padLeft":0,"padRight":0,"biasFlag":true,"hf32Flag":false})"},
    // iterateMNOrder=0：GetOutputOrderVal走另一分支(mStep按hoL0对齐)
    {"Conv2D_repo_extra_mn_order_0", "Conv2DV2",
     R"({"groups":1,"orgCi":1280,"orgHi":32,"orgWi":32,"orgCo":1280,"orgHo":32,"orgWo":32,"kernelH":3,"kernelW":3,
    "singleCoreCi":1280,"singleCoreCo":80,"singleCoreHo":16,"singleCoreWo":32,"strideH":1,"strideW":1,"dilationH":1,
    "dilationW":1,"padTop":1,"padBottom":1,"padLeft":1,"padRight":1,"biasFullLoadFlag":1,"fixpParamsFullLoadFlag":1,
    "offsetx":0,"hf32Enable":0,"hf32TransMode":0,"isC04Flag":0,"roundMode":1,"batchDim":1,"hoDim":2,"woDim":1,
    "nDim":16,"groupDim":1,"mMode":0,"woL1":32,"woL0":32,"kAL1":576,"kBL1":576,"hoL1":16,"nBL1":80,"kL0":16,
    "nL0":80,"hoL0":16,"iterateMNOrder":0,"pBufferFlag":27})",
     R"({"aDtype":1,"bDtype":1, "cDtype":1,"biasDtype":1,"aShapeN":1,
    "aShapeH":32,"aShapeW":32,"bShapeN":1280,"bShapeC":1280,"bShapeH":3,"bShapeW":3,
    "cShapeH":32,"cShapeW":32,"aFormat":0,"bFormat":0,"cFormat":0,"groups":1,"strideH":1,"strideW":1,"dilationH":1,
    "dilationW":1,"padTop":1,"padBottom":1,"padLeft":1,"padRight":1,"biasFlag":true,"hf32Flag":false})"}};

class Conv2DTilingRepoExtra : public testing::TestWithParam<Conv2DTilingTestParamRepoExtra> {
protected:
    void SetUp() override
    {
        // repo命中机制：QueryBank按TUNE_BANK_PATH/{soc}/unified_bank/{soc}_{core}_AiCore_Conv2DV2_runtime_kb.json
        // 懒加载bank(见RuntimeBankManager::Query->InitAtcOpBank)；info_dict须与运行时InputArgs逐字段一致，
        // knowledge即TunnerTiling字段。测试内动态生成保证与用例参数严格一致。
        bankDir_ = "/tmp/ut_bank_conv2d_repo_extra_" + std::to_string(getpid());
        std::string bankSocDir = bankDir_ + "/Ascend950PR_9589/unified_bank";
        std::filesystem::create_directories(bankSocDir);
        std::string bankFile = bankSocDir + "/Ascend950PR_9589_32_AiCore_Conv2DV2_runtime_kb.json";
        std::ofstream ofs(bankFile, std::ios::trunc);
        ASSERT_TRUE(ofs.is_open());
        int32_t id = 0;
        for (const auto& param : repo_extra_params) {
            auto tilingJ = nlohmann::json::parse(param.tiling_data);
            auto infoJ = nlohmann::json::parse(param.info_dict);
            // bank key序列化字段全量补齐(见DECLARE_STRUCT_RELATE_WITH_OP_V2(Conv2DV2,...)的
            // reserverdParam1~6)，缺字段时loadFunc反序列化失败
            for (const char* reserved : {"reserverdParam1", "reserverdParam2", "reserverdParam3", "reserverdParam4",
                                         "reserverdParam5", "reserverdParam6"}) {
                if (!infoJ.contains(reserved)) {
                    infoJ[reserved] = 0;
                }
            }
            nlohmann::json rec;
            rec["id"] = id++;
            rec["info_dict"] = infoJ;
            rec["knowledge"] = tilingJ;
            rec["op"] = "Conv2DV2";
            rec["version"] = 0;
            ofs << rec.dump() << "\n";
        }
        ofs.close();
        setenv("TUNE_BANK_PATH", bankDir_.c_str(), 1);
    }

    void TearDown() override { unsetenv("TUNE_BANK_PATH"); }

    static void TearDownTestCase() {}

    std::string bankDir_;

    // 扩充版knowledge解析：在现有字段基础上补 enlarge/isWeightUbTransFlag/multiNBL1/khL1/kwL1/innerBatch
    void PrepareKnowledge(tuningtiling::Conv2DV2TunnerTiling& knowledge, const string& tilingData)
    {
        auto j = nlohmann::json::parse(tilingData);
        knowledge.groups = j["groups"];
        knowledge.orgCi = j["orgCi"];
        knowledge.orgHi = j["orgHi"];
        knowledge.orgWi = j["orgWi"];
        knowledge.orgCo = j["orgCo"];
        knowledge.orgHo = j["orgHo"];
        knowledge.orgWo = j["orgWo"];
        knowledge.kernelH = j["kernelH"];
        knowledge.kernelW = j["kernelW"];
        knowledge.singleCoreCi = j["singleCoreCi"];
        knowledge.singleCoreCo = j["singleCoreCo"];
        knowledge.singleCoreHo = j["singleCoreHo"];
        knowledge.singleCoreWo = j["singleCoreWo"];
        knowledge.hoL1 = j["hoL1"];
        knowledge.woL1 = j["woL1"];
        knowledge.kAL1 = j["kAL1"];
        knowledge.kBL1 = j["kBL1"];
        knowledge.hoL0 = j["hoL0"];
        knowledge.woL0 = j["woL0"];
        knowledge.kL0 = j["kL0"];
        knowledge.nL0 = j["nL0"];
        knowledge.pBufferFlag = j["pBufferFlag"];
        knowledge.nBL1 = j["nBL1"];
        knowledge.strideH = j["strideH"];
        knowledge.strideW = j["strideW"];
        knowledge.dilationH = j["dilationH"];
        knowledge.dilationW = j["dilationW"];
        knowledge.padTop = j["padTop"];
        knowledge.padBottom = j["padBottom"];
        knowledge.padLeft = j["padLeft"];
        knowledge.padRight = j["padRight"];
        knowledge.iterateMNOrder = j["iterateMNOrder"];
        knowledge.biasFullLoadFlag = j["biasFullLoadFlag"];
        knowledge.fixpParamsFullLoadFlag = j["fixpParamsFullLoadFlag"];
        knowledge.offsetx = j["offsetx"];
        knowledge.hf32Enable = j["hf32Enable"];
        knowledge.hf32TransMode = j["hf32TransMode"];
        knowledge.isC04Flag = j["isC04Flag"];
        knowledge.roundMode = j["roundMode"];
        knowledge.batchDim = j["batchDim"];
        knowledge.hoDim = j["hoDim"];
        knowledge.nDim = j["nDim"];
        knowledge.groupDim = j["groupDim"];
        knowledge.mMode = j["mMode"];
        knowledge.enlarge = j.value("enlarge", 0);
        knowledge.isWeightUbTransFlag = j.value("isWeightUbTransFlag", 0);
        knowledge.multiNBL1 = j.value("multiNBL1", 1);
        knowledge.khL1 = j.value("khL1", 0);
        knowledge.kwL1 = j.value("kwL1", 0);
        knowledge.innerBatch = j.value("innerBatch", 1);
    }

    void PrepareInfoDict(nlohmann::json& infoDict, const string& info) { infoDict = nlohmann::json::parse(info); }
};

TEST_P(Conv2DTilingRepoExtra, general_cases_repo_extra)
{
    auto param = GetParam();
    tuningtiling::Conv2DV2TunnerTiling conv2d_knowledge;
    PrepareKnowledge(conv2d_knowledge, param.tiling_data);
    nlohmann::json conv2d_info_dict;
    PrepareInfoDict(conv2d_info_dict, param.info_dict);

    const char* optype = "Conv2DV2";
    std::shared_ptr<tuningtiling::Conv2DV2InputArgs> conv2DInput = std::make_shared<tuningtiling::Conv2DV2InputArgs>();
    conv2DInput->aDtype = static_cast<ge::DataType>(conv2d_info_dict["aDtype"].get<int32_t>());
    conv2DInput->bDtype = static_cast<ge::DataType>(conv2d_info_dict["bDtype"].get<int32_t>());
    conv2DInput->cDtype = static_cast<ge::DataType>(conv2d_info_dict["cDtype"].get<int32_t>());
    conv2DInput->biasDtype = static_cast<ge::DataType>(conv2d_info_dict["biasDtype"].get<int32_t>());
    conv2DInput->aShapeN = conv2d_info_dict["aShapeN"];
    conv2DInput->aShapeH = conv2d_info_dict["aShapeH"];
    conv2DInput->aShapeW = conv2d_info_dict["aShapeW"];
    conv2DInput->bShapeN = conv2d_info_dict["bShapeN"];
    conv2DInput->bShapeC = conv2d_info_dict["bShapeC"];
    conv2DInput->bShapeH = conv2d_info_dict["bShapeH"];
    conv2DInput->bShapeW = conv2d_info_dict["bShapeW"];
    conv2DInput->cShapeH = conv2d_info_dict["cShapeH"];
    conv2DInput->cShapeW = conv2d_info_dict["cShapeW"];
    conv2DInput->strideH = conv2d_info_dict["strideH"];
    conv2DInput->strideW = conv2d_info_dict["strideW"];
    conv2DInput->dilationH = conv2d_info_dict["dilationH"];
    conv2DInput->dilationW = conv2d_info_dict["dilationW"];
    conv2DInput->padTop = conv2d_info_dict["padTop"];
    conv2DInput->padBottom = conv2d_info_dict["padBottom"];
    conv2DInput->padLeft = conv2d_info_dict["padLeft"];
    conv2DInput->padRight = conv2d_info_dict["padRight"];
    conv2DInput->biasFlag = conv2d_info_dict["biasFlag"];
    conv2DInput->hf32Flag = conv2d_info_dict["hf32Flag"];

    tuningtiling::TuningTilingDefPtr tiling = tuningtiling::TuningTilingClassFactory::CreateTilingDataInstance(optype);
    nlohmann::json a;
    conv2d_knowledge.ToJson(a);
    tiling->FromJson(a);

    int64_t fmapC = conv2d_info_dict["bShapeC"].get<int64_t>() *
                    (conv2d_info_dict.contains("groups") ? conv2d_info_dict["groups"].get<int64_t>() : 1);
    gert::StorageShape featuremap = {
        {conv2d_info_dict["aShapeN"], fmapC, conv2d_info_dict["aShapeH"], conv2d_info_dict["aShapeW"]},
        {conv2d_info_dict["aShapeN"], fmapC, conv2d_info_dict["aShapeH"], conv2d_info_dict["aShapeW"]}};
    gert::StorageShape weight = {{conv2d_info_dict["bShapeN"], conv2d_info_dict["bShapeC"], conv2d_info_dict["bShapeH"],
                                  conv2d_info_dict["bShapeW"]},
                                 {conv2d_info_dict["bShapeN"], conv2d_info_dict["bShapeC"], conv2d_info_dict["bShapeH"],
                                  conv2d_info_dict["bShapeW"]}};
    gert::StorageShape bias = {{conv2d_info_dict["bShapeN"]}, {conv2d_info_dict["bShapeN"]}};
    gert::StorageShape offset_w;
    gert::StorageShape output = {{conv2d_info_dict["aShapeN"], conv2d_info_dict["bShapeN"], conv2d_info_dict["cShapeH"],
                                  conv2d_info_dict["cShapeW"]},
                                 {conv2d_info_dict["aShapeN"], conv2d_info_dict["bShapeN"], conv2d_info_dict["cShapeH"],
                                  conv2d_info_dict["cShapeW"]}};
    std::vector<void*> input_shape_ref;
    bool hasBias = conv2d_info_dict["biasFlag"];
    if (hasBias) {
        input_shape_ref = {&featuremap, &weight, &bias, nullptr};
    } else {
        input_shape_ref = {&featuremap, &weight, nullptr, nullptr};
    }
    std::vector<void*> output_shapes_ref = {&output};
    std::vector<int64_t> strides = {1, 1, conv2d_info_dict["strideH"], conv2d_info_dict["strideW"]};
    std::vector<int64_t> pads = {conv2d_info_dict["padTop"], conv2d_info_dict["padBottom"], conv2d_info_dict["padLeft"],
                                 conv2d_info_dict["padRight"]};
    std::vector<int64_t> dilations = {1, 1, conv2d_info_dict["dilationH"], conv2d_info_dict["dilationW"]};

    std::string op_type = param.op_type;
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    string compile_info_string = R"({"hardware_info":
      {"BT_SIZE": 4096, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false,
       "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true,
       "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 253952,
       "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "FB_SIZE": 4096,
       "BT_SIZE": 4096, "L0C_SIZE": 262144, "CORE_NUM": 32, "cube_core_cnt": 32, "vector_core_cnt": 64,
       "core_type_list": "CubeCore,VectorCore"}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    map<string, string> soc_version_infos = {{"NpuArch", "3510"}};
    aicore_spec.insert({"fb0_size", "4096"});
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::conv_ops_tiling::ConvTilingParseInfo compile_info;
    compile_info.aicoreNum = AIC_NUM;
    compile_info.socVersion = "Ascend950PR_9589";
    compile_info.shortSocVersion = "Ascend950";

    auto tilingDataPtr = gert::TilingData::CreateCap(MEM_SIZE_1K);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(MEM_SIZE_1K);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes(input_shape_ref)
                      .OutputShapes(output_shapes_ref)
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, static_cast<ge::DataType>(conv2d_info_dict["aDtype"].get<int32_t>()),
                                   ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, static_cast<ge::DataType>(conv2d_info_dict["bDtype"].get<int32_t>()),
                                   ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, static_cast<ge::DataType>(conv2d_info_dict["biasDtype"].get<int32_t>()),
                                   ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, static_cast<ge::DataType>(conv2d_info_dict["aDtype"].get<int32_t>()),
                                   ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, static_cast<ge::DataType>(conv2d_info_dict["cDtype"].get<int32_t>()),
                                    ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeAttrs({{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(pads)},
                                  {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilations)},
                                  {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(conv2d_info_dict["groups"])},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
                                  {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"pad_mode", Ops::NN::AnyValue::CreateFrom<std::string>("SPECIFIC")},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(tilingDataPtr.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

INSTANTIATE_TEST_CASE_P(Conv2DV2, Conv2DTilingRepoExtra, testing::ValuesIn(repo_extra_params));
