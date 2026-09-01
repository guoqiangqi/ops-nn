/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <iostream>
#include <fstream>
#include "kernel_run_context_facker.h"
#include "configuration.h"
#include "system_utils.h"
#include "runtime_bank_manager.h"
#include "rnn_tuning_tiling.h"
#include "runtime_kb_api.h"

namespace RuntimeKb {
static std::string GetTestSuiteName()
{
    const testing::TestInfo* const test_info = testing::UnitTest::GetInstance()->current_test_info();
    return std::string(test_info->test_suite_name());
}
static std::string GetTestCaseName()
{
    const testing::TestInfo* const test_info = testing::UnitTest::GetInstance()->current_test_info();
    return std::string(test_info->name());
}
class test_kb_api : public testing::Test {
protected:
    void SetUp() { PrepareTest(); }

    void TearDown() { unsetenv("TUNE_BANK_PATH"); }
    static void TearDownTestCase() { Configuration::Instance().Finalize(); }
    void PrepareTest()
    {
        rnn_tiling.scheduleId = 0;
        rnn_tiling.mmTiling.batchDim = 1;
        rnn_tiling.mmTiling.mDim = 2;
        rnn_tiling.mmTiling.nDim = 3;
        rnn_tiling.mmTiling.kDim = 4;
        rnn_tiling.mmTiling.baseM = 5;
        rnn_tiling.mmTiling.baseN = 6;
        rnn_tiling.mmTiling.baseK = 7;
        rnn_tiling.mmTiling.dbAFlag = 0;
        rnn_tiling.mmTiling.dbBFlag = 0;
        rnn_tiling.mmTiling.dbCFlag = 0;
        rnn_tiling.mmTiling.iterateOrder = 1;
    }
    std::string bank_path;
    const char* optype = "DynamicRNN";
    gert::TilingContext* context = nullptr;
    tuningtiling::DynamicRnnTunnerTiling rnn_tiling;
};

TEST_F(test_kb_api, runtimekb_atc_query_failed_test)
{
    // prepare test op tiling
    Configuration::Instance().Finalize();
    bank_path = "/tmp/faker/" + GetTestSuiteName() + "/" + GetTestCaseName();
    setenv("ASCEND_CACHE_PATH", bank_path.c_str(), 1);
    auto ret = SystemUtils::CreateMultiDirectory(bank_path);
    PlatformInfo plat;
    plat.soc_version = "Ascend710";
    plat.core_num = 20;
    struct input_args {
        int64_t a_shape = 0;
        int64_t b_shape = 1;
    } matmul_args;
    tuningtiling::TuningTilingDefPtr test = nullptr;
    ret = RuntimeBankManager::Instance().Query(&matmul_args, sizeof(matmul_args), "Matmul", plat, test);
    EXPECT_TRUE(ret != SUCCESS);
    unsetenv("ASCEND_CACHE_PATH");
}

TEST_F(test_kb_api, runtimekb_aoe_init_fail_test)
{
    Configuration::Instance().Finalize();
    bank_path = "/tmp/faker/" + GetTestSuiteName() + "/" + GetTestCaseName();
    setenv("TUNE_BANK_PATH", bank_path.c_str(), 1);
    PlatformInfo plat;
    plat.soc_version = "Ascend710";
    plat.core_num = 20;
    const std::set<std::string> kOpWhiteLists{"DynamicRNN",           "MatMulV2",          "Conv2DBackpropInput",
                                              "Conv2DBackpropFilter", "Conv2DTranspose",   "Conv3DBackpropInput",
                                              "Conv3DTranspose",      "BatchMatmulFixpipe"};
    auto ret = RuntimeBankManager::Instance().InitAoeOpBank(plat, kOpWhiteLists);
    EXPECT_TRUE(ret != SUCCESS);
}

TEST_F(test_kb_api, runtimekb_aoe_init_ascend_cache_path_fail_test)
{
    Configuration::Instance().Finalize();
    bank_path = "/tmp/faker/" + GetTestSuiteName() + "/" + GetTestCaseName();
    setenv("ASCEND_CACHE_PATH", bank_path.c_str(), 1);
    auto ret = Configuration::Instance().Initialize();
    EXPECT_TRUE(ret != SUCCESS);
    unsetenv("ASCEND_CACHE_PATH");
}

TEST_F(test_kb_api, runtimekb_aoe_init_ascend_cache_path_success_test)
{
    Configuration::Instance().Finalize();
    bank_path = "/tmp/faker/" + GetTestSuiteName() + "/" + GetTestCaseName();
    setenv("ASCEND_CACHE_PATH", bank_path.c_str(), 1);
    auto ret = SystemUtils::CreateMultiDirectory(bank_path);
    EXPECT_EQ(ret, SUCCESS);
    ret = Configuration::Instance().Initialize();
    EXPECT_TRUE(ret == SUCCESS);
    unsetenv("ASCEND_CACHE_PATH");
}

TEST_F(test_kb_api, runtimekb_init_aoe_success_test)
{
    Configuration::Instance().Finalize();
    bank_path = "/tmp/" + GetTestSuiteName() + "/" + GetTestCaseName();
    setenv("ASCEND_CACHE_PATH", bank_path.c_str(), 1);
    auto ret = SystemUtils::CreateMultiDirectory(bank_path);
    EXPECT_EQ(ret, SUCCESS);
    PlatformInfo plat;
    plat.soc_version = "Ascend710";
    plat.core_num = 20;
    const std::set<std::string> kOpWhiteLists{"DynamicRNN",           "MatMulV2",          "Conv2DBackpropInput",
                                              "Conv2DBackpropFilter", "Conv2DTranspose",   "Conv3DBackpropInput",
                                              "Conv3DTranspose",      "BatchMatmulFixpipe"};
    ret = RuntimeBankManager::Instance().InitAoeOpBank(plat, kOpWhiteLists);
    EXPECT_EQ(ret, SUCCESS);
    unsetenv("ASCEND_CACHE_PATH");
}

TEST_F(test_kb_api, runtimekb_aoe_test)
{
    Configuration::Instance().Finalize();
    bank_path = "/tmp/" + GetTestSuiteName() + "/" + GetTestCaseName();
    setenv("TUNE_BANK_PATH", bank_path.c_str(), 1);
    auto ret = SystemUtils::CreateMultiDirectory(bank_path);
    EXPECT_EQ(ret, SUCCESS);
    PlatformInfo plat;
    plat.soc_version = "Ascend710";
    plat.core_num = 20;
    const std::set<std::string> kOpWhiteLists{"DynamicRNN",           "MatMulV2",          "Conv2DBackpropInput",
                                              "Conv2DBackpropFilter", "Conv2DTranspose",   "Conv3DBackpropInput",
                                              "Conv3DTranspose",      "BatchMatmulFixpipe"};
    ret = RuntimeBankManager::Instance().InitAoeOpBank(plat, kOpWhiteLists);
    EXPECT_EQ(ret, SUCCESS);
    tuningtiling::TuningTilingDefPtr test = nullptr;
    gert::StorageShape xShape = {{1, 32, 16, 16}, {1, 2, 16, 16, 16}};
    gert::StorageShape filterShape = {{64, 32, 3, 3}, {16, 4, 16, 16}};
    gert::StorageShape biasShape = {{128}, {8, 16}};
    gert::StorageShape yShape = {{1, 64, 16, 16}, {1, 4, 16, 16, 16}};
    auto tilingData = gert::TilingData::CreateCap(2048);
    static auto holder = gert::TilingContextFaker()
                             .SetOpType(optype)
                             .NodeIoNum(3, 1)
                             .IrInstanceNum({3, 1})
                             .InputShapes({&xShape, &filterShape, &biasShape})
                             .OutputShapes({&yShape})
                             .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NC1HWC0)
                             .NodeInputTd(1, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_FRACTAL_Z)
                             .NodeInputTd(2, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NC1HWC0)
                             .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NC1HWC0)
                             .TilingData(tilingData.get())
                             .Build();
    context = holder.GetContext<gert::TilingContext>();
    ret = RuntimeBankManager::Instance().Query(nullptr, "error", plat, test);
    EXPECT_TRUE(ret != SUCCESS);
    ret = RuntimeBankManager::Instance().Query(context, "error", plat, test);
    EXPECT_TRUE(ret != SUCCESS);
    ret = RuntimeBankManager::Instance().Query(context, optype, plat, test);
    EXPECT_TRUE(ret != SUCCESS);
    nlohmann::json a;
    rnn_tiling.ToJson(a);
    ret = RuntimeBankManager::Instance().SetTuningTiling(context, optype, a.dump());
    EXPECT_EQ(ret, SUCCESS);
    ret = RuntimeBankManager::Instance().Query(context, optype, plat, test);
    EXPECT_EQ(ret, SUCCESS);
}

TEST_F(test_kb_api, runtimekb_aoe_test_aoe)
{
    Configuration::Instance().Finalize();
    bank_path = "/tmp/" + GetTestSuiteName() + "/" + GetTestCaseName();
    setenv("TUNE_BANK_PATH", bank_path.c_str(), 1);
    auto ret = SystemUtils::CreateMultiDirectory(bank_path);
    EXPECT_EQ(ret, SUCCESS);
    PlatformInfo plat;
    plat.soc_version = "Ascend710";
    plat.core_num = 20;
    const std::set<std::string> kOpWhiteLists{"DynamicRNN",           "MatMulV2",          "Conv2DBackpropInput",
                                              "Conv2DBackpropFilter", "Conv2DTranspose",   "Conv3DBackpropInput",
                                              "Conv3DTranspose",      "BatchMatmulFixpipe"};
    ret = RuntimeBankManager::Instance().InitAoeOpBank(plat, kOpWhiteLists);
    EXPECT_EQ(ret, SUCCESS);
    tuningtiling::TuningTilingDefPtr test = nullptr;
    gert::StorageShape xShape = {{1, 32, 16, 16}, {1, 2, 16, 16, 16}};
    gert::StorageShape filterShape = {{64, 32, 3, 3}, {16, 4, 16, 16}};
    gert::StorageShape biasShape = {{128}, {8, 16}};
    gert::StorageShape yShape = {{1, 64, 16, 16}, {1, 4, 16, 16, 16}};
    auto tilingData = gert::TilingData::CreateCap(2048);
    static auto holder = gert::TilingContextFaker()
                             .SetOpType(optype)
                             .NodeIoNum(3, 1)
                             .IrInstanceNum({3, 1})
                             .InputShapes({&xShape, &filterShape, &biasShape})
                             .OutputShapes({&yShape})
                             .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NC1HWC0)
                             .NodeInputTd(1, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_FRACTAL_Z)
                             .NodeInputTd(2, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NC1HWC0)
                             .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NC1HWC0)
                             .TilingData(tilingData.get())
                             .Build();
    context = holder.GetContext<gert::TilingContext>();
    nlohmann::json a;
    rnn_tiling.ToJson(a);
    auto pid = SystemUtils::GetPid();
    ret = RuntimeBankManager::Instance().SetTuningTiling(pid, optype, a.dump());
    EXPECT_EQ(ret, SUCCESS);
    ret = RuntimeBankManager::Instance().Query(context, optype, plat, test);
    EXPECT_EQ(ret, SUCCESS);
}

TEST_F(test_kb_api, runtimekb_aoe_update_save_test)
{
    Configuration::Instance().Finalize();
    bank_path = "/tmp/" + GetTestSuiteName() + "/" + GetTestCaseName();
    setenv("TUNE_BANK_PATH", bank_path.c_str(), 1);
    auto ret = SystemUtils::CreateMultiDirectory(bank_path);
    EXPECT_EQ(ret, SUCCESS);
    PlatformInfo plat;
    plat.soc_version = "Ascend710";
    plat.core_num = 24;
    const std::set<std::string> kOpWhiteLists{"DynamicRNN",           "MatMulV2",          "Conv2DBackpropInput",
                                              "Conv2DBackpropFilter", "Conv2DTranspose",   "Conv3DBackpropInput",
                                              "Conv3DTranspose",      "BatchMatmulFixpipe"};
    ret = RuntimeBankManager::Instance().InitAoeOpBank(plat, kOpWhiteLists);
    EXPECT_EQ(ret, SUCCESS);
    tuningtiling::TuningTilingDefPtr tiling = tuningtiling::TuningTilingClassFactory::CreateTilingDataInstance(optype);
    nlohmann::json a;
    rnn_tiling.ToJson(a);
    tiling->FromJson(a);
    gert::StorageShape xShape = {{1, 32, 16, 16}, {1, 2, 16, 16, 16}};
    gert::StorageShape filterShape = {{64, 32, 3, 3}, {16, 4, 16, 16}};
    gert::StorageShape biasShape = {{128}, {8, 16}};
    gert::StorageShape yShape = {{1, 64, 16, 16}, {1, 4, 16, 16, 16}};

    auto tilingData = gert::TilingData::CreateCap(2048);
    static auto holder = gert::TilingContextFaker()
                             .SetOpType(optype)
                             .NodeIoNum(3, 1)
                             .IrInstanceNum({3, 1})
                             .InputShapes({&xShape, &filterShape, &biasShape})
                             .OutputShapes({&yShape})
                             .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NC1HWC0)
                             .NodeInputTd(1, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_FRACTAL_Z)
                             .NodeInputTd(2, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NC1HWC0)
                             .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NC1HWC0)
                             .TilingData(tilingData.get())
                             .Build();
    context = holder.GetContext<gert::TilingContext>();
    // start to test
    // context is invalid
    ret = RuntimeBankManager::Instance().Update(nullptr, "error", tiling);
    EXPECT_TRUE(ret != SUCCESS);
    // optype is invalid
    ret = RuntimeBankManager::Instance().Update(context, "error", tiling);
    EXPECT_TRUE(ret != SUCCESS);
    // tiling is invalid
    ret = RuntimeBankManager::Instance().Update(context, optype, nullptr);
    EXPECT_TRUE(ret != SUCCESS);
    // valid test
    ret = RuntimeBankManager::Instance().Update(context, optype, tiling);
    EXPECT_EQ(ret, SUCCESS);
    ret = RuntimeBankManager::Instance().Save();
    EXPECT_EQ(ret, SUCCESS);
    const std::string rm_bank_dir = "rm -rf " + bank_path;
    system(rm_bank_dir.c_str());
}
} // namespace RuntimeKb
