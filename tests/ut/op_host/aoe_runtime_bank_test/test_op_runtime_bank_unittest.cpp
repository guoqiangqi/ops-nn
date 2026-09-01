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
#include <climits>
#include <sys/stat.h>
#include <fstream>
#include "op_runtime_bank.h"
#include "rnn_tuning_tiling.h"
namespace RuntimeKb {
class OpRuntimeKbTest : public testing::Test {
protected:
    void SetUp() {}
    void TearDown() {}
    const std::string work_path_;
    const std::string custom_path = "/tmp/conv2d.json";
    const std::string test_file = "/tmp/ascend310P3.json";
};

TEST_F(OpRuntimeKbTest, InitTest)
{
    OpRuntimeBank test_atc("", "", RuntimeBankType::ATC);
    auto ret = test_atc.Initialize(true);
    EXPECT_EQ(ret, SUCCESS);
    OpRuntimeBank test_atc_succ(custom_path, "", RuntimeBankType::ATC);
    ret = test_atc_succ.Initialize(true);
    EXPECT_EQ(ret, SUCCESS);
    OpRuntimeBank test_aoe("", "", RuntimeBankType::AOE);
    ret = test_aoe.Initialize(true);
    EXPECT_EQ(ret, SUCCESS);
    OpRuntimeBank atc_bank("", test_file, RuntimeBankType::ATC);
    ret = atc_bank.Initialize(false);
    EXPECT_EQ(ret, SUCCESS);
    OpRuntimeBank test_aoe_succ(custom_path, "", RuntimeBankType::AOE);
    ret = test_aoe_succ.Initialize(true);
    EXPECT_EQ(ret, SUCCESS);
}

TEST_F(OpRuntimeKbTest, InitTest_2)
{
    std::string tmp_dir = "/tmp/test_dir/";
    int status = mkdir(tmp_dir.c_str(), S_IRUSR | S_IRGRP | S_IROTH);
    if (status == 0) {
        std::string tmp_json = tmp_dir + "conv2d.json";
        std::ofstream outfile(tmp_json.c_str());
        outfile.close();
        chmod(tmp_dir.c_str(), 444);
        OpRuntimeBank test_aoe_failed(tmp_json, "", RuntimeBankType::AOE);
        auto ret = test_aoe_failed.Initialize(true);
        EXPECT_EQ(ret, FAILED);
        chmod(tmp_dir.c_str(), 777);
        remove(tmp_json.c_str());
        rmdir(tmp_dir.c_str());
    }
}

TEST_F(OpRuntimeKbTest, UpdateAndSaveTest)
{
    OpRuntimeBank aoe_bank("", test_file, RuntimeBankType::AOE);
    const std::string optype = "DynamicRNN";
    auto ret = aoe_bank.Update(1, nullptr, 0, optype, nullptr);
    EXPECT_EQ(ret, FAILED);
    tuningtiling::TuningTilingDefPtr tiling = tuningtiling::TuningTilingClassFactory::CreateTilingDataInstance(
        optype.c_str());
    ASSERT_TRUE(tiling != nullptr);
    ret = aoe_bank.Update(2, nullptr, 0, optype, tiling);
    EXPECT_EQ(ret, SUCCESS);
    tuningtiling::TuningTilingDefPtr rnn_tiling;
    EXPECT_EQ(aoe_bank.Query(1, UINT_MAX, nullptr, 0, rnn_tiling), KEY_NOT_EXIST);
    EXPECT_EQ(aoe_bank.Query(2, UINT_MAX, nullptr, 0, rnn_tiling), SUCCESS);
    ret = aoe_bank.Save();
    EXPECT_EQ(ret, FAILED);
}

TEST_F(OpRuntimeKbTest, SaveTest)
{
    std::string tmp_dir = "/tmp/test_dir/";
    int status = mkdir(tmp_dir.c_str(), S_IRUSR | S_IRGRP | S_IROTH);
    if (status == 0) {
        std::string tmp_json = tmp_dir + "conv2d.json";
        std::ofstream outfile(tmp_json.c_str());
        outfile.close();
        OpRuntimeBank aoe_bank_failed(tmp_json, test_file, RuntimeBankType::AOE);
        chmod(tmp_dir.c_str(), 444);
        auto ret = aoe_bank_failed.Save();
        EXPECT_EQ(ret, SUCCESS);
        chmod(tmp_dir.c_str(), 777);
        remove(tmp_json.c_str());
        rmdir(tmp_dir.c_str());
    }
}

TEST_F(OpRuntimeKbTest, SaveTest_2)
{
    std::string tmp_dir = "/tmp/test_dir/";
    int status = mkdir(tmp_dir.c_str(), S_IRUSR | S_IRGRP | S_IROTH);
    if (status == 0) {
        std::string tmp_json = tmp_dir + "conv2d.json";
        std::ofstream outfile(tmp_json.c_str());
        outfile.close();
        OpRuntimeBank aoe_bank_failed(tmp_json, test_file, RuntimeBankType::AOE);
        const std::string optype = "DynamicRNN";
        tuningtiling::TuningTilingDefPtr tiling = tuningtiling::TuningTilingClassFactory::CreateTilingDataInstance(
            optype.c_str());
        ASSERT_TRUE(tiling != nullptr);
        aoe_bank_failed.Update(2, nullptr, 0, optype, tiling);
        chmod(tmp_dir.c_str(), 444);
        auto ret = aoe_bank_failed.Save();
        EXPECT_EQ(ret, FAILED);
        chmod(tmp_dir.c_str(), 777);
        remove(tmp_json.c_str());
        rmdir(tmp_dir.c_str());
    }
}

TEST_F(OpRuntimeKbTest, RecordSerializeTest)
{
    auto j = nlohmann::json::parse(
        R"({"id":3968870390,"info_dict":{"bType":0,"batchSize":2,"bformat":2,"biasFlag":true,"hiddenSize":0,
        "inputSize":16,"timeStep":1,"wType":1,"wformat":0,"xType":1,"xformat":0},"knowledge":{"mmTiling":
        {"baseK":7,"baseM":5,"baseN":6,"batchDim":1,"dbAFlag":0,"dbBFlag":0,"dbCFlag":0,"iterateOrder":1,
        "kDim":4,"mDim":2,"nDim":3},"scheduleId":0},"op":"DynamicRNN","version":0})");
    Record record;
    EXPECT_TRUE(record.Deserialize(j.dump()));
}
} // namespace RuntimeKb
