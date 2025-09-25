/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_apply_adam_w_v2.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <string>
#include <numeric>
#include <iostream>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "tiling_test_help.h"
#include "kernel_operator.h"
#include "atvoss_elewise_op_test_help.h"
#include "apply_adam_w_v2_apt.cpp"
#include "arch35/apply_adam_w_v2_dag.h"
#include "arch35/apply_adam_w_v2_tiling_data.h"
#include "arch35/apply_adam_w_v2_tiling_key.h"

class apply_adam_w_v2_test : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "apply_adam_w_v2_test SetUp\n" << std::endl;
    system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/apply_adam_w_v2/apply_adam_w_v2_data ./");
    system("chmod -R 755 ./apply_adam_w_v2_data/");
    system("cd ./apply_adam_w_v2_data/ && rm -rf ./*bin");
  }
  static void TearDownTestCase() {
    std::cout << "apply_adam_w_v2_test TearDown\n" << std::endl;
    system("rm -rf apply_adam_w_v2_data");
  }
};

// 待测试KernelAPI的声明
constexpr std::array<std::array<int, 1>, 2> AdamWV2ExtParams = {{{0}, {1}}};
constexpr auto AdamWV2Params = CombineParams(CommonElewiseParams, AdamWV2ExtParams);

template <std::size_t Index>
void InvokeApplyAdamWV2Kernel(const TilingTestHelp::TilingInfo& tilingInfo, GM_ADDR var, GM_ADDR m, GM_ADDR v,
                              GM_ADDR grad, GM_ADDR step, GM_ADDR max_grad_norm, GM_ADDR var_out, GM_ADDR m_out,
                              GM_ADDR v_out, GM_ADDR max_grad_norm_out, GM_ADDR workspace, GM_ADDR tiling) {
    if constexpr (Index < AdamWV2Params.size()) {
        if (tilingInfo.tilingKey == GET_TPL_TILING_KEY(CUSTOM_ELEWISE_PARAM(AdamWV2Params, Index, 1))) {
            ICPU_SET_TILING_KEY(tilingInfo.tilingKey);
            std::cout << "tilingInfo.tilingKey:" << tilingInfo.tilingKey << std::endl;
            std::cout << __func__ << "Params:" << ToString(AdamWV2Params[Index]) << std::endl;
            auto func = apply_adaw_w_v2<CUSTOM_ELEWISE_PARAM(AdamWV2Params, Index, 1)>;
            AscendC::SetKernelMode(KernelMode::AIV_MODE);
            ICPU_RUN_KF(func, tilingInfo.blockNum, var, m, v, grad, step, max_grad_norm, var_out, m_out, v_out,
                        max_grad_norm_out, workspace, tiling);
        } else {
            InvokeApplyAdamWV2Kernel<Index + 1>(tilingInfo, var, m, v, grad, step, max_grad_norm, var_out, m_out,
                                                v_out, max_grad_norm_out, workspace, tiling);
        }
    }
}

// 数据路径配置
const std::string INPUT_FILE_PATH_01 = "apply_adam_w_v2_data/var.bin";
const std::string INPUT_FILE_PATH_02 = "apply_adam_w_v2_data/m.bin";
const std::string INPUT_FILE_PATH_03 = "apply_adam_w_v2_data/v.bin";
const std::string INPUT_FILE_PATH_04 = "apply_adam_w_v2_data/grad.bin";
const std::string INPUT_FILE_PATH_05 = "apply_adam_w_v2_data/step.bin";
const std::string INPUT_FILE_PATH_06 = "apply_adam_w_v2_data/max_grad_norm.bin";
const std::string OUTPUT_FILE_PATH_01 = "apply_adam_w_v2_data/var_out.bin";
const std::string OUTPUT_FILE_PATH_02 = "apply_adam_w_v2_data/m_out.bin";
const std::string OUTPUT_FILE_PATH_03 = "apply_adam_w_v2_data/v_out.bin";
const std::string OUTPUT_FILE_PATH_04 = "apply_adam_w_v2_data/max_grad_norm_out.bin";

// 比较数据
static int32_t CompareData() {
  return system("cd ./apply_adam_w_v2_data/ && python3 apply_adam_w_v2_compare_data.py");
}

/**
 * @brief 测试ApplyAdamWV2算子
 * @param shapeIn 输入Tensor形状
 * @param inDType 数据类型
 * @param gradDType 数据类型
 * @param stepDType 数据类型
 */
void TestApplyAdamWV2Amsgrad(const std::vector<int64_t>& shapeIn, int inDType, int gradDType, int stepDType) {
  // 1. 准备Tiling参数
  // lr, beta1, beta2, weight_decay, eps = 0.01, 0.99, 0.1, 5e-3, 1e-6
  TilingTestHelp::ParamManager manager;
  manager.Init(6, 4);
  const auto shapeOut = shapeIn;  // 输出形状与输入相同
  manager.AddInputShape(shapeIn, inDType, FORMAT_ND);
  manager.AddInputShape(shapeIn, inDType, FORMAT_ND);
  manager.AddInputShape(shapeIn, inDType, FORMAT_ND);
  manager.AddInputShape(shapeIn, gradDType, FORMAT_ND);
  manager.AddInputShape({1, 1}, stepDType, FORMAT_ND);
  manager.AddInputShape(shapeIn, gradDType, FORMAT_ND);
  manager.AddAttr("lr", 0.01f);
  manager.AddAttr("beta1", 0.99f);
  manager.AddAttr("beta2", 0.1f);
  manager.AddAttr("weight_decay", 5e-3f);
  manager.AddAttr("eps", 1e-6f);
  manager.AddAttr("amsgrad", true);
  manager.AddAttr("maximize", true);
  manager.AddOutputShape(shapeOut, inDType, FORMAT_ND);
  manager.AddOutputShape(shapeOut, inDType, FORMAT_ND);
  manager.AddOutputShape(shapeOut, inDType, FORMAT_ND);
  manager.AddOutputShape(shapeOut, gradDType, FORMAT_ND);

  // 2. 执行Tiling计算
  TilingTestHelp::TilingInfo tilingInfo;
  EXPECT_TRUE(DoTiling("ApplyAdamWV2", manager, tilingInfo, UT_SOC_VERSION, "{}"));
  ASSERT_GT(tilingInfo.tilingDataSize, 0);

  // 3. 分配设备内存
  size_t varSize = TilingTestHelp::ShapeSize(shapeIn) * sizeof(float);
  size_t mSize = TilingTestHelp::ShapeSize(shapeIn) * sizeof(float);
  size_t vSize = TilingTestHelp::ShapeSize(shapeIn) * sizeof(float);
  size_t gradSize = TilingTestHelp::ShapeSize(shapeIn) * sizeof(float);
  size_t stepSize = TilingTestHelp::ShapeSize({1, 1}) * sizeof(float);
  size_t maxGradNormSize = TilingTestHelp::ShapeSize(shapeIn) * sizeof(float);
  size_t varOutSize = TilingTestHelp::ShapeSize(shapeOut) * sizeof(float);
  size_t mOutSize = TilingTestHelp::ShapeSize(shapeOut) * sizeof(float);
  size_t vOutSize = TilingTestHelp::ShapeSize(shapeOut) * sizeof(float);
  size_t maxNormOutSize = TilingTestHelp::ShapeSize(shapeOut) * sizeof(float);
  uint8_t* var = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(varSize));
  uint8_t* m = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(mSize));
  uint8_t* v = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(vSize));
  uint8_t* grad = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(gradSize));
  uint8_t* step = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(stepSize));
  uint8_t* max_grad_norm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(maxGradNormSize));
  uint8_t* var_out = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(varOutSize));
  uint8_t* m_out = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(mOutSize));
  uint8_t* v_out = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(vOutSize));
  uint8_t* max_grad_norm_out = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(maxNormOutSize));
  uint8_t* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(tilingInfo.workspaceSizes.front()));

  // 4. 生成Golden数据
  system("cd ./apply_adam_w_v2_data/ && python3 gen_data.py 'float32' 'true' 'true' ");

  // 5. 输入数据
  ReadFile(INPUT_FILE_PATH_01, varSize, var, varSize);
  ReadFile(INPUT_FILE_PATH_02, mSize, m, varSize);
  ReadFile(INPUT_FILE_PATH_03, vSize, v, varSize);
  ReadFile(INPUT_FILE_PATH_04, gradSize, grad, varSize);
  ReadFile(INPUT_FILE_PATH_05, stepSize, step, varSize);
  ReadFile(INPUT_FILE_PATH_06, maxGradNormSize, max_grad_norm, varSize);

  // 6. 执行内核
  InvokeApplyAdamWV2Kernel<0>(tilingInfo, var, m, v, grad, step, max_grad_norm, var_out, m_out, v_out, max_grad_norm_out, workspace, tilingInfo.tilingData.get());

  // 7. 输出数据
  WriteFile(OUTPUT_FILE_PATH_01, var_out, varOutSize);
  WriteFile(OUTPUT_FILE_PATH_02, m_out, mOutSize);
  WriteFile(OUTPUT_FILE_PATH_03, v_out, vOutSize);
  WriteFile(OUTPUT_FILE_PATH_03, max_grad_norm_out, maxNormOutSize);

  // 8. 清理资源
  AscendC::GmFree(var);
  AscendC::GmFree(m);
  AscendC::GmFree(v);
  AscendC::GmFree(grad);
  AscendC::GmFree(step);
  AscendC::GmFree(max_grad_norm);
  AscendC::GmFree(var_out);
  AscendC::GmFree(m_out);
  AscendC::GmFree(v_out);
  AscendC::GmFree(max_grad_norm_out);
  AscendC::GmFree(workspace);
}

TEST_F(apply_adam_w_v2_test, success_case) {
  TestApplyAdamWV2Amsgrad({30, 4, 2}, DT_FLOAT, DT_FLOAT, DT_FLOAT);
}