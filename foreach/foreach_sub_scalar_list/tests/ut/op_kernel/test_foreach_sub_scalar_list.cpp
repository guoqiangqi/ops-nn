/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_foreach_sub_scalar_list.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <cstdlib>
#include <sys/wait.h>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../../../../foreach_abs/tests/ut/op_kernel/foreach_abs_tiling_function.h"
#include "tensor_list_operate.h"

extern "C" __global__ __aicore__ void foreach_sub_scalar_list(GM_ADDR x, GM_ADDR scalar, GM_ADDR y, GM_ADDR workspace,
                                                              GM_ADDR tiling);

class foreach_sub_scalar_list_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "foreach_sub_scalar_list_test SetUp\n" << std::endl; }
    static void TearDownTestCase() { std::cout << "foreach_sub_scalar_list_test TearDown\n" << std::endl; }
};

// system() 返回的是 wait status，必须 WIFEXITED + WEXITSTATUS 才能取到真实退出码
static void ExpectCmdOk(const std::string& cmd)
{
    int ret = std::system(cmd.c_str());
    ASSERT_TRUE(WIFEXITED(ret) && WEXITSTATUS(ret) == 0) << "command failed: " << cmd;
}

// 标量缓冲区统一为 float32：内核通过编译期宏 DTYPE_SCALARS 读取 scalar
// （本算子 UT 固定 -DDTYPE_SCALARS=float），与 x 的 dtype 无关
// dType 与 ForeachCommonTiling::Init 的入参一致：1=float, 2=half, 3=int32, 4=bfloat16
// 标量取 5,6,7：既非 0（golden 与输出初值不同，可检出未写入），又避开近零抵消
static uint8_t* CreateScalarList(int dType)
{
    (void)dType;
    uint8_t* p = (uint8_t*)AscendC::GmAlloc(sizeof(float) * 3);
    for (int i = 0; i < 3; i++) {
        reinterpret_cast<float*>(p)[i] = static_cast<float>(i + 5);
    }
    return p;
}

template <typename T>
static void RunSubScalarListCase(int dType, const std::string& typeStr, uint32_t tilingKey)
{
    std::vector<std::vector<uint64_t>> shapeInfos = {{128, 64}, {16, 128}, {32, 128}};
    char* dtypeArg = const_cast<char*>(typeStr.c_str()); // 头文件接口为 char*，仅读取使用

    // 把数据目录（含 gen_data.py / compare_data.py）拷到当前工作目录，与原用例保持一致
    system("cp -rf "
           "../../../../foreach/foreach_sub_scalar_list/tests/ut/op_kernel/sub_scalar_data ./");
    system("chmod -R 755 ./sub_scalar_data/");

    // 生成输入/参考数据；失败必须让用例失败（此前返回值被丢弃）
    ExpectCmdOk("cd ./sub_scalar_data/ && python3 gen_data.py '{{128, 64}, {16, 128}, {32, 128}}' 3 '" + typeStr + "'");

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 4;
    size_t sysWorkspaceSize = 16 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
    size_t tilingSize = sizeof(ForeachCommonTilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    optiling::ForeachCommonTiling tilingFuncObj;
    tilingFuncObj.Init(shapeInfos, static_cast<uint16_t>(dType), optiling::FOREACH_SUB_SCALAR_OP_CODE);
    tilingFuncObj.RunBigKernelTiling(blockDim);
    tilingFuncObj.FillTilingData(reinterpret_cast<ForeachCommonTilingData*>(tiling));

    uint8_t* x1 = CreateTensorListForeachSubScalarList<T>(shapeInfos, dtypeArg);
    uint8_t* x2 = CreateTensorListForeachSubScalarList<T>(shapeInfos, dtypeArg);
    ASSERT_NE(nullptr, x1);
    ASSERT_NE(nullptr, x2);
    uint8_t* scalar = CreateScalarList(dType);

    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(foreach_sub_scalar_list, blockDim, x1, scalar, x2, workspace, tiling);

    FreeTensorListForeachSubScalarList<T>(x2, shapeInfos, dtypeArg);
    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)scalar);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    // 比较失败必须让用例失败（此前仅 std::cout 打印返回值）
    ExpectCmdOk("cd ./sub_scalar_data && python3 compare_data.py '" + typeStr + "'");
}

TEST_F(foreach_sub_scalar_list_test, test_case_float_1) { RunSubScalarListCase<float>(1, "float32", 2); }

TEST_F(foreach_sub_scalar_list_test, test_case_float16_2) { RunSubScalarListCase<half>(2, "float16", 1); }

TEST_F(foreach_sub_scalar_list_test, test_case_int32_3) { RunSubScalarListCase<int32_t>(3, "int32", 3); }

TEST_F(foreach_sub_scalar_list_test, test_case_bfloat16_4) { RunSubScalarListCase<bfloat16_t>(4, "bfloat16_t", 4); }
