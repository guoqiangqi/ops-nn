/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>

#define DTYPE_X1 float8_e4m3_t
#define DTYPE_X2 float8_e5m2_t
#define DTYPE_Y float
#define ORIG_DTYPE_X1 DT_FLOAT8_E4M3FN
#define ORIG_DTYPE_X2 DT_FLOAT8_E5M2
#define ORIG_DTYPE_Y DT_FLOAT
#define __CCE_AICORE__ 310

#include "../test_quant_batch_matmul_inplace_add_utils.h"
#include "arch35/quant_batch_matmul_inplace_add.cpp"
#include "arch35/quant_batch_matmul_inplace_add_tiling_key.h"

using namespace std;

class QbmmiaMxKernelTest : public testing::TestWithParam<QbmmiaKernelTestParam> {
protected:
    static void SetUpTestCase()
    {
        cout << "QbmmiaMxKernelTest SetUp" << endl;
        AscendC::SetKernelMode(KernelMode::MIX_MODE);
    }

    static void TearDownTestCase()
    {
        cout << "QbmmiaMxKernelTest TearDown" << endl;
    }
};

TEST_P(QbmmiaMxKernelTest, mxfp8KernelTest)
{
    const QbmmiaKernelTestParam &csvParam = GetParam();
    const QbmmiaKernelCase kernelCase = QbmmiaKernelTestUtils::ToKernelCase(csvParam);

    auto kernelWrapper = [tplType = csvParam.tilingTplType](
                             GM_ADDR x1, GM_ADDR x2, GM_ADDR x2Scale, GM_ADDR yIn, GM_ADDR x1Scale, GM_ADDR y,
                             GM_ADDR workspace, GM_ADDR tiling) {
        if (tplType == TPL_NO_VEC_EPILOGUE_WITH_MMAPI) {
            ::quant_batch_matmul_inplace_add<1, 0, TPL_NO_VEC_EPILOGUE_WITH_MMAPI>(
                x1, x2, x2Scale, yIn, x1Scale, y, workspace, tiling);
        } else {
            FAIL() << "unsupported tilingTplType for MXFP8_FLOW: " << tplType;
        }
    };
    QbmmiaKernelTestUtils::RunQbmmiaKernelCase(kernelCase, kernelWrapper);
}

INSTANTIATE_TEST_CASE_P(
    Qbmmia950Mx, QbmmiaMxKernelTest,
    testing::ValuesIn(QbmmiaKernelTestUtils::GetParams("Ascend950", "MXFP8_FLOW")),
    [](const testing::TestParamInfo<QbmmiaKernelTestParam> &info) { return info.param.caseName; });
