# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(conv3d_backprop_filter_v2 "ascend910B1" "-DKFC_L1_RESERVER_SIZE=0 -DDTYPE_X=bfloat16_t -DFORMAT_X=FORMAT_NDC1HWC0 -DDTYPE_OUT_BACKPROP=bfloat16_t -DFORMAT_OUT_BACKPROP=FORMAT_NDC1HWC0 -DDTYPE_Y=float -DFORMAT_Y=FORMAT_FRACTAL_Z_3D")
    # arch35（950pr）CPU mock：arch35/ 子目录独立编译（fmap_resident fp32/NCDHU 场景；
    # MULTI_KERNEL_TARGET → 按文件独立 object lib；ASC_DEVKIT_VERSION_NUM 对齐设备侧
    # devkit ≥9.0 的 LoadDataWithStride 分支——mock 缺省走旧分支在 3510 下编不过；
    # UT_TEST 路由 ASCENDC_ASSERT → KernelRaise（测试内 SetRaiseMode(false) 可非致命化
    # fp32 load3d 尾块 mExtension 过严断言——设备已证可行，调试期需放行到 GM 越界检查）
    AddOpTestCase(conv3d_backprop_filter_v2 "ascend950pr_9599"
                  "-DASC_DEVKIT_VERSION_NUM=90200000 -DUT_TEST=1" MULTI_KERNEL_TARGET)
endif()