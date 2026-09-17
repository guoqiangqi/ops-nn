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
    # arch35（950pr）CPU mock：原 fmap_resident UT 随测试代码清理移除（第二十五轮）——
    # DLoad 主线的 kernel 级 UT 由 sim 工程承担（cannsim 全矩阵），op_host tiling UT 见
    # test_conv3d_backprop_filter_v2_arch35_tiling.cpp 的 DLoad 白名单 case
endif()