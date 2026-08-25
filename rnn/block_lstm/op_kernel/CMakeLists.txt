# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# MIX_AIC_1_2 kernel: ENABLE_CV_COMM_VIA_SSBUF and __MIX_CORE_AIC_RATION__ assert AIC:AIV==2,
# required for L0C->UB drain. FWD_LOOP_NO_ENTRY suppresses the standalone entry in fwd_loop_impl.h.
add_kernel_sources(
    KERNEL_SRC arch35/block_lstm.cpp
    COMPUTE_UNITS ascend950
    AUTO_SYNC false
    OPTIONS "-DENABLE_CV_COMM_VIA_SSBUF=1" "-D__MIX_CORE_AIC_RATION__=2" "-DFWD_LOOP_NO_ENTRY=1"
)
