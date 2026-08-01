# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------


add_kernel_sources(
    KERNEL_SRC arch35/apply_ftrl.cpp
    COMPUTE_UNITS ascend950
    AUTO_SYNC false
)

# 方案 B（ApplyFtrlFused）kernel 源：atvoss ElementwiseSch + 自定义融合 RegBase 节点。
# 注意：add_kernel_sources 的 op_type 由「op 目录名 + 该目录 op_host/config/{soc}/{dir}_binary.json」
# 唯一绑定（见 cmake/func.cmake:638/656/709），无法在 apply_ftrl 目录内再登记第二个 op（ApplyFtrlFused）。
# 若在此追加第二条 add_kernel_sources，会把 op ApplyFtrl 的 kernel 源覆盖为 apply_ftrl_fused.cpp，
# 导致 opc 在编译 ApplyFtrl 二进制时报「kernel entry 'apply_ftrl' not implement」。
# 因此方案 B 若要生成独立 kernel 二进制，必须落在独立算子目录 optim/apply_ftrl_fused/ 下（独立
# op_host/op_kernel/config 目录树）。本目录仅保留方案 B 的 host/kernel 源文件用于编译验证，不在此登记。
#
# add_kernel_sources(
#     KERNEL_SRC arch35/apply_ftrl_fused.cpp
#     COMPUTE_UNITS ascend950
#     AUTO_SYNC false
# )
