# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may obtain a copy of the License at
# http://www.opensource.org/licenses/HUAWEI-CANN
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the License for the specific language governing permissions and limitations under the License.
# ----------------------------------------------------------------------------

# 宏隔离：canndev 侧仍保留 AscendWeightQuant 的 IR 注册（op_proto/inc/quantize_ops.h 的 REG_OP），
# ops-nn 的 op_def 默认不接入（避免重复注册/重复 ops-info），待 canndev 侧 ops-info 源正式移除后
# 由本选项开启接管。开启方式：cmake -DENABLE_ASCEND_WEIGHT_QUANT_OP_DEF=ON 配置后构建。
option(ENABLE_ASCEND_WEIGHT_QUANT_OP_DEF "Register AscendWeightQuant op_def in ops-nn" OFF)
if(NOT ENABLE_ASCEND_WEIGHT_QUANT_OP_DEF)
    return()
endif()

# 设置算子定义时支持的芯片类型：950 迁移承接（canndev ini 条目删除后接管）；
# 960dt/960pr 为增量覆盖（canndev 无 960 ops-info 源，开启本选项即生效）
set(SUPPORT_COMPUTE_UNIT "ascend950" "ascend960dt" "ascend960pr")
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR}
                    OPTYPE ascend_weight_quant ACLNNTYPE aclnn_exclude)
