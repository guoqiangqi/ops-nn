# Copyright (c) 2026 CANN Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Stage only shared headers, without registering or packaging the original operator.
if(NOT PREPROCESS_ONLY)
    set(shared_dir ${CMAKE_CURRENT_SOURCE_DIR}/../../cross_entropy_loss/op_kernel/arch35)
    foreach(header cross_entropy_loss_tiling_data.h cross_entropy_loss_ar_big_c.h cross_entropy_loss_full_load.h)
        configure_file(${shared_dir}/${header}
            ${ASCEND_KERNEL_SRC_DST}/cross_entropy_loss/arch35/${header} COPYONLY)
        if(ENABLE_PACKAGE)
            install(FILES ${shared_dir}/${header}
                DESTINATION ${IMPL_INSTALL_DIR}/cross_entropy_loss/arch35)
        endif()
    endforeach()
endif()
add_kernel_sources(
    KERNEL_SRC arch35/cross_entropy_loss_grad_v2.cpp COMPUTE_UNITS ascend950
    AUTO_SYNC false OPTIONS "--cce-no-dcache-flush"
)
