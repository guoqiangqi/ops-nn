# Copyright (c) 2026 Huawei Technologies Co., Ltd.

add_modules_sources(
    HOSTNAME ${OPHOST_NAME}
    MODE PRIVATE
    DIR ${CMAKE_CURRENT_SOURCE_DIR}
    OPTYPE fused_matmul_silu
    ACLNNTYPE aclnn_exclude
)
