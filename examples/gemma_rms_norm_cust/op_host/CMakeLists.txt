# ----------------------------------------------------------------------------
# Phase 6: gemma_rms_norm_cust op_host CMakeLists.txt
# 仿 add_example：使用 ops-nn 仓的 add_modules_sources 宏注册算子源。
# ----------------------------------------------------------------------------

add_modules_sources(
    HOSTNAME ${OPHOST_NAME}
    MODE     PRIVATE
    DIR      ${CMAKE_CURRENT_SOURCE_DIR}
    OPTYPE   gemma_rms_norm_cust
    ACLNNTYPE aclnn
)
