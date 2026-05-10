# ----------------------------------------------------------------------------
# ForeachExpm1 op_host CMakeLists.txt
# Uses ops-nn experimental plugin system with foreach_utils dependency
# ----------------------------------------------------------------------------

add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE foreach_expm1 ACLNNTYPE aclnn_exclude DEPENDENCIES foreach_utils)