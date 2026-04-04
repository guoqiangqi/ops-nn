message(STATUS "=== Debug: start ops.index.MaskedScatter.op_host.CMakeLists.txt ")
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE masked_scatter ACLNNTYPE aclnn)
