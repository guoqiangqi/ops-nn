file(GLOB CURRENT_DIR RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
if(UT_TEST_ALL OR OP_HOST_UT)   # 条件：UT_TEST_ALL 或 OP_HOST_UT
    add_modules_ut_sources(
        HOSTNAME ${OP_TILING_MODULE_NAME}    # ← Tiling 测试模块
        MODE PRIVATE 
        DIR ${CMAKE_CURRENT_SOURCE_DIR}
    )
    add_modules_ut_sources(
        HOSTNAME ${OP_INFERSHAPE_MODULE_NAME}  # ← Shape 推导测试模块
        MODE PRIVATE 
        DIR ${CMAKE_CURRENT_SOURCE_DIR}
    )
endif()