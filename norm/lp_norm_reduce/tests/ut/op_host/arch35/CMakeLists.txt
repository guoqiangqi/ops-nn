
# ==============================================================================
# lp_norm_reduce arch35 tiling UT（迭代二：全分支分派/空输入±inf 报错域/重复 axes 去重/
# batchInvariant）
#
# 双模式构建（与 ../CMakeLists.txt 同款上下文约定，以 OPHOST_NAME 是否定义区分）：
#   1) ops-nn 构建系统上下文（build.sh -u --ophost）：本目录测试源由
#      ../CMakeLists.txt 的 add_modules_ut_sources(DIR ...) 递归收集（lp_norm_v2
#      家族同款结构），本文件不做任何事。
#   2) 独立模式：编译真实主线 tiling 源（op_host/arch35/lp_norm_reduce_tiling_arch35.cpp，
#      include 路径与链接库对齐仓构建的 ophost_nn_tiling_obj 目标）+ 家族 faker
#      （tiling_context_faker + test_cube_util）+ CANN so，产物可独立运行。
# ==============================================================================

if(NOT DEFINED OPHOST_NAME)
    set(OPBASE "${LP_NORM_REDUCE_REPO_ROOT}/third_party/opbase")
    if(NOT EXISTS "${OPBASE}/pkg_inc/op_common/atvoss/reduce/reduce_tiling.h")
        message(FATAL_ERROR "third_party/opbase 未就位（先在仓根执行一次 build.sh 拉取）：${OPBASE}")
    endif()
    set(JSON_INC "${LP_NORM_REDUCE_REPO_ROOT}/third_party/lib_cache/json/include")

    add_executable(test_lp_norm_reduce_tiling_arch35
        test_lp_norm_reduce_tiling_arch35.cpp
        # 真实主线 tiling 源（被测对象）
        "${LP_NORM_REDUCE_OP_ROOT}/op_host/arch35/lp_norm_reduce_tiling_arch35.cpp"
        # atvoss reduce 框架实现（与主构建 ophost_nn 同源：third_party/opbase 本地编译，
        # 其 GetInputParam 4 参 const& 重载为 opbase 新版接口，预编译 libops_base.so 尚未包含）
        "${OPBASE}/src/op_common/atvoss/reduce/reduce_tiling.cpp"
        "${OPBASE}/src/op_common/op_host/tiling_util.cpp"
        "${OPBASE}/src/op_common/op_host/util/fp16.cpp"
        "${OPBASE}/src/op_common/op_host/util/math_util.cpp"
        "${OPBASE}/src/op_common/op_host/util/shape_util.cpp"
        "${OPBASE}/src/op_common/log/log.cpp"
        # 家族 faker（tiling context faker + 平台信息构造）
        "${LP_NORM_REDUCE_UT_COMMON}/tiling_context_faker.cpp"
        "${LP_NORM_REDUCE_UT_COMMON}/test_cube_util.cpp")
    target_compile_options(test_lp_norm_reduce_tiling_arch35 PRIVATE ${LP_NORM_REDUCE_UT_FLAGS} -Wall -Wextra)
    target_include_directories(test_lp_norm_reduce_tiling_arch35 PRIVATE
        ${LP_NORM_REDUCE_UT_COMMON}
        ${CANN_SYS}/include
        ${CANN_SYS}/include/exe_graph
        ${CANN_SYS}/include/base/context_builder
        # —— 以下 include 路径对齐仓构建 ophost_nn_tiling_obj 的 CXX_INCLUDES ——
        ${OPBASE}/include
        ${OPBASE}/include/op_common
        ${OPBASE}/include/op_common/op_host
        ${OPBASE}/include/op_common/op_graph
        ${OPBASE}/pkg_inc
        ${OPBASE}/pkg_inc/op_common
        ${OPBASE}/pkg_inc/op_common/op_host
        ${OPBASE}/pkg_inc/op_common/op_graph
        ${JSON_INC}
        ${CANN_SYS}/asc/include
        ${CANN_SYS}/ascendc
        ${CANN_SYS}/ascendc/include
        ${CANN_SYS}/ascendc/include/highlevel_api
        ${CANN_SYS}/ascendc/include/highlevel_api/lib
        ${CANN_SYS}/ascendc/include/highlevel_api/impl
        ${CANN_SYS}/ascendc/include/highlevel_api/tiling
        ${CANN_SYS}/pkg_inc/runtime
        ${LP_NORM_REDUCE_REPO_ROOT}
        ${LP_NORM_REDUCE_REPO_ROOT}/common/inc
        ${LP_NORM_REDUCE_REPO_ROOT}/common/inc/op_host
        ${LP_NORM_REDUCE_OP_ROOT}/op_host
        ${LP_NORM_REDUCE_OP_ROOT}/op_graph)
    target_include_directories(test_lp_norm_reduce_tiling_arch35 SYSTEM PRIVATE
        ${CANN_PREFIX}/include
        ${CANN_SYS}/include/aclnn
        ${CANN_PREFIX}/include/exe_graph
        ${CANN_PREFIX}/pkg_inc/base
        ${CANN_PREFIX}/pkg_inc/base/..)
    target_link_libraries(test_lp_norm_reduce_tiling_arch35 PRIVATE
        lp_norm_reduce_gtest
        -L${CANN_LIB64}
        # 符号统一落 libopp_registry.so（禁止 whole-archive librt2_registry.a，双单例问题见
        # ../CMakeLists.txt 头注释）；ops_base 提供 atvoss ReduceOpTiling/GetInputParam/ToString
        # 实现（主构建 link.txt 同源）；tiling_api（静态库）提供 GetPowerTmpBufferFactorSize
        # 与 PlatformAscendC 平台接口
        opp_registry register exe_graph graph graph_base metadef platform
        c_sec unified_dlog mmpa nnopbase ops_base
        ${CANN_LIB64}/libtiling_api.a
        dl pthread)
    # 运行期免 source set_env.sh：旧式 DT_RPATH（传递解析 + 优先于环境残留 CANN 路径）
    set_target_properties(test_lp_norm_reduce_tiling_arch35 PROPERTIES
        BUILD_RPATH "${CANN_LIB64}"
        INSTALL_RPATH "${CANN_LIB64}"
        LINK_FLAGS "-Wl,--disable-new-dtags")

    add_test(NAME test_lp_norm_reduce_tiling_arch35 COMMAND test_lp_norm_reduce_tiling_arch35)
endif()
