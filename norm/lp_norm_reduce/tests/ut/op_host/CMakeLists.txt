
# ==============================================================================
# lp_norm_reduce InferShape/InferDataType UT（迭代一：核心路径）
#
# 双模式构建（家族先例融合，上下文以 OPHOST_NAME 是否定义区分）：
#   1) ops-nn 构建系统上下文（build.sh -u --ophost）：走 add_modules_ut_sources
#      汇入 ${OP_INFERSHAPE_MODULE_NAME}（norm/lp_norm_v2 先例）。
#   2) 独立模式（cmake <op>/tests/ut）：编译真实主线源码（op_host infershape +
#      op_graph graph_infer）+ 家族 faker（ops-nn/tests/ut/common）+ CANN 动态库
#      + 源码编译 gtest（_GLIBCXX_USE_CXX11_ABI=0，与 CANN so 一致），
#      产物 test_lp_norm_reduce_infershape 可独立运行（norm/lp_norm_update 先例）。
#      注意：独立模式禁止 whole-archive librt2_registry.a（会引入第二个
#      OpImplRegistry 单例，注册与查询分裂导致 GetOpImpl 恒空，见 docs/LOG.md）。
# ==============================================================================

# 算子根目录：<op>/tests/ut/op_host → 上溯 3 级
set(LP_NORM_REDUCE_OP_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
# ops-nn 仓根目录（faker 公共源所在）：<op> → norm → ops-nn
set(LP_NORM_REDUCE_REPO_ROOT "${LP_NORM_REDUCE_OP_ROOT}/../..")
set(LP_NORM_REDUCE_UT_COMMON "${LP_NORM_REDUCE_REPO_ROOT}/tests/ut/common")

if(DEFINED OPHOST_NAME)
    # ---------- 模式 1：ops-nn UT 构建系统（build.sh -u --ophost） ----------
    if(UT_TEST_ALL OR OP_HOST_UT)
        add_modules_ut_sources(HOSTNAME ${OP_TILING_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
        add_modules_ut_sources(HOSTNAME ${OP_INFERSHAPE_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
        # InferDataType 实现位于 op_graph/lp_norm_reduce_graph_infer.cpp（lp_norm_update 家族结构），
        # 主线 UT 目标默认只链 op_host 的 *_infershape*.cpp；此处补编真实 graph_infer 源，
        # 使 GetOpImpl("LpNormReduce")->infer_datatype 在 UT 进程内可用（与独立模式等价）。
        if(TARGET ${OP_INFERSHAPE_MODULE_NAME}_cases_obj)
            target_sources(${OP_INFERSHAPE_MODULE_NAME}_cases_obj PRIVATE
                ${LP_NORM_REDUCE_OP_ROOT}/op_graph/lp_norm_reduce_graph_infer.cpp)
        endif()
    endif()
else()
    # ---------- 模式 2：独立构建（真实主线源码 + faker + CANN so + gtest 源码编译） ----------

    # ---- CANN 前缀定位：优先 -DCANN_PREFIX=，其次环境变量 ASCEND_HOME_PATH，最后本工作区默认 ----
    set(CANN_PREFIX "" CACHE PATH "CANN 安装前缀（含 x86_64-linux 子目录）")
    if(NOT CANN_PREFIX)
        if(DEFINED ENV{ASCEND_HOME_PATH} AND EXISTS "$ENV{ASCEND_HOME_PATH}/x86_64-linux/include")
            set(CANN_PREFIX "$ENV{ASCEND_HOME_PATH}")
        else()
            set(CANN_PREFIX "/workspace/cannbot-debug/LpNormReduce/Ascend/cann")
        endif()
    endif()
    set(CANN_SYS "${CANN_PREFIX}/x86_64-linux")
    if(NOT EXISTS "${CANN_SYS}/include/register/op_impl_registry.h")
        message(FATAL_ERROR "CANN include 未找到：${CANN_SYS}/include（检查 CANN_PREFIX 或 source set_env.sh）")
    endif()
    set(CANN_LIB64 "${CANN_SYS}/lib64")

    # ---- gtest 源码定位（Ubuntu: /usr/src/googletest；需与 CANN 一致的旧 ABI 编译） ----
    set(GTEST_SRC_DIR "" CACHE PATH "googletest 源码目录（含 src/gtest-all.cc）")
    if(NOT GTEST_SRC_DIR)
        if(EXISTS "/usr/src/googletest/googletest/src/gtest-all.cc")
            set(GTEST_SRC_DIR "/usr/src/googletest/googletest")
        else()
            message(FATAL_ERROR "未找到 googletest 源码（/usr/src/googletest/googletest），"
                "请安装 libgtest-dev 或以 -DGTEST_SRC_DIR= 指定")
        endif()
    endif()

    if(NOT EXISTS "${LP_NORM_REDUCE_UT_COMMON}/infer_shape_context_faker.cpp")
        message(FATAL_ERROR "家族 faker 公共源未找到：${LP_NORM_REDUCE_UT_COMMON}")
    endif()

    # 与 ops-nn UT 一致的关键编译口径（cmake/ut.cmake add_infershape_ut_modules）：
    #   旧 ABI（CANN so 为 _GLIBCXX_USE_CXX11_ABI=0）、LOG_CPP、-fno-access-control（faker 访问保护成员）
    set(LP_NORM_REDUCE_UT_FLAGS -fno-access-control -D_GLIBCXX_USE_CXX11_ABI=0 -DLOG_CPP -Dgoogle=ascend_private)

    # gtest 静态库（旧 ABI 源码编译，规避系统 libgtest 的新 ABI 混链）
    add_library(lp_norm_reduce_gtest STATIC "${GTEST_SRC_DIR}/src/gtest-all.cc")
    target_include_directories(lp_norm_reduce_gtest PUBLIC "${GTEST_SRC_DIR}" "${GTEST_SRC_DIR}/include")
    target_compile_options(lp_norm_reduce_gtest PRIVATE -D_GLIBCXX_USE_CXX11_ABI=0 -w)

    set(LP_NORM_REDUCE_UT_INC
        "${LP_NORM_REDUCE_UT_COMMON}"
        "${CANN_SYS}/include"
        "${CANN_SYS}/include/external"
        "${CANN_SYS}/include/exe_graph"
        "${CANN_SYS}/include/base/context_builder"
        "${CANN_SYS}/include/graph"
        "${CANN_SYS}/include/op_common"   # log/log.h（op_host 主线源依赖）
        "${CANN_SYS}/pkg_inc"             # base/registry/op_impl_space_registry_v2.h
        "${LP_NORM_REDUCE_OP_ROOT}/op_host"
        "${LP_NORM_REDUCE_OP_ROOT}/op_graph")

    add_executable(test_lp_norm_reduce_infershape
        test_lp_norm_reduce_infershape.cpp
        # 真实主线源码（被测对象，非逻辑复制）
        "${LP_NORM_REDUCE_OP_ROOT}/op_host/lp_norm_reduce_infershape.cpp"
        "${LP_NORM_REDUCE_OP_ROOT}/op_graph/lp_norm_reduce_graph_infer.cpp"
        # 家族 faker 公共源（ops-nn/tests/ut/common）
        "${LP_NORM_REDUCE_UT_COMMON}/infer_shape_context_faker.cpp"
        "${LP_NORM_REDUCE_UT_COMMON}/infer_datatype_context_faker.cpp")
    target_compile_options(test_lp_norm_reduce_infershape PRIVATE ${LP_NORM_REDUCE_UT_FLAGS} -Wall -Wextra)
    target_include_directories(test_lp_norm_reduce_infershape PRIVATE ${LP_NORM_REDUCE_UT_INC})
    target_link_libraries(test_lp_norm_reduce_infershape PRIVATE
        lp_norm_reduce_gtest
        -L${CANN_LIB64}
        # 链接顺序：注册/查询符号统一落到 libopp_registry.so 的 OpImplRegistry 单例；
        # 不得 whole-archive librt2_registry.a（双单例问题，见文件头注释）
        opp_registry register exe_graph graph graph_base metadef platform
        c_sec unified_dlog mmpa dl pthread)
    # 运行期免 source set_env.sh 直接执行/ctest：使用旧式 DT_RPATH（--disable-new-dtags），
    # 一是可传递解析 libopp_registry.so 等的间接依赖（libc_sec.so 等），二是优先级高于
    # 环境中残留的其它 CANN LD_LIBRARY_PATH（如 /home/developer/Ascend 旧装），保证确定性
    set_target_properties(test_lp_norm_reduce_infershape PROPERTIES
        BUILD_RPATH "${CANN_LIB64}"
        INSTALL_RPATH "${CANN_LIB64}"
        LINK_FLAGS "-Wl,--disable-new-dtags")

    add_test(NAME test_lp_norm_reduce_infershape COMMAND test_lp_norm_reduce_infershape)

    # arch35 tiling UT（迭代二）：独立模式递归纳入；ops-nn 构建上下文由上方
    # add_modules_ut_sources(DIR ...) 递归收集，arch35/CMakeLists.txt 自行跳过
    add_subdirectory(arch35)
endif()
