cmake_minimum_required(VERSION 3.16)

set(OPENSDK_DIR ${ASCEND_DIR}/opensdk/opensdk)
set(METADEF_DIR ${OPENSDK_DIR}/include/metadef)
set(METADEF_INCLUDE ${METADEF_DIR})
set(OPP_DIR ${ASCEND_DIR}/opp)

set(OP_TEST_PLUFIN_AND_PROTO_SOURCE
        ${OPS_TEST_DIR}/ut/common/kernel_run_context_faker.cpp
        )
set(OP_TEST_PLUFIN_AND_PROTO_INCLUDE
        ${OPS_TEST_DIR}/ut/common
        ${OPS_TEST_DIR}/ut/op_kernel
        )

if(UT_TEST_ALL OR OP_KERNEL_UT)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-access-control")

    set(CMAKE_PREFIX_PATH ${ASCEND_DIR}/toolkit/tools/tikicpulib/lib/cmake)
    find_package(tikicpulib REQUIRED)
    find_program(LLVM-LLD lld)
    find_package(GTest CONFIG)

    # 复制kernel文件
    set(INSTALL_KERNEL_IMPL_UT_DST_PATH "${OPS_NN_DIR}/build/tbe/ascendc")
    execute_process(COMMAND ${ASCEND_PYTHON_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/ops_ut_kernel_install.py
        --src-path=${OPS_NN_DIR}
        --dst-path=${INSTALL_KERNEL_IMPL_UT_DST_PATH}
        )

    add_compile_definitions(KERNEL_API=
            __noinline__=)

    file(GLOB ADDITIONAL_FILES
            "*.cc"
            "*.CC"
            "*.cpp"
            "*.CPP")
    set(OP_TILING_ADD_FILES ${ADDITIONAL_FILES})
    list(APPEND OP_TILING_TC_FILES ${OP_TILING_ADD_FILES})
    list(REMOVE_DUPLICATES OP_TILING_TC_FILES)

    set(op_tiling_include
            ${ASCEND_DIR}/include
            ${ASCEND_DIR}/${SYSTEM_PREFIX}/include
            ${ASCEND_DIR}/${SYSTEM_PREFIX}/ascendc/include/highlevel_api/tiling
            ${OPS_NN_DIR}/common/include
            ${JSON_INCLUDE}
            ${METADEF_DIR}
            ${METADEF_DIR}/graph
            ${METADEF_INCLUDE}/external
            ${METADEF_INCLUDE}/exe_graph
            )

    file(GLOB_RECURSE SOURCES ${OPS_TEST_DIR}/ut/op_kernel/common/src/*cpp)
    set(common_util_files
        ${OPS_NN_DIR}/tests/ut/common/kernel_run_context_faker.cpp
    )

    set(include_dirs ${ASCEND_DIR}/runtime/highlevel_api
            ${ASCEND_DIR}/include/ascendc/highlevel_api
            ${ASCEND_DIR}/opensdk/opensdk/gtest/include
            ${ASCEND_DIR}/compiler/tikcpp/tikcfw
            ${ASCEND_DIR}/compiler/tikcpp/tikcfw/impl
            ${ASCEND_DIR}/compiler/tikcpp/tikcfw/interface
            ${CMAKE_CURRENT_SOURCE_DIR}/
            )

    include_directories(
            ${include_dirs}
    )

    add_library(tiling_test_common OBJECT
            ${OP_TEST_PLUFIN_AND_PROTO_SOURCE}
            ${common_util_files}
            ${OPS_TEST_DIR}/ut/op_kernel/tiling_test_help.cpp
            )

    target_include_directories(tiling_test_common PRIVATE
            ${OPP_DIR}/built-in/op_proto/inc
            ${GTEST_INCLUDE}
            ${OP_TEST_PLUFIN_AND_PROTO_INCLUDE}
            ${op_tiling_include}
            ${OPS_NN_DIR}/common/include
            ${ASCEND_DIR}/tools/tikicpulib/lib/include
            ${ASCEND_DIR}/opp/built_in/op_impl/ai_core/tbe/impl/ascendc/common
            )

    set(op_tiling_link_libs
            -Wl,--no-as-needed
            graph
            graph_base
            exe_graph
            platform
            register
            opp_registry
            ascendalog
            error_manager
            -Wl,--as-needed
            -Wl,--whole-archive
            tiling_api
            -Wl,--no-whole-archive
            c_sec
            platform
            mmpa
            )

    set(tiling_ut_link_libs ${op_tiling_link_libs}
            exe_graph
            metadef
            ascend_protobuf
            mmpa
            rt
            dl
            error_manager
            $<BUILD_INTERFACE:intf_llt_pub>
            )

    target_link_directories(tiling_test_common PUBLIC
            ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64
            ${OPENSDK_DIR}/lib        
            )
    target_link_libraries(tiling_test_common PUBLIC
            ${tiling_ut_link_libs}
            )
    add_dependencies(tiling_test_common json)

    set(test_helper_flag uth)

    add_compile_definitions(KERNEL_API=
            __noinline__=)

    file(GLOB AllCaseV1 ${OPS_NN_DIR}/*/*/tests/ut/op_kernel)
    set(testCase "")
    set(socVersions ${fastOpTestSocVersions})

    foreach(item ${AllCaseV1})
        string(REGEX MATCH "/tests/ut/op_kernel(/|$)" IS_CONTAINED "${item}")
        if(IS_CONTAINED)
            string(REGEX MATCH "/([^/]+)/tests" match "${item}")
            set(TestDir "${CMAKE_MATCH_1}")
            set(testCase ${testCase} ${TestDir})
            if (${TestDir} STREQUAL "nn")
                continue()
            endif()
            add_subdirectory(${item} ${CMAKE_CURRENT_BINARY_DIR}/${TestDir})
            get_property(subTargets DIRECTORY ${item} PROPERTY BUILDSYSTEM_TARGETS)
            set(item ${TestDir})
        endif()
        foreach (subTarget ${subTargets})
            if (subTarget STREQUAL item)
                continue()
            endif ()
            string(FIND "${subTarget}" "${test_helper_flag}" POSITION)
            if (NOT ${POSITION} EQUAL -1)
                continue()
            endif()
            string(REPLACE "${item}_" "" socVersion ${subTarget})
            list(FIND socVersions "${socVersion}" index)
            if(index EQUAL -1)
                set(socVersions ${socVersions} ${socVersion})
            endif()
            set(case_${socVersion} ${case_${socVersion}} ${item}_${socVersion})
        endforeach ()
    endforeach()

    list(LENGTH socVersions socVersionCount)
    if(socVersionCount EQUAL 0)
        set(socVersions "Ascend910B1")
    endif()
    message("soc version:${socVersions}")

    set(fastOpUTest "")
    foreach (socVersion ${socVersions})
        set(utTarget op_kernel_ut_${socVersion})
        set(fastOpUTest ${fastOpUTest} ${utTarget})
        message("ut target:${utTarget} ${socVersionPath}")

        add_executable(${utTarget} 
                ./test_op_kernel_main.cpp
                ./data_utils.cpp)

        target_compile_options(${utTarget} PRIVATE -g)

        target_compile_definitions(${utTarget} PRIVATE
                _GLIBCXX_USE_CXX11_ABI=0
                $<$<STREQUAL:${BUILD_OPEN_PROJECT},TRUE>:ONLY_COMPILE_OPEN_SRC>
                )

        target_include_directories(${utTarget} PRIVATE
                ${ASCEND_DIR}/opensdk/opensdk/gtest/include
                ${ASCEND_DIR}/compiler/tikcpp/tikcfw
                ${ASCEND_DIR}/compiler/tikcpp/tikcfw/impl
                ${ASCEND_DIR}/compiler/tikcpp/tikcfw/interface
                ${include_dirs}
                ${ASCEND_DIR}/tools/tikicpulib/lib/include
                )
        set(socVersionCases ${case_${socVersion}})

        message("${utTarget} case:${socVersionCases}")
        if(${socVersion} STREQUAL "Ascend310P1")
            target_link_libraries(${utTarget} PRIVATE
                    $<BUILD_INTERFACE:intf_llt_pub>
                    -Wl,--whole-archive
                    -Wl,--no-as-needed
                    ${socVersionCases}
                    -Wl,--no-as-needed
                    -Wl,--no-whole-archive
                    -Wl,--no-as-needed
                    metadef
                    -Wl,--no-as-needed
                    c_sec
                    mmpa
                    error_manager
                    _pvmodel
                    tikicpulib::${socVersion}
                    tikicpulib_stubreg
                    tikicpulib_cceprint
                    tikicpulib_npuchk
                    # GTest::gtest
                    gtest
                    pthread
                    register
                    opp_registry
                    -Wl,--as-needed
                    -Wl,--no-whole-archive
                    )
            if(TARGET ${test_helper_flag}_fast_op_obj_${socVersion})
                target_link_libraries(${utTarget} PRIVATE ${test_helper_flag}_fast_op_obj_${socVersion})
            endif()
        else()
            STRING(REPLACE "Ascend" "ascend" lib_socVersion "${socVersion}")
            target_link_libraries(${utTarget} PRIVATE
                $<BUILD_INTERFACE:intf_llt_pub>
                -Wl,--whole-archive
                -Wl,--no-as-needed
                ${socVersionCases}
                -Wl,--no-as-needed
                c_sec
                mmpa
                error_manager
                pem_davinci
                tikicpulib::${socVersion}
                # tikicpulib_ascend910_9599
                tikicpulib_stubreg
                tikicpulib_cceprint
                tikicpulib_npuchk
                gtest
                exe_graph
                graph_base
                platform
                pthread
                dlog
                register
                opp_registry
                -Wl,--as-needed
                -Wl,--no-whole-archive
                )
            if(TARGET ${test_helper_flag}_fast_op_obj_${socVersion})
                target_link_libraries(${utTarget} PRIVATE -Wl,--no-as-needed ${test_helper_flag}_fast_op_obj_${socVersion})
            endif()
        endif()
        target_link_options(${utTarget} PRIVATE
                $<IF:$<BOOL:${LLVM-LLD}>,-fuse-ld=lld,>
                )

        if(ENABLE_UT_EXEC)
            if(${ENABLE_ASAN} STREQUAL "true")
                if("${CMAKE_HOST_SYSTEM_PROCESSOR}" STREQUAL "x86_64")
                    set(PRELOAD "LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libasan.so.4:/usr/lib/x86_64-linux-gnu/libasan.so.5:/usr/lib/x86_64-linux-gnu/libstdc++.so.6")
                else()
                    set(PRELOAD "LD_PRELOAD=/usr/lib64/libasan.so.4:/usr/lib64/libasan.so.5:/usr/lib64/libstdc++.so.6")
                endif()
                add_custom_command(
                        TARGET ${utTarget} POST_BUILD
                        COMMAND
                        COMMAND export LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}:${ASCEND_DIR}/compiler/lib64 &&
                        ${PRELOAD} ASAN_OPTIONS=detect_leaks=0 ./${utTarget}
                        COMMENT "Run fast op utest with asan"
                )
            else()
                add_custom_command(
                        TARGET ${utTarget} POST_BUILD
                        COMMAND export LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}:${ASCEND_OPENSDK_LIB}:${ASCEND_OPENSDK_LIB}/stub && ./${utTarget}
                        COMMENT "Run fast op utest"
                )
            endif()
        endif()
        if(${ENABLE_VALGRIND} STREQUAL "true")
            add_custom_command(
                    TARGET ${utTarget} POST_BUILD
                    COMMAND export LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}:${ASCEND_OPENSDK_LIB}:${ASCEND_OPENSDK_LIB}/stub && valgrind --undef-value-errors=no --leak-check=full ./${utTarget}
                    COMMENT "Run fast op utest with valgrind"
            )
        endif()
    endforeach ()

    add_custom_target(nn_op_kernel_ut DEPENDS ${fastOpUTest})
endif()