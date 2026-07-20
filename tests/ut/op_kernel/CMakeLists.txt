# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the License in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)

if(UT_TEST_ALL OR OP_KERNEL_UT)
    ## set variables
    set(OP_KERNEL_UT_EXE ${PKG_NAME}_op_kernel_ut)

    ## add opkernel ut cases dynamic lib: libnn_op_kernel_ut_cases.so
    add_opkernel_ut_modules(${OP_KERNEL_MODULE_NAME})

    # ===========================================================================
    # Per-op executable mode: each operator gets its own binary for isolation.
    # Prevents: large binary addr2line hang, memory leak cascade, crash cascade.
    # ===========================================================================
    option(OPKERNEL_UT_PER_OP "Build and run per-operator executables for isolation" ON)

    if(OPKERNEL_UT_PER_OP)
        get_property(_per_op_data GLOBAL PROPERTY OPKERNEL_UT_PER_OP_DATA)
        set(_all_per_op_exes "")
        set(_per_op_manifest "${CMAKE_CURRENT_BINARY_DIR}/per_op_manifest.txt")
        file(WRITE ${_per_op_manifest} "")

        foreach(_entry ${_per_op_data})
            # _entry format: opName||oriSocVersion||obj_libs(pipe-separated)||tiling_so_path
            string(REPLACE "||" ";" _fields "${_entry}")
            list(GET _fields 0 _op_name)
            list(GET _fields 1 _ori_soc_version)
            list(GET _fields 2 _obj_libs_str)
            list(GET _fields 3 _tiling_so_path)
            string(REPLACE "|" ";" _obj_libs "${_obj_libs_str}")

            set(_exe_name "${OP_KERNEL_UT_EXE}_${_op_name}_${_ori_soc_version}")
            list(APPEND _all_per_op_exes ${_exe_name})

            add_executable(${_exe_name} test_op_kernel_main.cpp)
            target_include_directories(${_exe_name} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}
                ${ASCEND_DIR}/${SYSTEM_PREFIX}/pkg_inc
            )
            # Link only this op's object libs (not all ops)
            foreach(_lib ${_obj_libs})
                target_link_libraries(${_exe_name} PRIVATE
                    -Wl,--no-as-needed
                    ${_lib}
                )
            endforeach()
            target_link_libraries(${_exe_name} PRIVATE
                    $<BUILD_INTERFACE:intf_llt_pub_asan>
                    -Wl,--no-as-needed
                        ${OP_KERNEL_MODULE_NAME}_${_ori_soc_version}_cases
                    -Wl,--as-needed
                    graph
                    gtest
                    tikicpulib::${_ori_soc_version}
                    opp_registry
                    metadef
                    register
                    )

            # Record manifest entry: exe_name|tiling_so_path|op_name
            file(APPEND ${_per_op_manifest} "${_exe_name}|${_tiling_so_path}|${_op_name}\n")
        endforeach()

        # Create runner script target
        set(_runner_script ${CMAKE_SOURCE_DIR}/scripts/ci/run_opkernel_ut.sh)
        set(_ut_dir ${CMAKE_CURRENT_BINARY_DIR})
        set(_run_target "${OP_KERNEL_UT_EXE}_run")

        # Pass env vars to runner script
        set(_run_env "BUILD_PATH=${BUILD_PATH}")
        if(ENABLE_ASAN)
            list(APPEND _run_env "ENABLE_ASAN=TRUE")
        else()
            list(APPEND _run_env "ENABLE_ASAN=FALSE")
        endif()
        if(ENABLE_VALGRIND)
            list(APPEND _run_env "ENABLE_VALGRIND=TRUE")
        endif()

        add_custom_target(${_run_target}
            COMMAND ${CMAKE_COMMAND} -E env ${_run_env}
                    ${_runner_script} ${_ut_dir} ${_per_op_manifest}
            DEPENDS ${_all_per_op_exes}
            WORKING_DIRECTORY ${_ut_dir}
            COMMENT "Run per-operator kernel UT sequentially with isolation"
        )

        # The aggregate target depends on all per-op exes being built (not run)
        add_custom_target(${OP_KERNEL_UT_EXE} DEPENDS ${_all_per_op_exes})

        if(ENABLE_UT_EXEC)
            # When ENABLE_UT_EXEC, the run target is the main entry point
            add_dependencies(${OP_KERNEL_UT_EXE} ${_run_target})
        endif()

    else()
        ## Legacy mode: single binary per socVersion with all ops linked together

        ## add op kernel ut exe for each socVersion
        foreach (socVersion ${fastOpTestSocVersions})
            ## append all exe
            set(AllSocVersion_OP_KERNEL_UT_EXE ${AllSocVersion_OP_KERNEL_UT_EXE} ${OP_KERNEL_UT_EXE}_${socVersion})

            ## add opkernel ut exe for socVersion
            add_executable(${OP_KERNEL_UT_EXE}_${socVersion}
                test_op_kernel_main.cpp
            )
            target_include_directories(${OP_KERNEL_UT_EXE}_${socVersion} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}
                ${ASCEND_DIR}/${SYSTEM_PREFIX}/pkg_inc
            )
            get_property(lib_list GLOBAL PROPERTY OPKERNEL_OBJECT_LIBS)
            foreach(lib_name ${lib_list})
                target_link_libraries(${OP_KERNEL_UT_EXE}_${socVersion} PRIVATE
                        -Wl,--no-as-needed
                        ${lib_name}
                        )
            endforeach()
            target_link_libraries(${OP_KERNEL_UT_EXE}_${socVersion} PRIVATE
                    $<BUILD_INTERFACE:intf_llt_pub_asan>
                    -Wl,--no-as-needed
                        ${OP_KERNEL_MODULE_NAME}_${socVersion}_cases
                    -Wl,--as-needed
                    graph
                    gtest
                    tikicpulib::${socVersion}
                    opp_registry
                    metadef
                    register
                    )

            if(ENABLE_UT_EXEC)
                if(ENABLE_ASAN)
                    execute_process(
                        COMMAND ${CMAKE_C_COMPILER} -print-file-name=libasan.so
                        OUTPUT_VARIABLE LIBASAN_PATH
                        OUTPUT_STRIP_TRAILING_WHITESPACE
                        RESULT_VARIABLE result
                    )
                    if(NOT result EQUAL 0)
                        message(FATAL_ERROR "compiler not support asan, please disable asan")
                    endif()
                    set(PRELOAD "LD_PRELOAD=${LIBASAN_PATH}:/usr/lib/x86_64-linux-gnu/libstdc++.so.6")
                    add_custom_command(
                            TARGET ${OP_KERNEL_UT_EXE}_${socVersion} POST_BUILD
                            COMMAND
                            COMMAND export LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH} &&
                            ${PRELOAD} ASAN_OPTIONS=detect_leaks=0 ./${OP_KERNEL_UT_EXE}_${socVersion}
                            COMMENT "Run fast op utest with asan"
                    )
                else()
                    add_custom_command(
                            TARGET ${OP_KERNEL_UT_EXE}_${socVersion} POST_BUILD
                            COMMAND export LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH} && ./${OP_KERNEL_UT_EXE}_${socVersion}
                            COMMENT "Run fast op utest"
                    )
                endif()
            endif()
            if(ENABLE_VALGRIND)
                add_custom_command(
                        TARGET ${OP_KERNEL_UT_EXE}_${socVersion} POST_BUILD
                        COMMAND export LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH} && valgrind --undef-value-errors=no --leak-check=full ./${OP_KERNEL_UT_EXE}_${socVersion}
                        COMMENT "Run fast op utest with valgrind"
                )
            endif()
        endforeach ()

        add_custom_target(${OP_KERNEL_UT_EXE} DEPENDS ${AllSocVersion_OP_KERNEL_UT_EXE})
    endif()

endif()
