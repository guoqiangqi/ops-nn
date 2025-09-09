include_guard()  # 确保只加载一次
cmake_minimum_required(VERSION 3.16)
set(CMAKE_CXX_STANDARD 17)

set(op_tiling_include
    ${ASCEND_DIR}/runtime/highlevel_api
    ${ASCEND_DIR}/include/ascendc/highlevel_api
    ${NNOPBASE_INCLUDE}
    ${MSPROF_INCLUDE}
    ${JSON_INCLUDE}
    ${C_SEC_INCLUDE}
    ${METADEF_DIR}
    ${METADEF_INCLUDE}
    ${METADEF_INCLUDE}/common
    ${METADEF_INCLUDE}/common/util
    ${METADEF_INCLUDE}/external
    ${METADEF_INCLUDE}/external/graph
    ${METADEF_INCLUDE}/external/exe_graph
    ${METADEF_INCLUDE}/exe_graph
    ${ASCEND_DIR}/include
    )

function(GetFullKernelFile opName kernelFile fullKernelFile)
    set(tmpFullKernelFile ${OPS_NN_DIR}/build/tbe/ascendc/${opName}/${kernelFile})
    if (NOT EXISTS ${tmpFullKernelFile})
        message("${tmpFullKernelFile} not exists, to search file ${OPS_NN_DIR}/*/${opName}/op_kernel/${kernelFile}")
        file(GLOB kernelFiles "${OPS_NN_DIR}/*/${opName}/op_kernel/${kernelFile}")
        if (kernelFiles)
            list(GET kernelFiles 0 tmpFullKernelFile)
            message("kernel file is ${tmpFullKernelFile}")
        else()
            message("[ERROR] to search file ${OPS_NN_DIR}/*/${opName}/op_kernel/${kernelFile} failed")
        endif()
    endif ()
    set(fullKernelFile ${tmpFullKernelFile} PARENT_SCOPE)
endfunction()

set(fastOpTestSocVersions "")

set(test_helper_flag uth)
function(AddFastOpTestCaseV2 opName supportedSocVersion kernelFile caseFile otherCompileOptions)
    if (FAST_OP_COMPONENTS)
        string(REPLACE "," ";" KERNEL_UTS ${FAST_OP_COMPONENTS})
        message("all kernel ut:${KERNEL_UTS}")
        if(NOT ${opName} IN_LIST KERNEL_UTS)
            message("${opName} is not in current kernel ut:[${KERNEL_UTS}], will not run.")
            return()
        endif()
    endif()
    GetFullKernelFile(${opName} ${kernelFile} fullKernelFile)
    get_filename_component(kernelFilePath ${fullKernelFile} DIRECTORY)
    foreach(oriSocVersion ${supportedSocVersion})
        STRING(REPLACE "ascend" "Ascend" socVersion "${oriSocVersion}")
        set(opType "")
        # convert kernel stype to camel stype
        string(REPLACE "_" ";" tmp "${opName}")
        foreach(word IN LISTS tmp)
            string(SUBSTRING "${word}" 0 1 firstLetter)
            string(SUBSTRING "${word}" 1 -1 restOfWord)
            string(TOUPPER "${firstLetter}" firstLetter)
            string(TOLOWER "${restOfWord}" restOfWord)
            set(opType "${opType}${firstLetter}${restOfWord}")
        endforeach()

        string(LENGTH "${socVersion}" length)
        math(EXPR length "${length} - 1")
        string(SUBSTRING "${socVersion}" 0 ${length} shortSocVersion)
        message("opType: ${opType}, shortSocVersion: ${shortSocVersion}")
        set(socCase ${opName}_${socVersion})
        # string(REPLACE "," ";" tilingSrc "${tilingSrcFiles}")
        set(tiling_so ${socCase}_${test_helper_flag}_${opName}_tiling)
        file(GLOB_RECURSE EXTRA_TILING_FILES
            "${OPS_NN_DIR}/common/stub/op_tiling/*.cpp"
        )
        set(tiling_dependency_files
            ${EXTRA_TILING_FILES}
        )
        add_library(${tiling_so}_obj OBJECT
                ${tiling_dependency_files}
                )

        target_include_directories(${tiling_so}_obj PUBLIC
                ${OPS_NN_DIR}/common/include
                ${ASCEND_DIR}/${SYSTEM_PREFIX}/include/op_common/atvoss
                ${ASCEND_DIR}/${SYSTEM_PREFIX}/include/op_common
                ${ASCEND_DIR}/${SYSTEM_PREFIX}/include/op_common/op_host
                ${op_tiling_include}
                ${kernelFilePath}
                )

        # 从已有的$<TARGET_OBJECTS:${OPHOST_NAME}_tiling_obj>中拿源文件
        target_sources(${tiling_so}_obj PUBLIC
            $<TARGET_OBJECTS:${OPHOST_NAME}_tiling_obj>
        )

        target_link_libraries(${tiling_so}_obj PUBLIC
                tiling_test_common
                dlog
                $<$<TARGET_EXISTS:opsbase>:opsbase>
        )

        add_library(${tiling_so}_tmp SHARED
                $<TARGET_OBJECTS:${tiling_so}_obj>
                $<TARGET_OBJECTS:tiling_test_common>
        )

        add_library(${tiling_so} SHARED
                $<TARGET_OBJECTS:${tiling_so}_obj>
                $<TARGET_OBJECTS:tiling_test_common>
        )

        if(NOT ${CMAKE_BUILD_MODE} STREQUAL "FALSE")
            set(compile_opt_mode ${CMAKE_BUILD_MODE})
        else()
            set(compile_opt_mode -g)
        endif()
        target_compile_options(${tiling_so}_obj PUBLIC
                ${compile_opt_mode}
                -Dgoogle=ascend_private
                )
        target_link_libraries(${tiling_so}_tmp PRIVATE
                -Wl,--whole-archive
                rt2_registry_static
                -Wl,--no-as-needed
                ${tiling_so}_obj
                )
        target_link_libraries(${tiling_so} PRIVATE
                -Wl,--no-as-needed
                ${tiling_so}_obj
                )
        target_link_options(${tiling_so}_tmp PRIVATE
                $<IF:$<BOOL:${LLVM-LLD}>,-fuse-ld=lld,>)
        target_link_options(${tiling_so} PRIVATE
                $<IF:$<BOOL:${LLVM-LLD}>,-fuse-ld=lld,>)

        add_library(${socCase} SHARED
                ${fullKernelFile}
                ./${caseFile}
                )

        set(tilingFile ${CMAKE_CURRENT_BINARY_DIR}/${opName}_tiling_data.h)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${opName}_tiling_def.h")
            set(compileOptions -include "${CMAKE_CURRENT_SOURCE_DIR}/${opName}_tiling_def.h")
        else()
            set(compileOptions -include ${tilingFile})
        endif()
        set(CUSTOM_TILING_DATA_KEYS "")
        string(REGEX MATCH "-DUT_CUSTOM_TILING_DATA_KEYS=([^ ]+)" matchedPart "${otherCompileOptions}")
        if(CMAKE_MATCH_1)
            set(CUSTOM_TILING_DATA_KEYS ${CMAKE_MATCH_1})
            string(REGEX REPLACE "-DUT_CUSTOM_TILING_DATA_KEYS=[^ ]+" "" modifiedString ${otherCompileOptions})
            set(otherCompileOptions ${modifiedString})
        endif()
        string(REPLACE " " ";" options "${otherCompileOptions}")
        foreach(option IN LISTS options)
            set(compileOptions ${compileOptions} ${option})
        endforeach()
        message("compileOptions: ${compileOptions}")
        set(gen_tiling_head_file ${OPS_NN_DIR}/tests/ut/op_kernel/scripts/gen_tiling_head_file.sh)
        set(gen_tiling_so_path ${CMAKE_CURRENT_BINARY_DIR}/lib${tiling_so}_tmp.so)
        set(gen_tiling_head_tag ${socCase}_${test_helper_flag}_gen_head)
        set(gen_cmd "bash ${gen_tiling_head_file} ${opType} ${opName} ${gen_tiling_so_path} ${CUSTOM_TILING_DATA_KEYS}")
        message("gen tiling head file to ${tilingFile}, command:")
        message("${gen_cmd}")
        add_custom_command(OUTPUT ${tilingFile}
                COMMAND rm -f ${tilingFile}
                COMMAND bash -c ${gen_cmd}
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
                DEPENDS ${tiling_so}_tmp
                )

        add_custom_target(${gen_tiling_head_tag} ALL
                DEPENDS ${tilingFile}
                )

        add_dependencies(${socCase} ${gen_tiling_head_tag})

        target_compile_options(${socCase} PRIVATE -g ${compileOptions} -DUT_SOC_VERSION="${socVersion}"
                $<$<STREQUAL:${ENABLE_ASAN},true>:-fsanitize=address -fsanitize-recover=address,all -fno-omit-frame-pointer -g>
                )

        target_include_directories(${socCase} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/
                ${kernelFilePath}
                ${GTEST_INCLUDE}
                ${OPS_TEST_DIR}/ut/op_kernel
                ${ASCEND_DIR}/opensdk/opensdk/gtest/include
                ${ASCEND_DIR}/compiler/tikcpp/tikcfw
                ${ASCEND_DIR}/compiler/tikcpp/tikcfw/impl
                ${ASCEND_DIR}/compiler/tikcpp/tikcfw/interface
                ${ASCEND_DIR}/runtime/highlevel_api
                ${ASCEND_DIR}/include/ascendc/highlevel_api
                ${OPS_NN_DIR}/third_party/gtest/include
                )

        target_link_libraries(${socCase} PRIVATE
                $<BUILD_INTERFACE:intf_llt_pub>
                -Wl,--whole-archive
                -Wl,--no-as-needed
                ${PRIVATE_L_NO_TIKICPULIB}
                tiling_api
                -Wl,--as-needed
                -Wl,--no-whole-archive
                tikicpulib::${socVersion}
                ${tiling_so}
                )
        if(NOT TARGET ${test_helper_flag}_fast_op_obj_${oriSocVersion})
            add_library(${test_helper_flag}_fast_op_obj_${oriSocVersion} SHARED)
            target_link_libraries(${test_helper_flag}_fast_op_obj_${oriSocVersion}
                PRIVATE
                gcov
                -Wl,--whole-archive
                tiling_api
                -Wl,--no-whole-archive
            )
        endif()
        list(FIND fastOpTestSocVersions "${oriSocVersion}" index)
        if(index EQUAL -1)
            set(fastOpTestSocVersions ${fastOpTestSocVersions} ${oriSocVersion})
        endif()
        message(STATUS "=== Debug add<${test_helper_flag}_fast_op_obj_${oriSocVersion}> ${socCase}")
        target_sources(${test_helper_flag}_fast_op_obj_${oriSocVersion} PRIVATE $<TARGET_OBJECTS:${socCase}>)
    endforeach()
endfunction()

function(AddOpTestCase opName supportedSocVersion otherCompileOptions)
    AddFastOpTestCaseV2(${opName} "${supportedSocVersion}" "${opName}.cpp" "test_${opName}.cpp" "${otherCompileOptions}")
endfunction()