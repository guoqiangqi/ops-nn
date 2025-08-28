#!/bin/bash
# Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
# This File is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
# Please refer to the Licence for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

set -e
RELEASE_TARGET="ophost,opapi,opgraph"
UT_TARGETS=("ophost_test" "opapi_test" "opgraph_test" "opkernel_test")

dotted_line="----------------------------------------------------------------"
export BASE_PATH=$(cd "$(dirname $0)"; pwd)
export BUILD_PATH="${BASE_PATH}/build"
REPOSITORY_NAME="nn"
CMAKE_HOST_PATH="${BUILD_PATH}/nn"

CORE_NUMS=$(cat /proc/cpuinfo| grep "processor"| wc -l)

logging()
{
  local current_time=`date +"%Y-%m-%d %H:%M:%S"`
  echo "[$current_time] "$1
}

# print usage message
usage()
{
  echo "build script for ops-nn repository"
  echo "Usage:"
  echo "    bash build.sh [-h] [-j[n]] [-v] [-O[n]] [-g] [-u] "
  echo ""
  echo ""
  echo "Options:"
  echo      $dotted_line
  echo "    Build parameters "
  echo      $dotted_line
  echo "    -h Print usage"
  echo "    -j[n] Compile thread nums, default is 8"
  echo "    -v Cmake compile verbose"
  echo "    -g GCC compiler prefix, used to specify the compiler toolchain"
  echo "    -O[n] Compile optimization options, support [O0 O1 O2 O3]"
  echo "    -u Compile all ut"
  echo      $dotted_line
  echo "    example, Build ops_cpp_proto_utest with O3 level compilation optimization and do not execute."
  echo "    ./build.sh --ops_cpp_proto_utest --noexec"
  echo      $dotted_line
  echo "    The following are all supported arguments:"
  echo      $dotted_line
  echo "    --debug build with debug mode"
  echo "    --cov When building uTest locally, count the coverage."
  echo "    --noexec Only compile ut, do not execute the compiled executable file"
  echo "    --make_clean make clean"
  echo "    --make_clean_all make clean and delete related file"
  echo "    --disable_asan disable asan"
  echo "    --valgrind run ut with valgrind. This option will disable asan, noexec and run utest by valgrind"
  echo ""
  echo "    --ops Compile specified operator, use snake name, like: --ops=add,add_lora, use ',' to separate different operator"
  echo "    --soc Compile binary with specified Ascend SoC, like: --soc=ascend310p,ascend910b, use ',' to separate different SoC"
  echo "    --vendor_name Specify the custom operator package vendor name, like: --vendor_name=customize, default to customize"
  echo "    --aicpu build aicpu task"
  echo "    --opgraph build opgraph"
  echo "    --opapi build opapi_nn.so"
  echo "    --ophost build ophost_nn.so"
  echo "    --opkernel build binary kernel"
  echo "    --package build run package"
  echo "to be continued ..."
}

checkopts()
{
  THREAD_NUM=8
  VERBOSE=""
  BUILD_MODE=""
  GCC_PREFIX=""
  COMPILED_OPS=""
  UT_MODE=FALSE
  UT_TEST_ALL=FALSE
  CHANGED_FILES=""
  CI_MODE=FALSE
  COMPUTE_UNIT=""
  VENDOR_NAME=""

  ENABLE_DEBUG=FALSE
  ENABLE_CONVERAGE=FALSE
  ENABLE_UT_EXEC=TRUE
  ENABLE_ASAN=TRUE
  ENABLE_VALGRIND=FALSE
  ENABLE_BINARY=FALSE
  ENABLE_CUSTOM=FALSE
  ENABLE_PACKAGE=FALSE
  AICPU_ONLY=FALSE
  OP_API_UT=FALSE
  OP_HOST_UT=FALSE
  OP_GRAPH_UT=FALSE
  OP_KERNEL_UT=FALSE
  WITH_CUSTOM_OP=FALSE
  ENABLE_CREATE_LIB=FALSE
  BUILD_LIB=""
  ENABLE_PACKAGING_RUN=FALSE

  local num_args=$#
  if [ $num_args -eq 0 ]; then
    ENABLE_PACKAGING_RUN=TRUE
  fi

  # Process the options
  while getopts 'hj:vO:g:uf:-:' opt
  do
    case "${opt}" in
      h) usage;exit 0;;
      j) THREAD_NUM=$OPTARG;;
      v) VERBOSE="VERBOSE=1";;
      O) BUILD_MODE="-O$OPTARG";;
      g) GCC_PREFIX=$OPTARG;;
      u) UT_TEST_ALL=TRUE;UT_MODE=TRUE;;
      f) CHANGED_FILES=$OPTARG;CI_MODE=TRUE;;
      -) case $OPTARG in
          ops=*)          COMPILED_OPS=${OPTARG#*=};ENABLE_CUSTOM=TRUE;;
          soc=*)          COMPUTE_UNIT=${OPTARG#*=};ENABLE_CUSTOM=TRUE;;
          vendor_name=*)  VENDOR_NAME=${OPTARG#*=};ENABLE_CUSTOM=TRUE;;
          debug)          ENABLE_DEBUG=TRUE;;
          cov)            ENABLE_CONVERAGE=TRUE;;
          noexec)         ENABLE_UT_EXEC=FALSE;;
          aicpu)          AICPU_ONLY=TRUE;;
          opkernel)       ENABLE_BINARY=TRUE;;
          package)        ENABLE_PACKAGE=TRUE;;
          disable_asan)   ENABLE_ASAN=FALSE;;
          valgrind)       ENABLE_VALGRIND=TRUE;ENABLE_UT_EXEC=FALSE;ENABLE_DEBUG=TRUE;ENABLE_ASAN=FALSE;;
          make_clean_all) exit 0;;
          make_clean)     exit 0;;
          *)
            if [[ "$OPTARG" == *"_test" ]]; then
              OPTARG="${OPTARG%_test}"
              UT_MODE=TRUE
               if [[ "$OPTARG" =~ "pass" ]];then
                PASS_UT=TRUE
              elif [[ "$OPTARG" =~ "host" ]];then
                OP_HOST_UT=TRUE
              elif [[ "$OPTARG" =~ "opapi" ||  "$OPTARG" =~ "op_api" ]];then
                OP_API_UT=TRUE
              fi
              BUILD_LIB=$OPTARG
            elif [[ "$RELEASE_TARGET" =~ "$OPTARG" ]];then
              UT_TEST_ALL=FALSE
              BUILD_LIB="$OPTARG"_"$REPOSITORY_NAME"
              ENABLE_CREATE_LIB=TRUE
            else
              logging "Undefined option: $OPTARG"
              usage
              exit 1
            fi
          esac;;
      *) logging "Undefined option: ${opt}"
         usage
         exit 1 ;;
    esac
  done
  
  if [[ "$UT_MODE" == "TRUE" ]]; then
    UT_TEST_ALL=TRUE
    if [[ "$OP_HOST" == "TRUE" ]]; then
      OP_HOST_UT=TRUE
      UT_TEST_ALL=FALSE
    fi
    if [[ "$OP_API" == "TRUE" ]]; then
      OP_API_UT=TRUE
      UT_TEST_ALL=FALSE
    fi
    if [[ "$OP_GRAPH" == "TRUE" ]]; then
      OP_GRAPH_UT=TRUE
      UT_TEST_ALL=FALSE
    fi
    if [[ "$OP_KERNEL" == "TRUE" ]]; then
      OP_KERNEL_UT=TRUE
      UT_TEST_ALL=FALSE
    fi
    if [[ "$UT_TEST_ALL" == "TRUE" ]] || [[ "$OP_HOST_UT" == "TRUE" ]]; then
      UT_TARGES+=("${REPOSITORY_NAME}_op_host_ut")
    fi
  fi

}

binary_cmake_args()
{
  CMAKE_ARGS="$CMAKE_ARGS -DENABLE_BINARY_PACKAGE=TRUE"
  if [[ -n $COMPILED_OPS ]];then
    COMPILED_OPS="${COMPILED_OPS//,/;}"
    CMAKE_ARGS="$CMAKE_ARGS -DASCEND_OP_NAME=$COMPILED_OPS"
  fi
  if [[ -n $COMPUTE_UNIT ]];then
    COMPUTE_UNIT="${COMPUTE_UNIT//,/;}"
    CMAKE_ARGS="$CMAKE_ARGS -DASCEND_COMPUTE_UNIT=$COMPUTE_UNIT"
  fi
  if [[ -n $VENDOR_NAME ]];then
    CMAKE_ARGS="$CMAKE_ARGS -Dvendor_name=$VENDOR_NAME"
  fi
}

assemble_cmake_args()
{
  CMAKE_ARGS="-DBUILD_PATH=$BUILD_PATH"
  if [[ "$ENABLE_ASAN" == "TRUE" ]]; then
    CMAKE_ARGS="$CMAKE_ARGS -DENABLE_ASAN=TRUE"
  else
    CMAKE_ARGS="$CMAKE_ARGS -DENABLE_ASAN=FALSE"
  fi
  if [[ "$ENABLE_VALGRIND" == "TRUE" ]]; then
    CMAKE_ARGS="$CMAKE_ARGS -DVALGRIND=TRUE"
  else
    CMAKE_ARGS="$CMAKE_ARGS -DVALGRIND=FALSE"
  fi
  if [[ "$ENABLE_CUSTOM" == "TRUE" ]]; then
    CMAKE_ARGS="$CMAKE_ARGS -DENABLE_CUSTOM=TRUE"
  fi
  if [[ "$ENABLE_PACKAGE" == "TRUE" ]]; then
    CMAKE_ARGS="$CMAKE_ARGS -DENABLE_PACKAGE=TRUE"
  fi
  if [[ "$ENABLE_BINARY" == "TRUE" || "$ENABLE_CUSTOM" == "TRUE" ]]; then
    binary_cmake_args
  fi
  if [[ "$ENABLE_PACKAGING_RUN" =~ "TRUE" ]]; then
    CMAKE_ARGS="$CMAKE_ARGS -DENABLE_PACKAGING_RUN=TRUE"
  fi
  if [[ "$UT_MODE" == "TRUE" ]]; then
    CMAKE_ARGS="$CMAKE_ARGS -DENABLE_TEST=TRUE"
  fi
  if [[ "$OP_HOST_UT" == "TRUE" ]]; then
    CMAKE_ARGS="$CMAKE_ARGS -DOP_HOST_UT=TRUE"
  fi
  if [[ "$OP_API_UT" == "TRUE" ]]; then
    CMAKE_ARGS="$CMAKE_ARGS -DOP_API_UT=TRUE"
  fi
  if [[ "$OP_GRAPH_UT" == "TRUE" ]]; then
    CMAKE_ARGS="$CMAKE_ARGS -DOP_GRAPH_UT=TRUE"
  fi
  if [[ "$OP_KERNEL_UT" == "TRUE" ]]; then
    CMAKE_ARGS="$CMAKE_ARGS -DOP_KERNEL_UT=TRUE"
  fi
  if [[ "$UT_TEST_ALL" == "TRUE" ]]; then
      CMAKE_ARGS="$CMAKE_ARGS -DUT_TEST_ALL=TRUE"
  fi
  if [[ "$ENABLE_UT_EXEC" == "TRUE" ]]; then
    CMAKE_ARGS="$CMAKE_ARGS -DENABLE_UT_EXEC=TRUE"
  fi
}

build_lib()
{
  echo $dotted_line
  echo "Start to build lib ${BUILD_LIB}"
  git submodule init && git submodule update
  if [ ! -d "${CMAKE_HOST_PATH}" ];then
    mkdir -p "${CMAKE_HOST_PATH}"
  fi
  echo ${CMAKE_ARGS}
  cd "${CMAKE_HOST_PATH}" && cmake ${CMAKE_ARGS} ../..
  cmake --build . --target ${BUILD_LIB} -- ${VERBOSE} -j $THREAD_NUM
  if [[ "$ENABLE_CONVERAGE" =~ "TRUE" ]];then
    cmake --build . --target generate_ops_cpp_cov -- -j $THREAD_NUM
  fi
  echo $dotted_line
  echo "Build lib ${BUILD_LIB} success"
  echo $dotted_line
}

build_binary()
{
  echo $dotted_line
  echo "Start to build binary"
  if [ ! -d "${BUILD_PATH}" ];then
    mkdir -p "${BUILD_PATH}"
  fi
  echo ${CMAKE_ARGS}
  cd "${BUILD_PATH}"
  echo "--------------- prepare build start ---------------"
  cmake .. ${CMAKE_ARGS}
  cmake --build . --target opbuild_gen_aclnn -- ${VERBOSE} -j $THREAD_NUM
  if [ $? -ne 0 ]; then exit 1; fi
  cmake --build . --target ascendc_impl_gen -- ${VERBOSE} -j $THREAD_NUM
  if [ $? -ne 0 ]; then exit 1; fi
  cmake --build . --target gen_bin_scripts -- ${VERBOSE} -j $THREAD_NUM
  if [ $? -ne 0 ]; then exit 1; fi
  echo "--------------- prepare build end ---------------"

  echo "--------------- binary build start ---------------"
  cmake .. ${CMAKE_ARGS}
  cmake --build . --target binary -- ${VERBOSE} -j1  # TODO: fix -j1
  if [ $? -ne 0 ]; then
    echo "[ERROR] Kernel compile failed!" && exit 1;
  fi
  cmake --build . --target gen_bin_info_config -- ${VERBOSE} -j $THREAD_NUM
  if [ $? -ne 0 ]; then exit 1; fi
  echo "--------------- binary build end ---------------"

  if [[ "$ENABLE_PACKAGE" == "TRUE" ]];then
    echo "--------------- build package start ---------------"
    cmake --build . --target package -- ${VERBOSE} -j $THREAD_NUM
    echo "--------------- build package end ---------------"
  fi
  echo "Build binary success"
  echo $dotted_line
}

packaging_run()
{
  echo "packaging run"
  if [ -d build ];then
    cd build
    rm -rf ./*
  else
    mkdir build
    cd build
  fi
  cmake .. ${CMAKE_ARGS}
  make package
  if [ -f _CPack_Packages/Linux/External/nn-*-Linux/CANN*.run ];then
    cp _CPack_Packages/Linux/External/nn-*-Linux/CANN*.run .
  else
    echo "package ops_nn run failed"
    exit 1
  fi
}

build_ut() {
  echo $dotted_line
  echo "Start to build ut"
  # <dbg_llh> 删除

  git submodule init && git submodule update
  if [ ! -d "${CMAKE_HOST_PATH}" ]; then
    mkdir -p "${CMAKE_HOST_PATH}"
  fi
  echo ${CMAKE_ARGS}
  cd "${CMAKE_HOST_PATH}" && cmake ${CMAKE_ARGS} ../..
  cmake --build . --target ${UT_TARGES[@]} -- ${VERBOSE} -j $core_nums
  if [[ "$cov" =~ "TRUE" ]];then
    cmake --build . --target generate_ops_cpp_cov -- -j $core_nums
  fi
}

main()
{
  checkopts "$@"
  if [ "$THREAD_NUM" -gt "$CORE_NUMS" ];then
    echo "compile thread num:$THREAD_NUM over core num:$CORE_NUMS, adjust to core num"
    THREAD_NUM=$CORE_NUMS
  fi
  assemble_cmake_args
  if [ "$ENABLE_CREATE_LIB" == "TRUE" ];then
    build_lib $@
  fi
  if [[ "$ENABLE_BINARY" == "TRUE" || "$ENABLE_CUSTOM" == "TRUE" || "$ENABLE_PACKAGE" == "TRUE" ]];then
    build_binary $@
  fi
  if [ "$ENABLE_PACKAGING_RUN" == "TRUE" ];then
    packaging_run
  fi
  if [[ "$UT_MODE" == "TRUE" ]]; then
    build_ut $@
  fi
}

set -o pipefail
if [[ "$@" == "-h" ]];then
  main "$@"
else
  main "$@"| gawk '{print strftime("[%Y-%m-%d %H:%M:%S]"), $0}'
fi