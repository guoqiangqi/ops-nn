#!/usr/bin/env bash
set -euo pipefail

scriptDir="$(cd "$(dirname "$0")" && pwd)"
repoRoot="$(cd "${scriptDir}/../../../../.." && pwd)"
cannRoot="/home/developer/Ascend/cann-9.0.0"
probeBuildDir="$(mktemp -d /tmp/f09_description_compatibility_probe.XXXXXX)"
sourceFile="${scriptDir}/f09_description_compatibility_probe.cpp"
objectFile="${probeBuildDir}/f09_description_compatibility_probe.o"
binaryFile="${probeBuildDir}/f09_description_compatibility_probe"

/usr/bin/c++ -D_GLIBCXX_USE_CXX11_ABI=0 \
  -I"${repoRoot}" \
  -I"${repoRoot}/tests/ut/op_api/stub" \
  -I"${repoRoot}/tests/ut/common" \
  -I"${repoRoot}/third_party/json/include" \
  -I"${repoRoot}/third_party/opbase/include" \
  -I"${repoRoot}/third_party/opbase/include/op_common" \
  -I"${repoRoot}/third_party/opbase/include/op_common/op_host" \
  -I"${repoRoot}/third_party/opbase/pkg_inc" \
  -I"${repoRoot}/third_party/opbase/pkg_inc/op_common" \
  -I"${repoRoot}/third_party/opbase/pkg_inc/op_common/op_host" \
  -I"${repoRoot}/common/graph_fusion" \
  -I"${repoRoot}/common/inc" \
  -I"${cannRoot}/include/external" \
  -I"${cannRoot}/include/exe_graph" \
  -I"${cannRoot}/include/base/context_builder" \
  -I"${cannRoot}/include/ge" \
  -I"${cannRoot}/include/aclnn" \
  -I"${repoRoot}/build/es_packages/include/es_math" \
  -I"${repoRoot}/build/es_packages/include/es_nn" \
  -I"${repoRoot}/build/common/stub/op_graph/es_math_build/generated_code" \
  -I"${repoRoot}/build/es_packages_math/include/es_math" \
  -I"${repoRoot}/build/tests/ut/op_graph/es_nn_build/generated_code" \
  -isystem "${cannRoot}/include" \
  -isystem "${cannRoot}/pkg_inc/base" \
  -O0 -fPIC -fno-access-control -g -w -std=c++17 \
  -o "${objectFile}" -c "${sourceFile}"

/usr/bin/c++ "${objectFile}" -o "${binaryFile}" \
  -L"${repoRoot}/build/tests/ut/op_host" \
  -L"${repoRoot}/build/tests/ut/op_graph" \
  -L"${repoRoot}/build/common/stub/op_graph" \
  -L"${cannRoot}/aarch64-linux/lib64" \
  -L"${cannRoot}/lib64" \
  -lophost_nn_ut -Wl,--no-as-needed -lplatform -lge_common -lopp_registry \
  -lgraph_base -lgraph -lge_compiler -lregister -les_nn -les_math \
  -leager_style_graph_builder_base -lexe_graph -lascendalog -lunified_dlog \
  -lacl_rt -lrt2_registry -lerror_manager -lmmpa -lmetadef -lc_sec -ldl \
  -lgcov -lpthread \
  -Wl,-rpath,"${repoRoot}/build/tests/ut/op_graph:${repoRoot}/build/common/stub/op_graph:${repoRoot}/build/tests/ut/op_host:${cannRoot}/aarch64-linux/lib64:${cannRoot}/lib64"

env LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${repoRoot}/build/tests/ut/op_graph:${repoRoot}/build/common/stub/op_graph:${repoRoot}/build/tests/ut/op_host:${cannRoot}/aarch64-linux/devlib/linux/x86_64:${cannRoot}/aarch64-linux/lib64:${cannRoot}/lib64" \
  "${binaryFile}"
