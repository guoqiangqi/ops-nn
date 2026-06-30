#!/bin/bash
# compile.sh for ops-nn
# 来源: CI/cann/pipeline/cann/ops-nn/scripts/ops-nn_compile.sh
# 说明: 按 task_name 路由：default/single/experimental/kirinx90/950/Pre_Compile

cd "${WORKSPACE}" || exit 1

echo "=== ops-nn compile ==="
echo "task_name=${task_name}"
echo "ARCH=$(uname -m)"

# GCC 版本设置
if [[ "${task_name}" == *ubuntu24* ]]; then
    sudo update-alternatives --set gcc /usr/bin/gcc-14 2>/dev/null || true
fi
gcc --version

# CANN 环境初始化
source /home/jenkins/Ascend/cann/bin/setenv.bash 2>/dev/null || true

# ccache 初始化
/usr/local/ccache/bin/ccache -z 2>/dev/null || true

set +e

# ops-nn: 按 task_name 路由
if [ "${task_name}" == "Pre_Compile" ]; then
    bash build.sh --pkg --ops="fatrelu_mul" --cann_3rd_lib_path="/home/jenkins/opensource"
elif [ "${GE_ST_RT2}" == "single" ]; then
    bash scripts/ci/check_pkg.sh "pr_filelist.txt" "-j16"
elif [ "${GE_ST_RT2}" == "experimental" ]; then
    bash build.sh --pkg --experimental --cann_3rd_lib_path="/home/jenkins/opensource" -j16
elif [ "${GE_ST_RT2}" == "kirinx90" ]; then
    bash build.sh --pkg --soc=kirinx90 --cann_3rd_lib_path="/home/jenkins/opensource" -j16
elif [[ "${task_name}" == *950* ]]; then
    bash scripts/ci/compile_ascend950_pkg.sh "pr_filelist.txt" "-j16" "--no_force"
else
    bash build.sh --pkg --cann_3rd_lib_path="/home/jenkins/opensource" -j16
fi
ret=$?

# 处理返回码
# 200 表示跳过编译（无变更），属于正常情况
if [ "$ret" -eq 200 ]; then
    echo "not need compile (skip)"
    mkdir -p build_out
    touch build_out/${package_name:-cann-ops-nn.run}
    exit 0
fi
if [ "$ret" -ne 0 ]; then
    echo "compile failed with exit code $ret"
    exit "$ret"
fi

# 重命名产物
if [ -n "${package_name}" ]; then
    compiled_pkg=$(ls "${WORKSPACE}/build_out"/*.run 2>/dev/null | head -n1)
    if [ -n "${compiled_pkg}" ]; then
        mv "${compiled_pkg}" "${WORKSPACE}/build_out/${package_name}"
    fi
fi

echo "ret=$ret" >> "$ATOMGIT_OUTPUT" 2>/dev/null || true
exit 0
