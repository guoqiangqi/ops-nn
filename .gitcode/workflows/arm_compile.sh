#!/bin/bash


cd ${WORKSPACE}
case "${task_name}" in
    *ubuntu24*)
        sudo update-alternatives --set gcc /usr/bin/gcc-14
        ;;
esac
case "${task_name}" in
    Pre_compile)
        cd ${WORKSPACE}
        echo $(grep -E "^VERSION_ID=" /etc/os-release | cut -d'"' -f2)
        source /home/jenkins/Ascend/cann/bin/setenv.bash
        bash build.sh --pkg --ops="fatrelu_mul" --cann_3rd_lib_path=/home/jenkins/opensource
        echo "build fatrelu_mul"
        ls build_out
        mv build_out/*.run ${WORKSPACE}/build_out/cann-ops-nn-fatrelu_mul_linux-aarch64.run
        ls build_out
        exit 0
        set -e
        ret=$?
        ;;
    compile_single*)
        cd ${WORKSPACE}
        echo $(grep -E "^VERSION_ID=" /etc/os-release | cut -d'"' -f2)
        if [[ -f "/opt/rh/devtoolset-7/enable" ]]; then
            echo "source devtoolset"
            source /opt/rh/devtoolset-7/enable
        fi
        source /home/jenkins/Ascend/cann/bin/setenv.bash
        set -e
        if [ "${target_branch}" = "master" ];then
            export ASCEND_3RD_LIB_PATH=/home/jenkins/opensource
            bash scripts/ci/check_pkg.sh "pr_filelist.txt" "-j16"
            echo "exec cmd: [bash scripts/ci/check_pkg.sh pr_filelist.txt]"
            exit 0
        else
            echo "not need build single"
            mkdir single
            touch single.tar.gz
            exit 0
        fi
        ret=$?
        ;;
    arm_compile*)
        cd ${WORKSPACE}
        source /home/jenkins/Ascend/cann/bin/setenv.bash
        set -e
        bash build.sh --pkg --jit --cann_3rd_lib_path=/home/jenkins/opensource -j16
        echo "exec cmd: [bash build.sh --pkg --jit --cann_3rd_lib_path=/home/jenkins/opensource -j16]"
        ret=$?
        ;;  
    Compile_Ascend_experimental)
        cd ${WORKSPACE}
        source /home/jenkins/Ascend/cann/bin/setenv.bash
        set -e
        sh scripts/ci/check_experimental_pkg.sh "pr_filelist.txt"
        echo "exec cmd: [sh scripts/ci/check_experimental_pkg.sh pr_filelist.txt]"
        if [ ! -f "build_out/"*.run ]; then
            mkdir -p build_out
            touch build_out/cann-ops-nn-experimental_linux-aarch64.run
        fi
        ret=$?
        ;;
    Compile_Ascend_ARM_950)
        cd ${WORKSPACE}
        source /home/jenkins/Ascend/cann/bin/setenv.bash
        set -e
        bash scripts/ci/compile_ascend950_pkg.sh "pr_filelist.txt" "-j16" "-force_jit" "--no_force"
        bash scripts/ci/compile_ascend950_pkg.sh pr_filelist.txt -force_jit || {
            echo "exec cmd: [bash scripts/ci/compile_ascend950_pkg.sh pr_filelist.txt -force_jit] 执行失败"
            exit 1
        }
        compile_package_name=$(ls "${WORKSPACE}/build_out/" |grep -E "*.run$"|head -n1)
        if [[ -z "${compile_package_name}" ]]; then
            echo "not need build 950"
            mkdir build_out
            touch build_out/cann-ops-nn-950_linux-aarch64.run
        fi
        exit 0
        ret=$?
        ;;
esac

# 200 表示跳过编译，属于正常情况
if [ $ret -eq 200 ]; then
    echo "not need compile"
    mkdir build_out
    touch build_out/${package_name}
    exit 0
fi