#!/bin/bash

cd ${WORKSPACE}
echo $(grep -E "^VERSION_ID=" /etc/os-release | cut -d'"' -f2)
case "${task_name}" in
    *ubuntu24*)
        sudo update-alternatives --set gcc /usr/bin/gcc-14
        ;;
esac
case "${task_name}" in
    x86_compile*)
        if [[ -f "/opt/rh/devtoolset-7/enable" ]]; then
            echo "source devtoolset"
            source /opt/rh/devtoolset-7/enable
        fi
        cd ${WORKSPACE}
        echo $(grep -E "^VERSION_ID=" /etc/os-release | cut -d'"' -f2)
        source /home/jenkins/Ascend/cann/bin/setenv.bash
        set -e
        bash build.sh --pkg --jit --cann_3rd_lib_path=/home/jenkins/opensource -j16
        echo "exec cmd: [bash build.sh --pkg --soc=kirinx90 --cann_3rd_lib_path=${ASCEND_3RD_LIB_PATH} -j16]"
        ret=$?
        ;;
    x86_compile_ubuntu24)
        echo $(grep -E "^VERSION_ID=" /etc/os-release | cut -d'"' -f2)
        sudo update-alternatives --set gcc /usr/bin/gcc-14
        gcc --version
        source /home/jenkins/Ascend/cann/bin/setenv.bash
        set -e
        sed -i "1i set(CMAKE_EXPORT_COMPILE_COMMANDS ON)" "CMakeLists.txt"
        bash build.sh --pkg --jit --cann_3rd_lib_path=/home/jenkins/opensource -j16
        echo "exec cmd: [bash build.sh --pkg --jit --cann_3rd_lib_path=/home/jenkins/opensource -j16]"
        ret=$?
        ;;
    X86_monitor_910b)
        cd ${WORKSPACE}
        echo $(grep -E "^VERSION_ID=" /etc/os-release | cut -d'"' -f2)
        source /home/jenkins/Ascend/cann/bin/setenv.bash
        set -e
        bash build.sh --pkg --jit --cann_3rd_lib_path=/home/jenkins/opensource -j16 --soc=ascend910b
        echo "exec cmd: [bash build.sh --pkg --jit -j16 --soc=ascend910b]"
        ret=$?
        ;;  
    X86_monitor_910c)
        cd ${WORKSPACE}
        echo $(grep -E "^VERSION_ID=" /etc/os-release | cut -d'"' -f2)
        source /home/jenkins/Ascend/cann/bin/setenv.bash
        set -e
        bash build.sh --pkg --jit --cann_3rd_lib_path=/home/jenkins/opensource -j16 --soc=ascend910_93
        echo "exec cmd: [bash build.sh --pkg --jit -j16 --soc=ascend910_93]"
        ret=$?
        ;;
    X86_monitor_950)
        cd ${WORKSPACE}
        echo $(grep -E "^VERSION_ID=" /etc/os-release | cut -d'"' -f2)
        source /home/jenkins/Ascend/cann/bin/setenv.bash
        set -e
        bash build.sh --pkg --jit --cann_3rd_lib_path=/home/jenkins/opensource -j16 --soc=ascend950
        echo "exec cmd: [bash build.sh --pkg --jit -j16 --soc=ascend950]"
        ret=$?
        ;;
    Compile_Ascend_X86_950*)
        cd ${{ steps.process_checkout.outputs.path }}
        source /home/jenkins/Ascend/cann/bin/setenv.bash
        set -e
        export ASCEND_3RD_LIB_PATH=/home/jenkins/opensource
        bash scripts/ci/compile_ascend950_pkg.sh "pr_filelist.txt" "-j16" "--no_force"
        bash scripts/ci/compile_ascend950_pkg.sh pr_filelist.txt || {
            echo "exec cmd: [bash scripts/ci/compile_ascend950_pkg.sh pr_filelist.txt] 执行失败"
            exit 1
        }
        ret=$?
        ;;
esac



case "${task_name}|${GIT_TARGET_BRANCH}" in
    Compile_Ascend_X86_mobile_station|master)
        wget -nv https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.beta005/cann-bisheng-compiler_9.0.0_linux-x86_64.run
        chmod +x *.run
        sudo -u jenkins ./*.run --full --quiet --install-path=/home/jenkins/Ascend
        source /home/jenkins/Ascend/cann/bin/setenv.bash
        bash build.sh --pkg --soc=kirinx90 --cann_3rd_lib_path=/home/jenkins/opensource -j16
        echo "exec cmd: [bash build.sh --pkg --soc=kirinx90 --cann_3rd_lib_path=/home/jenkins/opensource -j16]"
        ret=$?
        ;;
    Compile_Ascend_X86_mobile_station|*)
        echo "not need build single"
        mkdir single
        touch single.tar.gz
        exit 0
        ret=$?
        ;;
esac
case "${task_name}|${GIT_TARGET_BRANCH}" in
    Compile_Ascend_X86_mobile_station_ubuntu24|master)
        wget -nv https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.beta005/cann-bisheng-compiler_9.0.0_linux-x86_64.run
        chmod +x *.run
        sudo -u jenkins ./*.run --full --quiet --install-path=/home/jenkins/Ascend
        source /home/jenkins/Ascend/cann/bin/setenv.bash
        bash build.sh --pkg --soc=kirinx90 --cann_3rd_lib_path=/home/jenkins/opensource -j16
        echo "exec cmd: [bash build.sh --pkg --soc=kirinx90 --cann_3rd_lib_path=/home/jenkins/opensource -j16]"
        ret=$?
        ;;
    Compile_Ascend_X86_mobile_station|*)
        echo "not need build single"
        mkdir single
        touch single.tar.gz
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

if [ "${task_name}" = "x86_compile_ubuntu24" ] && [ $ret -eq 0 ]; then
    compile_package_name=$(ls "${WORKSPACE}/build_out/" |grep -E "*.run$"|head -n1)
    echo "compile package name is: ${compile_package_name}"
    mv build_out/cann-910b-ops-nn_9.1.0_linux-x86_64.run build_out/cann-910b-ops-nn_9.1.0_linux-x86_64_ubuntu24.run 
fi
exit $ret
if [ "${task_name}" = "Compile_Ascend_X86_950" ] && [ $ret -eq 0 ]; then
    compile_package_name=$(ls "${WORKSPACE}/build_out/" |grep -E "*.run$"|head -n1)
    if [[ -z "${compile_package_name}" ]]; then
        echo "not need build 950"
        mkdir build_out
        touch build_out/cann-ops-nn-950_linux-x86_64.run
    fi
    exit 0
    ret=$?
AC_SERVER_IP: 172.16.17.59:172.16.19.40:172.16.31.165:172.16.34.255:172.16.41.196:172.16.42.176:172.16.45.205:172.16.45.224:172.16.50.164:172.16.9.158