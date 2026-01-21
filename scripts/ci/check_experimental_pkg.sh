export BASE_PATH=$(pwd)
export BUILD_PATH="${BASE_PATH}/build"

pr_file=$(realpath "${1:-pr_filelist.txt}")

mkdir -p "${BUILD_PATH}"
cd "${BUILD_PATH}" && rm -f CMakeCache.txt && cmake -DENABLE_EXPERIMENTAL=TRUE -DPREPROCESS_ONLY=ON ..

{
    result=$(python3 ${BASE_PATH}/scripts/util/parse_compile_changed_files.py ${pr_file} TRUE)
} || {
    echo $result && exit 1
}
result=(${result//:/ })
ops=${result[0]}

if [[ "${ops}" != "" ]]; then
    cd "${BASE_PATH}"
    bash build.sh --pkg --experimental --ops=${ops} --vendor_name=ci_test
fi