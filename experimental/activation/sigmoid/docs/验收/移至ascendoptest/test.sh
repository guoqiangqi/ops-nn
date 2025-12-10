export DDK_PATH=$ASCEND_HOME_PATH
export NPU_HOST_LIB=/home/ma-user/Ascend/ascend-toolkit/latest/aarch64-linux/devlib
# 定义要添加的路径
NEW_LIB1="$ASCEND_HOME_PATH/opp/vendors/custom_nn/op_api/lib"
NEW_LIB2="$ASCEND_HOME_PATH/tools/simulator/Ascend910B4/lib"

# 如果路径不在 LD_LIBRARY_PATH 中才添加
[[ ":$LD_LIBRARY_PATH:" != *":$NEW_LIB1:"* ]] && export LD_LIBRARY_PATH="$NEW_LIB1:$LD_LIBRARY_PATH"
[[ ":$LD_LIBRARY_PATH:" != *":$NEW_LIB2:"* ]] && export LD_LIBRARY_PATH="$NEW_LIB2:$LD_LIBRARY_PATH"
cd /home/ma-user/work/ops-nn
rm -rf build
rm -rf build_out
rm -rf $ASCEND_HOME_PATH/opp/vendors/*
bash build.sh --pkg --soc=Ascend910B4  --ops=sigmoid --experimental

build_out/cann-ops-nn-custom-linux.aarch64.run
cd /home/ma-user/work/ascendoptest
pip3 install ml_dtypes
# python run_test.py -i i.json -c c.json --build --msprof -d prof_test
# python run_test.py -i i.json -c singleCase.json --build --msprof -d prof_test
python run_test.py -i i.json -c 测试用例1.json --build --msprof -d prof_test --op --op-path=/home/ma-user/Ascend/ascend-toolkit/latest/opp/vendors/custom_nn/op_api
python run_test.py -i i.json -c 测试用例2.json --build --msprof -d prof_test --op --op-path=/home/ma-user/Ascend/ascend-toolkit/latest/opp/vendors/custom_nn/op_api
