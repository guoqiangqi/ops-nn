source /home/developer/Ascend/cann/set_env.sh
mkdir -p build && cd build
cmake .. -DSOC_VERSION=ascend910b2
make -j
python ../dequant_swiglu_quant_test.py
