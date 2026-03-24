g++ --std=c++17 -o demo demo.cpp \
  -I /mnt/workspace/gitCode/cann/ops-nn \
  -I /home/developer/Ascend/cann/aarch64-linux/ascendc/include/highlevel_api/ \
  -I /home/developer/Ascend/cann/aarch64-linux/include/ \
  -I /home/developer/Ascend/cann/aarch64-linux/pkg_inc/op_common \
  -I /home/developer/Ascend/cann/aarch64-linux/pkg_inc/base \
  -I /home/developer/Ascend/cann/aarch64-linux/pkg_inc/ \
  -I /home/developer/Ascend/cann/aarch64-linux/pkg_inc/op_common/op_host \
  -I /home/developer/Ascend/cann/aarch64-linux/asc/include/adv_api/matmul/ \
  -I /mnt/workspace/gitCode/cann/ops-nn/matmul/quant_batch_matmul_v3/op_host/op_tiling/common/inc/ \
&& ./demo