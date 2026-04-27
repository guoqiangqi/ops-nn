source /home/developer/Ascend/cann/set_env.sh

# 日志
export ASCEND_SLOG_PRINT_TO_STDOUT=1
export ASCEND_GLOBAL_LOG_LEVEL=3 # 0:DEUBG, 1:INFO, 2:WARNING, 3:ERROR, 4:关闭

# dump图
export DUMP_GE_GRAPH=1
export DUMP_GRAPH_LEVEL=2 # 2阶段少，1阶段多
# export DUMP_GRAPH_PATH=./dump_ge_graph

bash build.sh --opgraph -u --ops=quant_batch_matmul_v4 | tee qbmmv4.log || exit 1

# bash build.sh --opgraph -u --ops=quant_batch_matmul_v4 --noexec |tee qbmmv4.log || exit 1
# export LD_LIBRARY_PATH=./build/tests/ut/op_host/:$LD_LIBRARY_PATH
# ./build/tests/ut/op_graph/nn_op_graph_ut --gtest_filter=*quant_bmm_v4_with_x2_dynamic_pack_reshape_inherited* |tee qbmmv4.log
