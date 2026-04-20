source /home/developer/Ascend/cann/set_env.sh

# 日志
export ASCEND_SLOG_PRINT_TO_STDOUT=1
export ASCEND_GLOBAL_LOG_LEVEL=3 # 0:DEUBG, 1:INFO, 2:WARNING, 3:ERROR, 4:关闭

# dump图
export DUMP_GE_GRAPH=1
export DUMP_GRAPH_LEVEL=2 # 2阶段少，1阶段多
# export DUMP_GRAPH_PATH=./dump_ge_graph

bash build.sh --opgraph -u --ops=quant_batch_matmul_v4
