# ----------------------------------------------------------------------------------------------------------
# op_graph standalone build：把手写 *_proto.h（REG_OP）挂到 GRAPH 库 include path，
# 让 autogen 的 op_proto.cc 能解析原型。算子无关，无需占位符。
# ----------------------------------------------------------------------------------------------------------

file(GLOB proto_headers "${CMAKE_CURRENT_SOURCE_DIR}/*_proto.h")
if(NOT proto_headers)
    message(FATAL_ERROR "op_graph/ 必须含至少一个 *_proto.h（REG_OP 定义）")
endif()

if(TARGET cust_op_proto)
    target_include_directories(cust_op_proto PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()
