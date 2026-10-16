# GE IR 构图示例

该示例演示输入、输出描述及属性的设置，并将图保存为 GE 模型文件。执行成功表示构图和序列化成功；设备编译与推理需使用支持该 dtype / format 组合的产品。

在算子 `examples` 目录、已加载 CANN 环境变量的 shell 中运行：

```bash
g++ -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=0 \
  -I"$ASCEND_HOME_PATH/include" \
  -I"$ASCEND_HOME_PATH/opp/built-in/op_graph/inc" \
  test_geir_ascend_quant.cpp -L"$ASCEND_HOME_PATH/lib64" \
  -lgraph -lgraph_base -lregister -o graph_example
./graph_example example.pb
```

`AscendQuant` 设置 `scale=2`、`offset=0`、`round_mode=Round`，将 FP16 输入量化为 INT8。
