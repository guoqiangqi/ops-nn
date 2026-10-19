# Graph proto CMake 集成测试

从仓库根目录执行：

```bash
python -m unittest discover -s tests/ut/cmake -p test_merge_graph_headers.py -v
```

测试配置并构建真实的`merge_graph_headers` CMake目标，运行完整生产`merge_proto.py`命令行入口，并使用仓库现有原型头文件。覆盖空选择仍保留公共原型、选中的ReluGrad原型与公共原型合并，以及实际缺失的所选头文件仍然失败。夹具使用真实仓库头文件和完整生产合并脚本，不执行NPU。pre-commit入口固定使用CMake 3.27.9。
