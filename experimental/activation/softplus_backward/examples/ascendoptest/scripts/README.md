# AscendOpTest 常用脚本

## 概述
`scripts` 模块是 AscendOpTest 项目的功能拓展部分，其主要职责是提供各种自定义需求的功能实现脚本，以满足用户在测试过程中的各种定制化需求。

## 目录结构
```plaintext
scripts/
|-- get_prof.py
|-- README.md
```

## 主要文件及功能

* get_prof.py：解析性能数据文件，提取其中的性能数据结合用例生成性能数据文件。


## 使用方法

直接运行 get_prof.py 脚本，通过命令行参数指定测试用例、性能文件目录、报表生成目录，即可生成性能数据文件。

    get_prof.py 参数说明:
    - `-c` 自定义算子性能数据文件，支持包含多次测试的性能数据，可选
    - `-b` build-in内置算子性能数据文件，支持包含多次测试的性能数据，可选
    - `-f` 测试用例文件，必选
    - `-d` 解析后的表格的输出目录，可选，不设置时，生成在当前目录下


示例命令如下：
解析自定义性能数据文件和build-in内置算子性能数据生成报表到prof_dir目录下
```
python get_prof.py -c Test_001_20251110080815_msprof_op -b Test_001_20251110084119_msprof_op -f case.json -d prof_dir
```
单独解析自定义性能数据生成报表到当前目录
```
python get_prof.py -c Test_001_20251110080815_msprof_op -f case.json
```
单独解析build-in内置算子性能数据生成报表到当前目录
```
python get_prof.py -b Test_001_20251110084119_msprof_op -f case.json
```