# build参数说明

## 简介
build.sh是本项目的构建脚本，默认在项目根目录下，其作用是将源代码自动编译、链接和配置，最终生成可执行文件、库文件或其它可供安装或直接运行的目标文件。具体来说，脚本中通过配置不同参数实现多种功能，包含构建多种目标库（如：libophost_nn.so）、编译算子包、执行单元测试等。


## 使用方法
1. **配置环境变量**

   参考本项目README中“[环境准备](../../README.md#环境准备)”章节完成环境变量配置。
   ```bash
   # 默认路径安装，以root用户为例
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   ```
2. **构建命令格式**

   以编译算子包命令为例，样式如下，全量参数含义参见[参数说明](#参数说明)。
   ```bash
   bash build.sh --package --soc=${soc_version} [--vendor_name=${vendor_name}] [--ops=${op1,op2,...}]
   ```

## 参数说明
build.sh支持多种功能，可通过如下命令查看所有功能参数，请按实际需要选择。
```bash
bash build.sh --help
```

详细参数介绍见下表：


|参数名|可选/必选| 参数说明                                                                         |
|--------------------|-----------|------------------------------------------------------------------------------|
|-j${n}|可选| 指定编译线程数，${n}为具体线程数，默认值为8；若线程数超过CPU核心数，会自动调整为CPU核心数。                          |
|-v|可选| 查看CMake编译编译配置信息。                                                             |
|-O${n}|可选| 指定编译优化级别，支持O0/O1/O2/O3，${n}为优化级别标识。                                          |
|-u|可选| 启用单元测试（UT）编译模式，编译所有UT目标。                                                     |
|--help，-h|可选| 打印脚本使用帮助信息。                                                                  |
|--ops|可选| 指定要编译的自定义算子，如：add，add_lora，多个算子用英文逗号“,”分隔，不可与--ophost、--opapi、--opgraph同时使用。 |
|--soc|可选| 指定编译目标NPU芯片型号，多个SoC用英文逗号，分隔。                                                 |
|--vendor_name|可选| 指定自定义算子包的名称（如customize），默认值为customize。                                       |
|--debug|可选| 启用调试模式。                                                                      |
|--cov|可选| 本地编译单元测试时，启用代码覆盖率统计功能。                                                       |
|--noexec|可选| 仅编译单元测试二进制文件，不自动执行编译后的UT可执行文件。                                               |
|--aicpu|可选| 仅编译AICPU任务。                                                                  |
|--opkernel|可选| 编译二进制内核。                                                                     |
|--package|可选| 生成安装包，不可与-u（UT模式）或--ophost、--opapi、--opgraph同时使用。                            |
|--disable_asan|可选| 禁用ASAN（AddressSanitizer）内存检测功能。                                              |
|--valgrind|可选| 启用Valgrind工具运行单元测试；启用后会自动禁用ASAN、设置--noexec（不自动执行UT）和--debug（调试模式）。           |
|--make_clean_all|可选| 执行完全清理操作（删除所有编译相关文件），执行后脚本退出。                                                |
|--make_clean|可选| 执行基础清理操作（清理编译产物），执行后脚本退出。                                                    |
|--ophost|可选| 编译libophost_nn.so库，不可与--package、--ops同时使用。                                 |
|--opapi|可选| 编译libopapi_nn.so库，不可与--package、--ops同时使用。                                        |
|--opgraph|可选| 编译libopgraph_nn.so库，不可与--package、--ops同时使用。                                      |
|--ophost_test|可选| 编译ophost相关单元测试。                                                              |
|--opapi_test|可选| 编译opapi相关单元测试。                                                               |
|--opgraph_test|可选| 编译opgraph相关单元测试。                                                             |
|--opkernel_test|可选| 编译opkernel相关单元测试。                                                            |