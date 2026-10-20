# build参数说明

## 简介

build.sh是本项目的构建脚本，默认在项目根目录下，作用是将源代码自动编译、链接和配置，最终生成可执行文件、库文件或其它可供安装或直接运行的目标文件。具体来说，脚本中通过配置不同参数实现多种功能，包含构建多种目标库（如：libophost_nn.so）、编译算子包、执行单元测试等。

## 使用方法

1. **配置环境变量**

   参考[环境部署](./quick_install.md)完成基础环境搭建。

   ```bash
   # 默认路径安装，以root用户为例
   source /usr/local/Ascend/cann/set_env.sh
   ```

2. **构建命令格式**

   以编译算子包命令为例，样式如下，其中`--vendor_name`与`--ops`在该场景为可选项。

   ```bash
   bash build.sh --pkg --soc=${soc_version} [--vendor_name=${vendor_name}] [--ops=${op_list}]
   ```

   全量参数含义参见下方参数说明章节，请按实际情况选择合适的参数。

## 参数说明

build.sh支持多种功能，可通过如下命令查看所有功能参数。

```bash
bash build.sh --help
```

| 参数名              | 可选/必选  | 参数说明                                                                        |
|------------------|--------|-----------------------------------------------------------------------------|
| -j${n}           | 可选     | 指定编译线程数，${n}为具体线程数，默认值为8（如：-j8）；若线程数超过CPU核心数，会自动调整为CPU核心数。   |
| -v               | 可选     | 编译时输出详细过程信息（等价于在make编译命令中添加VERBOSE=1）。                               |
| -O${n}           | 可选     | 指定编译优化级别，支持O0/O1/O2/O3（如：-O3），${n}为优化级别标识。                                |
| -u               | 可选     | 启用单元测试（UT）编译模式，编译所有UT目标。                                                    |
| --help, -h       | 可选     | 打印脚本使用帮助信息。                                                               |
| --ops            | 可选     | 指定待编译的算子，如：mat_mul_v3,mse_loss，多个算子用英文逗号“,”分隔，不可与--ophost、--opapi、--opgraph同时使用。 |
| --soc            | 可选     | 指定NPU型号，每次编译只支持1个NPU型号。                                                   |
| --jit            | 可选     | 静态图场景下，编译`cann-${soc_name}-ops-nn_${cann_version}_linux-${arch}.run`整包时不需要编译算子二进制文件（图的运行态会在线编译），可以配置该选项，以提升编译速度。 |
| --static         | 可选     | 配置后，表示生成静态库文件，包含libcann_nn_static.a和aclnn接口头文件，搭配--pkg参数，生成静态库压缩包。|
| --vendor_name    | 可选     | 指定自定义算子包的名称，默认值为custom。                                                   |
| --build-type     | 可选     | 启用调试模式。可选类型：Release/Debug，默认为Release。值为Debug时，不可与--mssanitizer、--oom、--dump_cce同时使用         |
| --cov            | 可选     | 开启单元测试代码覆盖率统计（需配合-u使用），使用lcov生成覆盖率报告。                                                         |
| --noexec         | 可选     | 仅编译单元测试二进制文件，不自动执行编译后的UT可执行文件。                                              |
| --opkernel       | 可选     | 编译二进制内核。                                                     |
| --pkg            | 可选     | 生成安装包，不可与-u（UT模式）或--ophost、--opapi、--opgraph同时使用。                           |
| --pkg-type       | 可选     | 指定打包类型，取值：run/rpm/deb/all，默认为run，仅可与--pkg同时使用。                                  |
| --asan           | 可选     | 开启host侧ASAN（AddressSanitizer）内存检测功能。                                           |
| --valgrind       | 可选     | 使用valgrind运行单元测试进行内存检测（需配合-u使用），启用后会禁用ASAN和--noexec。                                                              |
| --make_clean     | 可选     | 执行基础清理操作（清理编译产物），执行后脚本退出。                                          |
| --make_clean_all | 可选     | 执行完全清理操作（删除所有编译相关文件），执行后脚本退出。                                   |
| --incremental    | 可选     | 二进制/动态包构建配置相同时保留 kernel 输出供编译缓存复用；仍执行编译任务。首次使用或上次构建失败时清理重建。不支持 UT、static、JIT。 |
| --ccache         | 可选     | 启用或禁用ccache编译加速，取值：on/off/true/false/disable，默认为on。                                |
| --tfplugin       | 可选     | 编译liboptf_plugin_nn.so库。                                                          |
| --onnxplugin     | 可选     | 编译liboponnx_plugin_nn.so库。                                                        |
| --opgraph        | 可选     | 编译libopgraph_nn.so库，不可与--pkg、--ops同时使用。                                      |
| --ophost         | 可选     | 编译libophost_nn.so库，不可与--pkg、--ops同时使用。                                       |
| --opapi          | 可选     | 编译libopapi_nn.so库，不可与--pkg、--ops同时使用。                                        |
| --run_example    | 可选     | 编译指定算子及模式的样例并执行编译后的可执行文件，使用--run_example --help查看使用方法。     |
| --example_name   | 可选     | 与--run_example配合使用，指定需要执行的样例名称。                                             |
| --genop          | 可选     | 创建AI Core自定义算子初始目录，格式为--genop=op_class/op_name。                         |
| --genop_aicpu    | 可选     | 创建AI CPU自定义算子初始目录，格式为--genop_aicpu=op_class/op_name。                    |
| --opkernel_aicpu | 可选     | 编译AICPU二进制内核。                                                          |
| --opkernel_aicpu_test | 可选 | 编译并执行AICPU算子内核单元测试。                                                        |
| --no_force       | 可选     | 不强制编译依赖算子的内核，仅编译指定的算子。                                                          |
| --torch_extension | 可选    | 仅编译torch_extension的whl安装包，支持配合--ops指定单个算子打包。                           |
| --experimental   | 可选     | 编译experimental目录下的用户算子。                                                           |
| --mssanitizer    | 可选     | 开启kernel侧mssanitizer内存检测功能，不可与--oom、--bisheng_flags同时使用。              |
| --oom            | 可选     | 开启kernel侧oom内存检测功能。                                                   |
| --dump_cce       | 可选     | 开启kernel侧dump预编译文件功能。                                                      |
| --cann_3rd_lib_path| 可选   | 离线编译场景下第三方库存放的目录，默认值为./third_party。                                   |
| --simulator      | 可选     | 与--run_example组合使用，启用仿真器模式执行--run_example任务。仿真模式下，会根据soc_version链接对应的仿真库。          |
| --bisheng_flags  | 可选     | 指定毕昇编译器编译参数，多个编译参数用英文逗号“,”分隔，不可与--mssanitizer、--oom、--dump_cce同时使用。     |
| --kernel_template_input    | 可选     | 指定编译kernel时的tilingKey模板，仅支持指定一个模板，与--ops同时使用且只能指定一个算子，不会编译该算子所依赖的其他算子二进制文件。     |


## 算子开发中的增量构建

针对同一算子、芯片和 vendor 反复修改时，可以使用：

```bash
bash build.sh --pkg --ops=batch_mat_mul_v3 --soc=ascend950 \
  --vendor_name=caseA --no_force --incremental --ccache=on -j8
```

第一次使用会重建；后续成功构建且配置一致时，保留 `build/binary`。
芯片、算子范围、vendor、编译选项或被记录的编译环境变量变化，以及上次构建失败/中断时，
自动清理 kernel 输出。没有 `--incremental` 时沿用原有清理流程。
`--no_force` 独立控制是否编译依赖算子的 kernel，不由增量模式自动开启。

增量模式仍重新生成配置、刷新复制的 kernel 源码，并执行原有 asc_opc 编译任务；
它不使用“文件存在”作为跳过编译的依据。源码、头文件和工具链依赖由编译器及 ccache
重新检查，实际加速取决于缓存命中。请用 `command -v ccache`、编译前后 `ccache -s`
确认缓存可用。未安装或禁用 ccache 时会输出警告，不能保证缩短 kernel 编译时间。

此模式不跳过 Host tiling 库重建、链接和打包；仅修改 Host tiling 时，也仍会调用 kernel
编译任务。它尚不是按源码依赖跳过整个 OPC 任务的构建系统。首次编译、缓存未命中，
或 kernel 公共头文件大范围变更时，仍可能耗时较长。

`--run_example` 只编译并运行 Host 示例，不再清理算子编译产物。仅需重复执行示例时，
也可以在已设置好相同运行环境后直接运行生成的 `build/test_aclnn_*` 文件。

验证时建议保存构建日志，比较连续两次同配置构建耗时和 ccache 命中数；然后修改一处
kernel 源码再编译，并在设备上验证结果，确认修改确实生效。本地无 CANN 的环境只能
验证脚本分支，无法证明服务器编译缓存命中或设备执行正确性。
