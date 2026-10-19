# ApplyFtrl 错误码整改记录

## 范围与结论

- 范围：`optim/apply_ftrl`；不包含 `experimental/optim/apply_ftrl`、其他 Ftrl 算子、公共 opbase 源码及构建产物。
- PR 分支基线：`069d0098a`（upstream/master）；四份修改代码/测试的原始内容与整改测试基线一致；发布时保留仓库钩子自动格式化。
- ops-nn 整改测试基线：`6bd61aeba7abcbb4feb62f41c934d51045e185f0`，开始整改时工作区干净。
- Skill/码表仓库：`1650c0e9532851ef42aa4f473cbaa287d15e8dd5`；文档基准为 CANN 920beta2。
- 构建环境：x86_64、GCC、CANN 9.3.0，安装目录 `/home/chl/Ascend-9.3.0/cann-9.3.0`。
- 实际 opbase：仓库锁定的 `0c5e25790f67e2c6f60c1df36d74d28f0e08ecfc`，位于 `/tmp/apply_ftrl_error_deps/opbase`。
- SoC：ascend950；公共代码也用于 ascend350，本次未单独构建该分支。
- 是否可关闭：**否**。参数错误整改已实施；保留内部契约异常、公共库内部码、非 host 构建分支及故障注入验证仍须跟踪。

## 整改前后与决策

| 项目 | 整改前 | 整改后 |
|---|---:|---:|
| 内部码治理候选 | 20 | 4 |
| 未进入审计明细的候选 | 0 | 0 |
| 正式上报返回静态记录 | 6 | 18 |
| 废弃码 EZ0001/2/3/5/6/7 调用 | 0 | 0 |

候选计数按源码位置计算，不等价于运行时错误数量。14 处必需输入 shape/descriptor 判空从隐式 EZ9999 改为 EZ0004；删除 2 处外层重复内部上报，保留 4 处内部契约诊断，无新增内部码调用点。

| 根因/位置 | 修改决策 | 首报与返回 |
|---|---|---|
| InferShape 的 8 个必需输入 shape 为空 | 使用原型中的 var/accum/linear/grad/lr/l1/l2/lr_power 名称，调用缺失输入语义宏 | EZ0004，保持 GRAPH_FAILED |
| Tiling 的 6 个必需输入 shape/descriptor 判空 | 替换泛化判空宏，使用稳定参数名 | EZ0004，保持 GRAPH_FAILED |
| CheckScalarShape 返回失败 | 保留准确的“0D 或元素数为 1”约束，删除外层错误的“必须为 0D”上报 | EZ0009，只首报一次 |
| CheckSameShape / CheckSameDtype | 在掌握 actual 的校验函数内上报，调用方透传 ret | EZ0010 / EZ0021；避免失败后再解引用空 shape/descriptor |
| var dtype 不支持 | 保留正式 dtype 宏；删除 RunTiling 对失败的额外内部上报 | EZ0019，只首报一次 |
| RunTiling 的 CheckShapeAndType 失败 | 直接透传 ret | 不新增 ErrorManager 首错 |
| DoElewiseTiling 失败 | 外层仅 OP_LOGE_WITHOUT_REPORT，保留原始 rc | 下层已有报错；其正式码合规性尚未关闭 |

### 保留的内部契约异常与后续治理

以下为既有 EZ9999 调用点；补充阶段、实际缺失对象、期望及排查动作。不得将这些条件伪装成用户输入 shape/dtype 错误或资源不足。

| 保留点 | 证据与责任边界 | 后续计划 |
|---|---|---|
| InferShape 输出 var shape storage 为空 | 原型只有一个必需输出；GetOutputShape(0) 直接取得 GE 输出槽。与必需输入检查不同，是输出上下文存储异常 | GE/opbase 维护方核实输出分配链；评估已注册的推导失败语义；补 fault injection |
| RunTiling 的 tiling data 为空 | GetTilingData<T>() 在原始 buffer 缺失或 capacity < sizeof(T) 时返回 nullptr；不在此处分配内存 | GE/opbase 维护方核实 tiling buffer 容量和上下文契约；统一执行失败首报入口 |
| SetTilingData 的 workspace sizes 为空 | GetWorkspaceSizes(1) 在输出槽为空或 vector SetSize 失败时返回 nullptr；不是“已证明内存不足” | GE/opbase 维护方核实 workspace container/capacity；统一执行失败首报入口 |
| SetTilingData 的 blockNum 为 0 | 已完成输入检查且 ElewiseBaseTiling 返回成功后，block count 应大于 0；日志记录 tilingKey | opbase Tiling 维护方核实成功返回的不变量；统一执行失败首报入口 |

EZ1008 在锁定 opbase 的 nnopbase 注册源 `src/nnopbase/composite_op/log/op_error_manager.cpp` 中存在，Arglist=`opName, reason`；但仅加载当前 host ErrorManager 的实际注册探针得到 `rc=-1 reports=0`。因此没有把这个未证明在 host 路径可调用的码写入最终算子代码。正式迁移需要先解决注册与模块入口可用性，不编造新编号，也不复制注册表到算子。

公共 `ElewiseBaseTiling::DoTiling(ElewiseTilingData&)` 在 GetPlatformInfo/GetShapeInfo/实际调度失败时仍调用内部 OP_LOGE；本次只移除算子外层的重复上报，不修改公共依赖。公共库维护方需要在最内层按实际根因完成正式码治理，不能据此宣布整条调用链只产生一个正式首错。

### 码表、注册与 Arglist

正式宏均位于实际 opbase 的 `include/op_common/log/log.h`；注册源为同版本 `src/op_common/log/log.cpp`。宏最终调用 `REPORT_PREDEFINED_ERR_MSG`，而原 OP_LOGE / OP_CHECK_NULL_WITH_CONTEXT 最终调用 `REPORT_INNER_ERR_MSG("EZ9999", ...)`。

| 正式码 | 宏 | 注册 Arglist | 资料 |
|---|---|---|---|
| EZ0004 | `OP_LOGE_WITH_INVALID_INPUT` | `param_name, op_name` | [官方资料](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/maintenref/troubleshooting/docs/zh/error_code/Operator-Errors/EZ0004-Invalid_Input.md) |
| EZ0009 | `OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON` | `param_name, op_name, incorrect_shape, reason` | [官方资料](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/maintenref/troubleshooting/docs/zh/error_code/Operator-Errors/EZ0009-Invalid_Argument_Tensor_Shape.md) |
| EZ0010 | `OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON` | `param_names, op_name, incorrect_shapes, reason` | [官方资料](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/maintenref/troubleshooting/docs/zh/error_code/Operator-Errors/EZ0010-Invalid_Argument_Tensor_Shape.md) |
| EZ0019 | `OP_LOGE_FOR_INVALID_DTYPE` | `param_name, op_name, incorrect_dtype, correct_dtype` | [官方资料](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/maintenref/troubleshooting/docs/zh/error_code/Operator-Errors/EZ0019-Invalid_Argument_Tensor_Dtype.md) |
| EZ0021 | `OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON` | `param_names, op_name, incorrect_dtypes, reason` | [官方资料](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/maintenref/troubleshooting/docs/zh/error_code/Operator-Errors/EZ0021-Invalid_Argument_Tensor_Dtype.md) |

## 编译验证

使用仓库现有顶层 CMake 和 `nn_op_host_ut`，独立构建目录 `/tmp/apply_ftrl_error_build`，未改动项目构建脚本。配置参数同时指定 ASCEND_OP_NAME 与 ASCEND_COMPILE_OPS，否则不会选中实际算子。

```bash
env ASCEND_HOME_PATH=/home/chl/Ascend-9.3.0/cann-9.3.0 cmake -S . -B /tmp/apply_ftrl_error_build \
  -DFETCHCONTENT_SOURCE_DIR_CANN-CMAKE=/tmp/resize_cann93_build/_deps/cann-cmake-src \
  -DCANN_3RD_LIB_PATH=/tmp/apply_ftrl_error_deps \
  -DASCEND_OP_NAME=apply_ftrl -DASCEND_COMPILE_OPS=apply_ftrl \
  -DASCEND_COMPUTE_UNIT=ascend950 -DENABLE_TEST=ON -DOP_HOST_UT=ON \
  -DENABLE_UT_EXEC=OFF -DENABLE_CCACHE=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
env LD_LIBRARY_PATH=/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/lib64 \
  cmake --build /tmp/apply_ftrl_error_build --target nn_op_host_ut --parallel 4
```

- 配置通过。首次构建缺少 LD_LIBRARY_PATH，链接器无法查找 libascend_protobuf.so.3.13.0.0 / libmmpa.so，已补充实际库路径重试。
- 从 compile_commands.json 提取两份 host 源文件实际参数，执行 `-fsyntax-only -H` 均通过；最终对象/链接与 UT 结果见下节。
- include trace：`/tmp/apply_ftrl_tiling.cpp.includes.log`、`/tmp/apply_ftrl_infershape.cpp.includes.log`。实际链为算子源/头 → 锁定 opbase 的 log/log.h → CANN include/base/err_msg.h；Tiling 也经 common/inc/error_util.h 引入同一 log.h。
- 日志：`/tmp/apply_ftrl_configure.log`、`/tmp/apply_ftrl_build_final.log`；实际编译命令保存在构建目录 compile_commands.json。发布时仓库钩子仅自动调整文件结尾和 clang-format 格式；另用原构建参数对格式化后的四份代码/测试执行语法检查。

## 测试用例

扩展现有 `tests/ut/op_host/arch35/test_apply_ftrl_tiling.cpp` 和 `tests/ut/op_host/test_apply_ftrl_infershape.cpp`。使用已有 ContextFaker 和真实 ErrorManager，不自建错误码 mock。

| 场景 | 期望 |
|---|---|
| lr shape=[2] | GRAPH_FAILED，EZ0009，lr/actual/标量约束，一个首错 |
| accum shape=[6] 而 var=[2,3] | GRAPH_FAILED，EZ0010，var and accum/actual/同 shape 约束，一个首错 |
| accum dtype=float16 而 var=float | GRAPH_FAILED，EZ0021，实际 dtype/一致性约束，一个首错 |
| 全部输入 dtype=int32 | GRAPH_FAILED，EZ0019，var/int32/支持集合，一个首错 |
| Tiling 缺少 lr shape | GRAPH_FAILED，EZ0004，lr/required，一个首错且不崩溃 |
| InferShape 缺少 lr shape | GRAPH_FAILED，EZ0004，lr/required，一个首错 |

最终构建与链接通过（退出码 0），最新日志 `/tmp/apply_ftrl_build_tests.log`。运行：

```bash
env ASCEND_PROCESS_LOG_PATH=/tmp/apply_ftrl_plog \
  LD_LIBRARY_PATH=/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/lib64 \
  /tmp/apply_ftrl_error_build/tests/ut/op_host/nn_op_host_ut \
  --gtest_filter='TestApplyFtrlTiling.*:ApplyFtrl.*'
```

结果：**10/10 通过，退出码 0**；包含原有 4 个正向用例与新增 6 个负向用例。负向用例断言 GRAPH_FAILED、实际 ErrorManager code、算子名、参数名及约束；非空场景同时检查 actual。每个故障 raw ErrorManager 记录数严格为 1，不产生外层 EZ9999 覆盖。

测试前显式初始化 ErrorManager；Faker 会为 nullptr shape 创建默认 shape，因此通过既有 KernelContext 的 MutableInput 清空实际输入槽，并先断言 GetInputShape 返回 nullptr。Tiling fixture 同时提供必需的 CompileInfo 和 PlatformInfo，先断言 context 构造成功，避免将 Faker 构造失败误判为算子失败。dtype actual 断言使用目标版本的 DT_FLOAT16 / DT_INT32 序列化字符串。

运行日志 `/tmp/apply_ftrl_ut_final.log`，真实 PLOG 位于 `/tmp/apply_ftrl_plog`。`git diff --check` 通过。

未执行设备 ST：本次没有改动 kernel。内部上下文故障注入、公共 ElewiseBaseTiling 失败的正式首错治理、ascend350 和 GE 示例独立构建不在已验证集合内。

## 外部 opstest 补充检查

- opstest commit：`1642038`；在 ops-nn 外部目录运行。
- 原始 `vector_st/david/three_group/apply_ftrl.csv` 为旧字段格式，转换副本后 117 条用例解析通过。
- 仅执行 `apply_ftrl_whitebox_case005` 的 compile-only：DYN 编译约 26.36 秒，TilingKey=1，BlockDim=8；precision_status=COMPILE_ONLY，不表示精度通过。
- 加载的是 CANN 已安装算子，没有安装本地修复代码，故此项不能替代本 PR 的 host 负向 UT。
- 执行测试遇到 `OSError: libdrvdsmi_host.so: cannot open shared object file`，精度结果未验证。

## 静态复扫与人工复核

候选扫描器整改前后使用同一算子边界。为核实真实头文件，最终审计使用从 Tiling 编译命令提取的同序 include 目录；以 HEAD 内容导出的整改前算子副本使用相同 include 参数复审。命令参数记录在 `/tmp/apply_ftrl_audit_command.json`，整改前后的原始报告在 `/tmp/apply_ftrl_before_actual.md` 和 `/tmp/apply_ftrl_after_actual.md`。

静态扫描器不展开 C++ 条件编译：保留其未解析 include 列表，不改脚本或隐藏候选。两份修改 host 源的实际编译器检查可确认当前 host 分支头文件来源；未独立构建的 kernel、示例等分支不据此声称已验证。

`RETURN_WITHOUT_REPORT` 还包含 GE 示例失败返回、上下文为空防御分支、辅助函数初始化 ret 与尾部返回等窗口近似；参数校验调用方的 ret 已由被调函数首报。必须结合完整函数阅读，不能把这些静态窗口计数当成全部实际漏报。保留的 4 个内部契约入口、下层公共库正式码和未验证分支使本报告仍不可关闭。

以下保留脚本原始静态审计结果；最终判定以上述人工复核和实际验证为准。

---

# 算子错误码返回状态报告

- 扫描目录：`/tmp/ops-nn-apply-ftrl-pr/optim/apply_ftrl`
- CMake目录：`/tmp/ops-nn-apply-ftrl-pr`
- 静态审计是否通过：`否`
- 治理候选：`4`
- 未进入审计明细的候选：`0`
- 调用/返回路径：`31`

## 状态汇总

| 返回标记 | 数量 |
|---|---:|
| `FORMAL_REPORTED_RETURN` | 18 |
| `INTERNAL_E9_RETURN` | 4 |
| `LOWER_LAYER_RETURN` | 1 |
| `RETURN_WITHOUT_REPORT` | 8 |

| 错误码状态 | 数量 |
|---|---:|
| `DOCUMENTED_FORMAL` | 18 |
| `INTERNAL_E9` | 4 |
| `NO_CODE` | 9 |

| 阶段 | 数量 |
|---|---:|
| `op_host` | 26 |
| `shared` | 5 |

## CMake与include链

- CMake文件：`9`
- 有效include目录：`43`
- 递归解析include：`486`
- 未解析include：`52`

已采用的include目录：

- `/tmp/ops-nn-apply-ftrl-pr/optim/apply_ftrl`
- `/tmp/ops-nn-apply-ftrl-pr`
- `/tmp/apply_ftrl_error_deps/opbase/include`
- `/tmp/apply_ftrl_error_deps/opbase/include/op_common`
- `/tmp/apply_ftrl_error_deps/opbase/include/op_common/op_host`
- `/tmp/apply_ftrl_error_deps/opbase/include/op_common/op_graph`
- `/tmp/apply_ftrl_error_deps/opbase/pkg_inc`
- `/tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/include`
- `/tmp/apply_ftrl_error_deps/lib_cache/json/include`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/include/exe_graph`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/ascendc`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/ascendc/include`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/ascendc/include/highlevel_api`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/asc/include/adv_api`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/asc/impl/adv_api/detail`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/asc/include/tiling`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/pkg_inc/runtime`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/pkg_inc/runtime/runtime`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/pkg_inc/profiling`
- `/home/chl/workspace/ops-nn`
- `/home/chl/workspace/ops-nn/common/inc`
- `/home/chl/workspace/ops-nn/common/inc/op_host`
- `/home/chl/workspace/ops-nn/common/inc/op_host/bank_mgr`
- `/home/chl/workspace/ops-nn/matmul`
- `/home/chl/workspace/ops-nn/conv`
- `/home/chl/workspace/ops-nn/activation`
- `/home/chl/workspace/ops-nn/foreach`
- `/home/chl/workspace/ops-nn/hash`
- `/home/chl/workspace/ops-nn/vfusion`
- `/home/chl/workspace/ops-nn/index`
- `/home/chl/workspace/ops-nn/loss`
- `/home/chl/workspace/ops-nn/norm`
- `/home/chl/workspace/ops-nn/optim`
- `/home/chl/workspace/ops-nn/pooling`
- `/home/chl/workspace/ops-nn/quant`
- `/home/chl/workspace/ops-nn/rnn`
- `/home/chl/workspace/ops-nn/control`
- `/home/chl/workspace/ops-nn/optim/apply_ftrl/op_host`
- `/tmp/apply_ftrl_error_deps/lib_cache/gtest/include`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/include/aclnn`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/pkg_inc/base`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/pkg_inc`

未展开的CMake路径表达式：

- `/tmp/ops-nn-apply-ftrl-pr/CMakeLists.txt:${CMAKE_BINARY_DIR}/asl/ops/cann/ops/built-in/op_host/inner`

未解析include（最多列出100项）：

- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/asc/impl/basic_api/kernel_event.h:impl/utils/common_types.h`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/asc/impl/basic_api/kernel_event.h:stub_def.h`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/asc/impl/basic_api/kernel_event.h:stub_fun.h`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/asc/impl/basic_api/kernel_log.h:impl/utils/debug/asc_aicore_printf_impl.h`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/asc/impl/basic_api/kernel_log.h:stub_def.h`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/asc/impl/basic_api/kernel_macros.h:impl/utils/sys_macros_impl.h`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/asc/impl/basic_api/kernel_macros.h:utils/base/sys_constants.h`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/asc/impl/basic_api/utils/kernel_utils_macros.h:stub_def.h`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/asc/impl/basic_api/utils/kernel_utils_macros.h:stub_fun.h`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/asc/impl/basic_api/utils/kernel_utils_macros.h:utils/base/sys_macros.h`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/asc/impl/utils/sys_macros_impl.h:stub_def.h`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/asc/impl/utils/sys_macros_impl.h:utils/base/sys_constants.h`
- `/home/chl/Ascend-9.3.0/cann-9.3.0/x86_64-linux/asc/include/utils/tiling/template_argument.h:kernel_type.h`
- `/tmp/apply_ftrl_error_deps/lib_cache/gtest/include/gtest/gtest-message.h:absl/strings/internal/has_absl_stringify.h`
- `/tmp/apply_ftrl_error_deps/lib_cache/gtest/include/gtest/gtest-message.h:absl/strings/str_cat.h`
- `/tmp/apply_ftrl_error_deps/lib_cache/gtest/include/gtest/gtest-printers.h:absl/strings/internal/has_absl_stringify.h`
- `/tmp/apply_ftrl_error_deps/lib_cache/gtest/include/gtest/gtest-printers.h:absl/strings/str_cat.h`
- `/tmp/apply_ftrl_error_deps/lib_cache/gtest/include/gtest/internal/gtest-port.h:absl/flags/declare.h`
- `/tmp/apply_ftrl_error_deps/lib_cache/gtest/include/gtest/internal/gtest-port.h:absl/flags/flag.h`
- `/tmp/apply_ftrl_error_deps/lib_cache/gtest/include/gtest/internal/gtest-port.h:absl/flags/reflection.h`
- `/tmp/apply_ftrl_error_deps/lib_cache/gtest/include/gtest/internal/gtest-port.h:absl/strings/string_view.h`
- `/tmp/apply_ftrl_error_deps/lib_cache/gtest/include/gtest/internal/gtest-port.h:absl/types/any.h`
- `/tmp/apply_ftrl_error_deps/lib_cache/gtest/include/gtest/internal/gtest-port.h:absl/types/optional.h`
- `/tmp/apply_ftrl_error_deps/lib_cache/gtest/include/gtest/internal/gtest-port.h:absl/types/variant.h`
- `/tmp/apply_ftrl_error_deps/lib_cache/gtest/include/gtest/internal/gtest-port.h:re2/re2.h`
- `/tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/util/kernel_vec_intf_apt.h:basic_api/kernel_vec_intf.h`
- `/tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/util/kernel_vec_intf_apt.h:kernel_operator.h`
- `/tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/util/vec.h:adv_api/math/atan.h`
- `/tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/util/vec.h:adv_api/math/axpy.h`
- `/tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/util/vec.h:adv_api/math/cos.h`
- `/tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/util/vec.h:adv_api/math/erf.h`
- `/tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/util/vec.h:adv_api/math/erfc.h`
- `/tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/util/vec.h:adv_api/math/exp.h`
- `/tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/util/vec.h:adv_api/math/fmod.h`
- `/tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/util/vec.h:adv_api/math/log.h`
- `/tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/util/vec.h:adv_api/math/power.h`
- `/tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/util/vec.h:adv_api/math/sin.h`
- `/tmp/ops-nn-apply-ftrl-pr/optim/apply_ftrl/examples/test_geir_apply_ftrl.cpp:array_ops.h`
- `/tmp/ops-nn-apply-ftrl-pr/optim/apply_ftrl/examples/test_geir_apply_ftrl.cpp:assert.h`
- `/tmp/ops-nn-apply-ftrl-pr/optim/apply_ftrl/examples/test_geir_apply_ftrl.cpp:ge_api.h`
- `/tmp/ops-nn-apply-ftrl-pr/optim/apply_ftrl/examples/test_geir_apply_ftrl.cpp:ge_api_types.h`
- `/tmp/ops-nn-apply-ftrl-pr/optim/apply_ftrl/examples/test_geir_apply_ftrl.cpp:ge_error_codes.h`
- `/tmp/ops-nn-apply-ftrl-pr/optim/apply_ftrl/examples/test_geir_apply_ftrl.cpp:ge_ir_build.h`
- `/tmp/ops-nn-apply-ftrl-pr/optim/apply_ftrl/examples/test_geir_apply_ftrl.cpp:graph.h`
- `/tmp/ops-nn-apply-ftrl-pr/optim/apply_ftrl/examples/test_geir_apply_ftrl.cpp:tensor.h`
- `/tmp/ops-nn-apply-ftrl-pr/optim/apply_ftrl/examples/test_geir_apply_ftrl.cpp:types.h`
- `/tmp/ops-nn-apply-ftrl-pr/optim/apply_ftrl/op_kernel/arch35/apply_ftrl.cpp:kernel_operator.h`
- `/tmp/ops-nn-apply-ftrl-pr/optim/apply_ftrl/tests/ut/op_host/arch35/test_apply_ftrl_tiling.cpp:kernel_run_context_facker.h`
- `/tmp/ops-nn-apply-ftrl-pr/optim/apply_ftrl/tests/ut/op_host/arch35/test_apply_ftrl_tiling.cpp:test_cube_util.h`
- `/tmp/ops-nn-apply-ftrl-pr/optim/apply_ftrl/tests/ut/op_host/arch35/test_apply_ftrl_tiling.cpp:ut_op_util.h`
- `/tmp/ops-nn-apply-ftrl-pr/optim/apply_ftrl/tests/ut/op_host/test_apply_ftrl_infershape.cpp:infershape_test_util.h`
- `/tmp/ops-nn-apply-ftrl-pr/optim/apply_ftrl/tests/ut/op_host/test_apply_ftrl_infershape.cpp:ut_op_common.h`

## 候选—审计对账

- 候选扫描器发现：`4`
- 未进入审计明细：`0`

## 调用与返回明细

| 文件 | 行 | 阶段 | 函数 | 入口 | 最终码 | 码状态 | 上报状态 | 返回标记 | 宏定义来源 | include链 | 建议 |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| `examples/test_geir_apply_ftrl.cpp` | 209 | shared | `main` | `return` | `` | `NO_CODE` | `RETURN_ONLY` | `RETURN_WITHOUT_REPORT` | `` | `` | 确认该失败路径的首报责任；无下层首错时在根因层补正式码 |
| `examples/test_geir_apply_ftrl.cpp` | 225 | shared | `main` | `return` | `` | `NO_CODE` | `RETURN_ONLY` | `RETURN_WITHOUT_REPORT` | `` | `` | 确认该失败路径的首报责任；无下层首错时在根因层补正式码 |
| `examples/test_geir_apply_ftrl.cpp` | 240 | shared | `main` | `return` | `` | `NO_CODE` | `RETURN_ONLY` | `RETURN_WITHOUT_REPORT` | `` | `` | 确认该失败路径的首报责任；无下层首错时在根因层补正式码 |
| `examples/test_geir_apply_ftrl.cpp` | 262 | shared | `main` | `return` | `` | `NO_CODE` | `RETURN_ONLY` | `RETURN_WITHOUT_REPORT` | `` | `` | 确认该失败路径的首报责任；无下层首错时在根因层补正式码 |
| `examples/test_geir_apply_ftrl.cpp` | 302 | shared | `main` | `return` | `` | `NO_CODE` | `RETURN_ONLY` | `RETURN_WITHOUT_REPORT` | `` | `` | 确认该失败路径的首报责任；无下层首错时在根因层补正式码 |
| `op_host/apply_ftrl_infershape.cpp` | 34 | op_host | `InferShapeForApplyFtrl` | `OP_LOGE_WITH_INVALID_INPUT` | `EZ0004` | `DOCUMENTED_FORMAL` | `FORMAL_REPORTED` | `FORMAL_REPORTED_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:200` | `op_host/apply_ftrl_infershape.cpp -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 核对注册Arglist、actual/expected/reason和首报唯一性；通过后保留 |
| `op_host/apply_ftrl_infershape.cpp` | 37 | op_host | `InferShapeForApplyFtrl` | `OP_LOGE_WITH_INVALID_INPUT` | `EZ0004` | `DOCUMENTED_FORMAL` | `FORMAL_REPORTED` | `FORMAL_REPORTED_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:200` | `op_host/apply_ftrl_infershape.cpp -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 核对注册Arglist、actual/expected/reason和首报唯一性；通过后保留 |
| `op_host/apply_ftrl_infershape.cpp` | 40 | op_host | `InferShapeForApplyFtrl` | `OP_LOGE_WITH_INVALID_INPUT` | `EZ0004` | `DOCUMENTED_FORMAL` | `FORMAL_REPORTED` | `FORMAL_REPORTED_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:200` | `op_host/apply_ftrl_infershape.cpp -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 核对注册Arglist、actual/expected/reason和首报唯一性；通过后保留 |
| `op_host/apply_ftrl_infershape.cpp` | 43 | op_host | `InferShapeForApplyFtrl` | `OP_LOGE_WITH_INVALID_INPUT` | `EZ0004` | `DOCUMENTED_FORMAL` | `FORMAL_REPORTED` | `FORMAL_REPORTED_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:200` | `op_host/apply_ftrl_infershape.cpp -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 核对注册Arglist、actual/expected/reason和首报唯一性；通过后保留 |
| `op_host/apply_ftrl_infershape.cpp` | 46 | op_host | `InferShapeForApplyFtrl` | `OP_LOGE_WITH_INVALID_INPUT` | `EZ0004` | `DOCUMENTED_FORMAL` | `FORMAL_REPORTED` | `FORMAL_REPORTED_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:200` | `op_host/apply_ftrl_infershape.cpp -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 核对注册Arglist、actual/expected/reason和首报唯一性；通过后保留 |
| `op_host/apply_ftrl_infershape.cpp` | 48 | op_host | `InferShapeForApplyFtrl` | `OP_LOGE_WITH_INVALID_INPUT` | `EZ0004` | `DOCUMENTED_FORMAL` | `FORMAL_REPORTED` | `FORMAL_REPORTED_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:200` | `op_host/apply_ftrl_infershape.cpp -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 核对注册Arglist、actual/expected/reason和首报唯一性；通过后保留 |
| `op_host/apply_ftrl_infershape.cpp` | 50 | op_host | `InferShapeForApplyFtrl` | `OP_LOGE_WITH_INVALID_INPUT` | `EZ0004` | `DOCUMENTED_FORMAL` | `FORMAL_REPORTED` | `FORMAL_REPORTED_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:200` | `op_host/apply_ftrl_infershape.cpp -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 核对注册Arglist、actual/expected/reason和首报唯一性；通过后保留 |
| `op_host/apply_ftrl_infershape.cpp` | 52 | op_host | `InferShapeForApplyFtrl` | `OP_LOGE_WITH_INVALID_INPUT` | `EZ0004` | `DOCUMENTED_FORMAL` | `FORMAL_REPORTED` | `FORMAL_REPORTED_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:200` | `op_host/apply_ftrl_infershape.cpp -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 核对注册Arglist、actual/expected/reason和首报唯一性；通过后保留 |
| `op_host/apply_ftrl_infershape.cpp` | 59 | op_host | `InferShapeForApplyFtrl` | `OP_LOGE` | `EZ9999` | `INTERNAL_E9` | `INTERNAL_REPORTED` | `INTERNAL_E9_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:1077` | `op_host/apply_ftrl_infershape.cpp -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 展开调用链；参数/能力/执行/下层故障分类后改用正式码或仅日志透传 |
| `op_host/apply_ftrl_tiling.cpp` | 42 | op_host | `ApplyFtrlRegbaseTiling::CheckScalarShape` | `OP_LOGE_WITH_INVALID_INPUT` | `EZ0004` | `DOCUMENTED_FORMAL` | `FORMAL_REPORTED` | `FORMAL_REPORTED_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:200` | `op_host/apply_ftrl_tiling.cpp -> op_host/apply_ftrl_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/elewise/elewise_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 核对注册Arglist、actual/expected/reason和首报唯一性；通过后保留 |
| `op_host/apply_ftrl_tiling.cpp` | 47 | op_host | `ApplyFtrlRegbaseTiling::CheckScalarShape` | `OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON` | `EZ0009` | `DOCUMENTED_FORMAL` | `FORMAL_REPORTED` | `FORMAL_REPORTED_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:325` | `op_host/apply_ftrl_tiling.cpp -> op_host/apply_ftrl_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/elewise/elewise_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 核对注册Arglist、actual/expected/reason和首报唯一性；通过后保留 |
| `op_host/apply_ftrl_tiling.cpp` | 58 | op_host | `ApplyFtrlRegbaseTiling::CheckSameShape` | `OP_LOGE_WITH_INVALID_INPUT` | `EZ0004` | `DOCUMENTED_FORMAL` | `FORMAL_REPORTED` | `FORMAL_REPORTED_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:200` | `op_host/apply_ftrl_tiling.cpp -> op_host/apply_ftrl_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/elewise/elewise_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 核对注册Arglist、actual/expected/reason和首报唯一性；通过后保留 |
| `op_host/apply_ftrl_tiling.cpp` | 62 | op_host | `ApplyFtrlRegbaseTiling::CheckSameShape` | `OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON` | `EZ0010` | `DOCUMENTED_FORMAL` | `FORMAL_REPORTED` | `FORMAL_REPORTED_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:350` | `op_host/apply_ftrl_tiling.cpp -> op_host/apply_ftrl_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/elewise/elewise_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 核对注册Arglist、actual/expected/reason和首报唯一性；通过后保留 |
| `op_host/apply_ftrl_tiling.cpp` | 75 | op_host | `ApplyFtrlRegbaseTiling::CheckSameDtype` | `OP_LOGE_WITH_INVALID_INPUT` | `EZ0004` | `DOCUMENTED_FORMAL` | `FORMAL_REPORTED` | `FORMAL_REPORTED_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:200` | `op_host/apply_ftrl_tiling.cpp -> op_host/apply_ftrl_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/elewise/elewise_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 核对注册Arglist、actual/expected/reason和首报唯一性；通过后保留 |
| `op_host/apply_ftrl_tiling.cpp` | 80 | op_host | `ApplyFtrlRegbaseTiling::CheckSameDtype` | `OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON` | `EZ0021` | `DOCUMENTED_FORMAL` | `FORMAL_REPORTED` | `FORMAL_REPORTED_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:655` | `op_host/apply_ftrl_tiling.cpp -> op_host/apply_ftrl_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/elewise/elewise_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 核对注册Arglist、actual/expected/reason和首报唯一性；通过后保留 |
| `op_host/apply_ftrl_tiling.cpp` | 92 | op_host | `ApplyFtrlRegbaseTiling::CheckShapeAndType` | `OP_LOGE_WITH_INVALID_INPUT` | `EZ0004` | `DOCUMENTED_FORMAL` | `FORMAL_REPORTED` | `FORMAL_REPORTED_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:200` | `op_host/apply_ftrl_tiling.cpp -> op_host/apply_ftrl_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/elewise/elewise_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 核对注册Arglist、actual/expected/reason和首报唯一性；通过后保留 |
| `op_host/apply_ftrl_tiling.cpp` | 97 | op_host | `ApplyFtrlRegbaseTiling::CheckShapeAndType` | `OP_LOGE_WITH_INVALID_INPUT` | `EZ0004` | `DOCUMENTED_FORMAL` | `FORMAL_REPORTED` | `FORMAL_REPORTED_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:200` | `op_host/apply_ftrl_tiling.cpp -> op_host/apply_ftrl_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/elewise/elewise_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 核对注册Arglist、actual/expected/reason和首报唯一性；通过后保留 |
| `op_host/apply_ftrl_tiling.cpp` | 127 | op_host | `ApplyFtrlRegbaseTiling::DoElewiseTiling` | `OP_LOGE_WITH_INVALID_INPUT` | `EZ0004` | `DOCUMENTED_FORMAL` | `FORMAL_REPORTED` | `FORMAL_REPORTED_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:200` | `op_host/apply_ftrl_tiling.cpp -> op_host/apply_ftrl_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/elewise/elewise_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 核对注册Arglist、actual/expected/reason和首报唯一性；通过后保留 |
| `op_host/apply_ftrl_tiling.cpp` | 138 | op_host | `if` | `OP_LOGE_FOR_INVALID_DTYPE` | `EZ0019` | `DOCUMENTED_FORMAL` | `FORMAL_REPORTED` | `FORMAL_REPORTED_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:605` | `op_host/apply_ftrl_tiling.cpp -> op_host/apply_ftrl_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/elewise/elewise_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 核对注册Arglist、actual/expected/reason和首报唯一性；通过后保留 |
| `op_host/apply_ftrl_tiling.cpp` | 151 | op_host | `ApplyFtrlRegbaseTiling::SetTilingData` | `OP_LOGE` | `EZ9999` | `INTERNAL_E9` | `INTERNAL_REPORTED` | `INTERNAL_E9_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:1077` | `op_host/apply_ftrl_tiling.cpp -> op_host/apply_ftrl_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/elewise/elewise_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 展开调用链；参数/能力/执行/下层故障分类后改用正式码或仅日志透传 |
| `op_host/apply_ftrl_tiling.cpp` | 155 | op_host | `ApplyFtrlRegbaseTiling::SetTilingData` | `return` | `` | `NO_CODE` | `RETURN_ONLY` | `RETURN_WITHOUT_REPORT` | `` | `` | 确认该失败路径的首报责任；无下层首错时在根因层补正式码 |
| `op_host/apply_ftrl_tiling.cpp` | 161 | op_host | `ApplyFtrlRegbaseTiling::SetTilingData` | `OP_LOGE` | `EZ9999` | `INTERNAL_E9` | `INTERNAL_REPORTED` | `INTERNAL_E9_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:1077` | `op_host/apply_ftrl_tiling.cpp -> op_host/apply_ftrl_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/elewise/elewise_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 展开调用链；参数/能力/执行/下层故障分类后改用正式码或仅日志透传 |
| `op_host/apply_ftrl_tiling.cpp` | 173 | op_host | `ApplyFtrlRegbaseTiling::RunTiling` | `return` | `` | `NO_CODE` | `RETURN_ONLY` | `RETURN_WITHOUT_REPORT` | `` | `` | 确认该失败路径的首报责任；无下层首错时在根因层补正式码 |
| `op_host/apply_ftrl_tiling.cpp` | 182 | op_host | `ApplyFtrlRegbaseTiling::RunTiling` | `OP_LOGE` | `EZ9999` | `INTERNAL_E9` | `INTERNAL_REPORTED` | `INTERNAL_E9_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:1077` | `op_host/apply_ftrl_tiling.cpp -> op_host/apply_ftrl_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/elewise/elewise_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 展开调用链；参数/能力/执行/下层故障分类后改用正式码或仅日志透传 |
| `op_host/apply_ftrl_tiling.cpp` | 186 | op_host | `ApplyFtrlRegbaseTiling::RunTiling` | `return` | `` | `NO_CODE` | `RETURN_ONLY` | `RETURN_WITHOUT_REPORT` | `` | `` | 确认该失败路径的首报责任；无下层首错时在根因层补正式码 |
| `op_host/apply_ftrl_tiling.cpp` | 190 | op_host | `ApplyFtrlRegbaseTiling::RunTiling` | `OP_LOGE_WITHOUT_REPORT` | `` | `NO_CODE` | `LOG_ONLY` | `LOWER_LAYER_RETURN` | `/tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h:1076` | `op_host/apply_ftrl_tiling.cpp -> op_host/apply_ftrl_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/pkg_inc/op_common/atvoss/elewise/elewise_tiling.h -> /tmp/apply_ftrl_error_deps/opbase/include/op_common/log/log.h` | 确认下层已首报正式码并保留关联字段；当前层不得重复上报 |

## 静态审计结论

- 13条路径尚未达到正式码上报并返回的静态完成条件
- 1个CMake路径表达式未展开
- 52个错误码相关include未解析
- `LOWER_LAYER_RETURN`只有在下层正式首错已通过负向日志验证后，才可由评审者判定该路径完成。

## 编译验证

- 状态：`待补充`
- 受影响target：
- 构建命令与环境：
- 结果与首个有效错误：

## 测试用例

- 状态：`待补充`
- 新增或修改的测试：
- 负向场景与预期错误码：
- 执行命令、结果与首错唯一性：
- 未覆盖项：

## 最终结论

- 是否可关闭：`否`
- 原因：编译验证与测试用例结果尚未补充。完成验证后由执行者更新本节。
