# ScatterAdd 内部 op type 改名说明

## 结论

`aclnnScatterAdd` 的外部接口保持不变，但内部 AICore op type 必须使用 `ScatterAddCustom`，不能继续注册为 `ScatterAdd`。

原因不是 kernel 实现问题，而是运行环境里已经存在 CANN 内置 `ScatterAdd` host tiling 注册。同名注册会让执行链命中内置 `ScatterAdd` 的 tiling parse/compileInfo 逻辑，导致 custom 包里的 tiling、binary config 和运行时实际使用的 host 逻辑不一致。

## 冲突机制

运行时按照 op type 查找 host 能力，包括 op definition、infershape、tiling、tiling parse 和 binary kernel config。

如果 custom 算子也叫 `ScatterAdd`，则会和 toolkit 内置 `ScatterAdd` 使用同一个 op type key。即使安装到隔离 vendor，例如 `custom_nn_nn`，同名 op type 仍可能进入内置 host tiling 路径。

已观察到的典型失败日志如下：

```text
TilingPrepare4ScatterAdd
compile info not contain [_pattern]
tiling compile info parse failed
Kernel GetWorkspace failed
```

这个日志说明运行时进入的是内置 `ScatterAdd` 的 tiling 准备逻辑，而不是当前 custom 实现预期的 host tiling 闭环。内置 `ScatterAdd` 期望自己的 compileInfo 字段，例如 `_pattern`；custom binary/config 没有按内置逻辑生成这些字段，因此 `GetWorkspaceSize` 阶段失败。

## 为什么 vendor 隔离不够

`custom_nn_nn` 能隔离安装路径和动态库加载优先级，但不能改变 op type 本身。

也就是说：

- `custom_nn_nn` 解决的是“加载哪个 vendor 包”的问题。
- `ScatterAddCustom` 解决的是“运行时查找哪个 op type 注册”的问题。

如果 op type 仍然叫 `ScatterAdd`，即使 custom 包被加载，host tiling 注册表里仍存在同名内置项，执行链就可能被内置逻辑抢走。改成 `ScatterAddCustom` 后，runtime 查找的是一个新的 op type key，内置 `ScatterAdd` 不再参与匹配。

## 当前命名关系

| 层级 | 名称 | 是否对用户可见 | 说明 |
| --- | --- | --- | --- |
| aclnn API | `aclnnScatterAddGetWorkspaceSize` / `aclnnScatterAdd` | 是 | 对外接口不变，测试和业务仍调用原 API。 |
| L0 custom op | `l0op::ScatterAddCustom` | 否 | aclnn 内部添加到 launcher 的 custom op。 |
| runtime op type | `ScatterAddCustom` | 否 | host 注册、tiling、binary config、simplified key 使用该名称。 |
| kernel source file | `scatter_add.cpp` | 否 | 源文件名保持不变，由 `opFile.value=scatter_add` 指向。 |
| kernel entry | `scatter_add_custom` | 否 | `asc_opc` 会按 `ScatterAddCustom` 推导 main_func，因此需要 wrapper。 |

## 必须保持一致的注册点

内部 op type 改为 `ScatterAddCustom` 后，下列位置必须一致：

- `op_graph/scatter_add_proto.h`：`REG_OP(ScatterAddCustom)`。
- `op_host/scatter_add_def.cpp`：`OP_ADD(ScatterAddCustom)`。
- `op_host/scatter_add_infershape.cpp`：`IMPL_OP_INFERSHAPE(ScatterAddCustom)`。
- `op_host/scatter_add_tiling.cpp`：`IMPL_OP_OPTILING(ScatterAddCustom)`。
- `op_host/op_api/scatter_add.cpp`：`OP_TYPE_REGISTER(ScatterAddCustom)`，并通过 `ADD_TO_LAUNCHER_LIST_AICORE(ScatterAddCustom, ...)` 下发。
- `op_host/config/ascend910b/scatter_add_binary.json`：`op_type` 和 `bin_filename` 使用 `ScatterAddCustom`。
- `op_host/config/ascend910b/scatter_add_simplified_key.ini`：section 使用 `[ScatterAddCustom]`。
- `op_kernel/scatter_add.cpp`：保留原 `scatter_add` 入口，同时增加 `scatter_add_custom` wrapper，复用同一个实现。

`opFile.value` 不需要改成 `scatter_add_custom`。它指向 kernel 源文件名，当前仍为 `scatter_add`。

## 验证方式

打包安装到隔离 vendor：

```bash
cd /mnt/workspace/ops-nn_6454
bash build.sh --pkg --soc=ascend910b --ops=scatter_add --experimental --vendor_name=custom_nn
/mnt/workspace/ops-nn_6454/build_out/cann-ops-nn-custom_nn-linux.aarch64.run --quiet \
  --install-path=/home/developer/Ascend/cann-8.5.2/opp
printf 'load_priority=custom_nn_nn\n' > /home/developer/Ascend/cann-8.5.2/opp/vendors/config.ini
```

检查 custom 包是否生成了非空 binary config：

```bash
sed -n '1,80p' \
  /home/developer/Ascend/cann-8.5.2/opp/vendors/custom_nn_nn/op_impl/ai_core/tbe/kernel/config/ascend910b/scatter_add.json
```

期望看到 `binList` 中的 simplified key 使用 `ScatterAddCustom`。

检查 custom runner 是否链接到隔离 vendor 的 op_api：

```bash
LD_LIBRARY_PATH=/home/developer/Ascend/cann-8.5.2/opp/vendors/custom_nn_nn/op_api/lib:$LD_LIBRARY_PATH \
ldd /mnt/workspace/case_acl_scatter_add_perf/aclnn_scatter_add_perf_dim_sml_custom/build/execute_scatter_add_op \
  | grep libcust_opapi
```

期望输出路径包含：

```text
/home/developer/Ascend/cann-8.5.2/opp/vendors/custom_nn_nn/op_api/lib/libcust_opapi.so
```

## 判断是否仍被内置抢走

如果日志里出现下面的内置 tiling 函数，说明仍然走到了内置 `ScatterAdd` host 路径：

```text
TilingPrepare4ScatterAdd
compile info not contain [_pattern]
```

正确的 custom 路径应命中 `ScatterAddCustom`，并且 custom host tiling 日志中可看到类似：

```text
Hit custom ScatterAdd tiling
```

## 设计取舍

这个改名只改变内部 runtime op type，不改变用户侧 API 和算子语义。它的作用是让 custom host tiling、compileInfo、binary config 和 kernel 二进制形成闭环，避免和 toolkit 内置 `ScatterAdd` 共用同一个注册 key。

因此这里的“别名”不是功能别名，也不是为了规避测试命名，而是为了隔离 runtime 注册空间。
