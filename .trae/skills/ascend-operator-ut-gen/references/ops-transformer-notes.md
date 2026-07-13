# ops-transformer 经验

仅在当前仓库确认是 ops-transformer 时使用。

## 常见 build

常见命令：

```bash
bash build.sh -u --ops=<op>
```

但仍要以当前分支 `build.sh`、CI 脚本和用户环境为准。

## 常见 target / 路径

- host UT 可执行文件常见：`build/tests/ut/framework_normal/op_host/transformer_op_host_ut`
- op_api UT target 常见：`transformer_op_api_ut`
- `BUILD_PATH` 通常由 `build.sh -u` 设置；直接 cmake/make 可能导致全局 SetUp 失败。

## arch 目录

910b / 910_93 常见映射到 `arch22`。如果 tiling UT 放在 `arch32` 等非默认目录，可能需要在 `tests/CMakeLists.txt` 里 append 对应 arch。

仍需读取当前仓库 `ut.cmake`、根 CMake 和已有同类算子确认。
