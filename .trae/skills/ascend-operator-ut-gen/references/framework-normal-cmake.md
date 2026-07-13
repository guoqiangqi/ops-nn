# framework_normal CMake 规则

优先对齐当前仓库已有 framework_normal UT。以下是通用结构，具体变量名和 target 名以仓库为准。

## 推荐目录

```text
tests/
├── CMakeLists.txt
└── ut/
    ├── CMakeLists.txt
    ├── op_host/
    │   ├── CMakeLists.txt
    │   ├── test_<op>_infershape.cpp
    │   └── <arch>/
    │       ├── CMakeLists.txt
    │       └── test_<op>_tiling.cpp
    └── op_api/
        ├── CMakeLists.txt
        └── test_aclnn_<op>.cpp
```

`<arch>` 必须是当前仓库 CMake 会收集的目录，例如 `arch22`、`arch32`、`arch35`。不要默认 `arch22`。

## 通用规则

- `op_host` 根目录只注册 infershape 和递归 arch 子目录。
- tiling UT 放 arch 子目录，避免在 `op_host` 根目录注册。
- 手写 aclnn 才建 `op_api`。
- 迁移 legacy UT 时，先保证新 UT 编译运行，再删除或停用旧 `tests/comm`、`tests/utest`、`tests/utest_aclnn`。

## 验收点

- tiling UT 源文件确实被编译，不是只编了 `empty.cpp`。
- host UT target 中有 `<Op>Tiling` suite。
- op_api UT 存在时，对应 op_api target 有用例。
- build/test 命令来自当前仓库，不臆造固定 target。
