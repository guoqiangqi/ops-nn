# 仓库与算子识别清单

写 UT 前先定位事实，不要默认目录或框架。

## 路径发现

优先用：

```bash
rg --files | rg '/op_host/.*(_tiling|_infershape|_def)\.(cpp|h)$'
rg --files | rg '/tests/(ut|framework_normal|comm|utest)'
```

确认：

- 算子根目录：可能是 `attention/<op>`、`moe/<op>`、`normalization/<op>`、`<op>` 等。
- op_host 文件：可能有 `*_tiling.cpp`、`*_tiling_base.cpp`、`*_tiling_general.cpp`、arch 子目录文件。
- op_kernel 文件：可能不存在，也可能有模板 tiling key 头。
- tests 结构：复用同仓库同类算子的组织方式。

## 必读源码

1. `_def.cpp`
   - Input/Output 顺序。
   - `ParamType(OPTIONAL)` 的 index。
   - Attr 字符串、顺序、类型。

2. `_infershape.cpp`
   - 输出 shape 规则。
   - 是否读取 optional tensor。

3. `*_tiling*.cpp`
   - `OP_CHECK` / `GRAPH_FAILED` 分支。
   - `GetInputShape` vs `GetOptionalInputShape` / `GetOptionalInputTensor`。
   - `CompileInfo` 使用字段。
   - `IsCapable()` / `GetTilingKey()`。

4. `op_api/aclnn_<op>.cpp`
   - 文件存在才写 op_api UT。
   - 自动生成 aclnn 但仓内无手写 cpp 时，不强行补 op_api UT。

## 参考算子优先级

1. 同仓库、同目录族、同 UT 框架的邻近算子。
2. 同类算子：attention/moe/normalization/math 等各自找同类参考。
3. 找不到同类时，才参考其他 framework_normal 算子的 CMake 组织方式，不能照搬 shape、attr、optional 语义。
