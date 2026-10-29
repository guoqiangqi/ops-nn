# 检视意见核查结论 02：def.cpp 头注释「仅支持 ascend950」漂移

- 来源：op-interface-review，[P3]
- 对象：`norm/in_training_reduce_grad/op_host/in_training_reduce_grad_def.cpp`

## 评审意见原文

> def.cpp 头部注释(L19)仍写「仅支持 ascend950 (arch35)」，但本 PR 已新增 ascend350 的 AddConfig（本行），CMakeLists/binary.json/tiling 均增加 ascend350，建议同步注释为 ascend950/ascend350，避免文档与实现漂移。

## 核查结论

**接纳。** 评审描述属实，且为全目录唯一一处漂移。

## 证据

| 事实 | 位置 |
|---|---|
| 头注释仍写「仅支持 ascend950 (arch35)」 | `op_host/in_training_reduce_grad_def.cpp:19` |
| 同文件已注册双 soc：`AddConfig("ascend950", ...)` + `AddConfig("ascend350", ...)` | `op_host/in_training_reduce_grad_def.cpp:77-78` |
| CMakeLists 双 soc | `CMakeLists.txt:13`（SUPPORT_COMPUTE_UNIT）、`:24`（add_kernel_sources） |
| ascend350 二进制配置已存在 | `op_host/config/ascend350/in_training_reduce_grad_binary.json` |
| 全目录扫描：其余 `ascend950` 出现处（CMakeLists、docs/*.md、AddConfig 代码行）均已正确描述双平台；README/op_kernel/examples 无 soc 声明，无第二处需改 | 仓内 grep |

## 功能影响

**无（纯注释，不影响编译与运行）。**

## 处置建议

`def.cpp:19` 一行修改：

```diff
- * 仅支持 ascend950 (arch35)
+ * 仅支持 ascend950/ascend350 (arch35，dav_3510 架构共享内核)
```

可与 01/03/04 号结论的待定项合并为一个注释/文档小补丁。
