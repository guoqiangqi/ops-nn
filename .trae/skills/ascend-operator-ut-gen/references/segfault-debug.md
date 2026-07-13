# UT Segfault 排查

Segfault 常见于 optional 输入、IrInstanceNum、BUILD_PATH 或空 shape 被强解引用。

## 常见症状

| 栈顶/日志 | 含义 | 动作 |
|---|---|---|
| `Shape::GetDim` 且 `this` 非法 | 空/未实例化输入被当有效 shape 用 | 查 optional index 和 `IrInstanceNum` |
| `GetOptionalInputTensor` 附近崩 | `IrInstanceNum` 与 shape/const tensor 不一致 | 对齐每一路 instance |
| `[ RUN ]` 后直接崩 | 当前 case 构造进入空指针路径 | 缩小到该 case，改为合法正例或提前失败负例 |
| `getenv BUILD_PATH failed` | 未用仓库官方 UT build 入口 | 用当前仓库 build 脚本或设置环境 |

## coredump

如果 CMake post-build 运行 UT 崩溃，可能删除 UT exe，但 core 和 host UT so 仍可分析。具体命令以仓库 build 目录为准：

```bash
gdb -batch -ex "thread apply all bt" -c /path/to/core.* /path/to/lib*_ut.so
```

先定位 `[ RUN ] <Suite>.<Case>`，再检查该用例 optional 输入是否实例化。
