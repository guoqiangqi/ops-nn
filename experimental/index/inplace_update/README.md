# InplaceUpdate

## 产品支持情况

| 产品 | 配置 |
| --- | --- |
| Atlas A2 训练系列产品 | `ascend910b` |

## 功能说明

按索引将 `v` 中的行替换到 `x`，生成独立输出 `y`。不修改输入 `x`，也不要求 `y` 与 `x` 共享存储。
未被更新的行保持原值；同一目标行重复出现时使用最后一次更新。合法负索引按第一维长度归一化。

## 参数说明

| 名称 | 输入/输出 | 必选/可选 | 类型 | ND 形状 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | 必选 | FLOAT16、BF16、FLOAT、DOUBLE、INT8/16/32/64、UINT8/16/32/64、BOOL | `[R, ...]` |
| `i` | 输入 | 必选 | INT32 | `[K]` |
| `v` | 输入 | 必选 | 与 `x` 相同 | `[K, ...]`，尾部维度与 `x` 一致 |
| `y` | 输出 | 必选 | 与 `x` 相同 | 与 `x` 相同 |

## 约束说明

- 使用连续 ND 张量；静态形状的维数不超过 8，Host 不读取输入数值。
- 调用者应保证 `i` 是一维，`v` 的第一维等于索引数，尾部维度及 dtype 与 `x` 一致。
- 正常输入索引范围为 `[-R, R)`；越界索引在 Device 侧被跳过，不产生 Host 异常。
- 空输出不执行搬运。输出形状推导支持未知维度，但实际 tiling 要求可确定的非负维度。
- 这是输出张量形式的 `InplaceUpdate`，不是承诺修改原输入的 aclnn 原地接口。
- 每核独占自己的输出区间；大索引分支按行分工，双槽 UB 容量包含两份缓冲。

## 调用说明

本实现提供 GE/ACL 单算子入口，示例通过 `aclopCompileAndExecute("InplaceUpdate", ...)` 调用。
`ACLNNTYPE aclnn_exclude` 表示本目录不生成 aclnn 包装接口；没有可调用的 `aclnnInplaceUpdate` 符号。
不能只把示例改名为 `test_aclnn_*` 就当作已有 aclnn 接口。

先安装与设备匹配的 CANN Toolkit、算子开发依赖及构建生成的 OPP 包，执行 Toolkit 的
`set_env.sh`，并按 OPP 安装说明加载其环境。`ASCEND_HOME_PATH` 必须指向所用 Toolkit，
自定义 OPP 包须在当前运行环境的算子搜索路径内。随后在本算子目录执行：

```bash
bash examples/run.sh --help
bash examples/run.sh --build-only
bash examples/run.sh 0
```

最后一项的 `0` 是设备编号；成功输出 `InplaceUpdate example passed`，构建、运行或精度核对失败时返回非零状态。
不使用仓库 `--run_example` 对 `test_aclnn_*` 的自动发现入口；`examples/run.sh` 是该 ACL 示例的明确入口，
它构建并执行 CMake 目标 `test_aclop_inplace_update`。

示例复用 `experimental/common/examples/acl_op_runner.h` 和 `run_aclop_example.sh`。
公共文件由 #12317 先行交付；合入顺序为 #12317 → #12318 → #12301。
后续 PR 合入前同步已合入的公共文件，使最终差异仅保留各自算子内容。

Host tiling 单测位于 `tests/ut/op_host/test_inplace_update_tiling.cpp`，覆盖主调度、数据字节宽度、
空张量、尾块、UB 预算及无效形状；推导单测仍位于同目录。
