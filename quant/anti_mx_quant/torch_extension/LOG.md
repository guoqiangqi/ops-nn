# AntiMxQuant Torch 适配下沉日志

## 范围

2026-09-09 至 2026-09-10，将既有 `npu_anti_mx_quant` 的 schema、Meta、eager ACLNN wrapper 和 GE converter 下沉到算子目录。使用 `ops-registry-invoke-workflow` 的开发、验证与归档职责划分；本次是已有适配迁移，不新建 Kernel/Tiling 设计。根据后续要求，参考 `mx_to_block_mx_quant` 改用公共 `op_api_common.h`、两成员 TensorWrapper 和 `EXEC_NPU_CMD_EXT`。用户最终确认单例 stride 和非零 offset 均为上游问题，两项本地兼容已全部回退。

## 状态

| 项目 | 状态 | 证据 |
| --- | --- | --- |
| 接口及动态符号核对 | 完成 | [接口审计](README.md#接口可见性审计) |
| 算子目录适配与导出 | 完成 | schema/Meta/Dispatcher、C++ wrapper、GE converter |
| 单算子 wheel 构建安装 | 完成 | `build_out/cann_ops_nn_anti-1.0.1-py3-none-any.whl`，安装于 `yanzhi` |
| 独立标杆与用例归档 | 完成 | [测试入口](../tests/ut/torch_extension/README.md) |
| 历史完整套件 | 历史通过 | 仍保留 offset clone 时，V2 53 passed、5 legacy skipped |
| 零 offset FP8/FP4 eager/graph | 通过 | 当前源码重建后 4 passed、54 deselected；不代表完整套件 |
| 公共宏 V1 单例维度 | 等待环境更新 | 上游已修复；按要求移除本地 stride 兼容，保留用例 |
| 公共宏 V1/V2 非零 FP4 offset | 等待环境更新 | 用户确认上游 bug；clone 已删除，保留回归用例 |
| 动态链接 | 通过 | 当前源码重建后 ldd -r 无缺失依赖或未解析符号 |
| 原接口对比 | 环境缺注册 | 历史完整套件 5 项跳过 |

## 开发记录

1. 对照原 C++/schema/Meta/converter，保留省略 `src_type=292` 与显式 None 选择 296 的差异；默认输出 BF16，FP4 按末维解包。
2. 以公开 `ConvertType(ScalarType)` 替换原生 dtype→ACL 内部链；参考算子复制缺少公开反向入口的 ACL→ATen 映射和 shape 转换。输出使用 `at::empty`，执行交给 `EXEC_NPU_CMD_EXT`。
3. 回退前实测公共 FP4 转换的 V1 单例轴选择和 V1/V2 offset 单位问题：曾以 stride 调整处理单例维（已在第 6 项回退），以 clone 处理非零 offset（已在第 8 项回退）。删除临时 padding/裁剪及 Python 冗余归一化。
4. 修复测试 GE 初始化顺序：初始化前的兼容查询失败会被 LRU 缓存。通过真实 GeConcreteGraph 初始化后，构图与图编译全部通过；未 mock、未清缓存、未跳过图验证。
5. 回退前 V1 完整测试 53 passed、5 legacy skipped；另 V2 FP4/stream 7 passed。相关机器证据原样保留，作为历史记录。
6. 2026-09-10，按用户明确要求删除单例维度的 `as_strided`/stride=2 兼容；上游 `CollectB4ShapeInfo` 已修复，本机旧库等待更新。当时仍保留 FP4 非零 offset 的 `clone()`，以及全部单例回归用例。
7. 仅删除单例兼容后重建安装 wheel，V2 完整测试 53 passed、5 legacy skipped（60.623 秒）；该历史版本源码与安装一致，动态链接通过。原 `EXEC_NPU_CMD` 的 V1/V2 共用转换链仍漏掉 FP4 offset 乘 2，分析与历史证据见 [验证报告](../tests/reports/torch_extension_migration_report.md)。
8. 用户确认 offset 也是上游 bug，按要求删除 `x_for_acl` 和非零 offset 的 clone，恢复 `TensorWrapper{x, x_acltype}`。当前源码与此前已实测的无 clone 探针完全相同；V1/V2 offset=2/3 的数值错误证据复用，等待新版 op-plugin，不重复已知失败测试，也不修改、跳过或 xfail 回归用例。
9. 两项兼容均回退后，vendor wheel 重建安装，4 项零 offset FP8/FP4 eager/graph 冒烟通过（59.629 秒，54 项未选择），动态链接通过。工作区、wheel 与安装源码一致。新 JUnit 和链接证据见 [验证报告](../tests/reports/torch_extension_migration_report.md)，历史机器证据保留，完整验收等待上游更新。

保留其他工作区修改，没有修改原三个适配仓或算子 Kernel/Tiling，也未执行提交、标签或推送。
