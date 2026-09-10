# AntiMxQuant Torch 适配下沉日志

## 范围

- 日期：2026-09-09。
- 任务：将既有 `npu_anti_mx_quant` 的 schema、Meta、eager ACLNN wrapper 和 GE converter 下沉到算子目录。
- 工作流：使用 `ops-registry-invoke-workflow` 的开发、验证和归档职责划分；本次是既有适配迁移，不新建算子或重新设计 Kernel/Tiling。
- 保留用户已有工作区修改，不修改三个原适配仓，不执行提交、打标签或推送。

## 状态

| 项目 | 状态 | 证据 |
| --- | --- | --- |
| 原接口及动态符号核对 | 完成 | [接口审计](README.md#接口可见性审计) |
| 算子目录适配与导出 | 完成 | Python schema/Meta/Dispatcher、C++ wrapper、GE converter；`quant/__init__.py` 导出 |
| 单算子 wheel 构建安装 | 完成 | `build_out_anti/cann_ops_nn_anti-1.0.1-py3-none-any.whl`，安装至 `yanzhi` 环境 |
| 独立标杆与可执行用例 | 完成 | [测试入口](../tests/ut/torch_extension/README.md) |
| 最终 NPU eager 验证 | 完成 | 12 项真实 NPU 用例通过；[验证报告](../tests/reports/torch_extension_migration_report.md) |
| 最终动态链接验证 | 完成 | 最终 JIT `.so` 的 `ldd -r` 无缺失依赖或未解析强符号 |
| 原接口对比及图模式 | 环境受限 | 5 项原接口对比与 9 项图测试跳过，原因及已有尝试见验证报告 |

## 开发记录

1. 对照 op-plugin 的 C++/schema/Meta、torch_npu dtype 转换和 TorchAir converter，保留省略 `src_type=292` 与显式 `src_type=None` 选择 `296` 的区别。
2. 使用公开 ATen 分配输出、仓内 `ACLNN_CMD` 执行 ACLNN；复制当前算子需要的内部 dtype 映射，移除内部 dtype 日志，并记录执行宏缓存和确定性行为的差异。
3. 固定 FP4 最后一维打包语义，支持 dtype 别名和 uint8 E8M0 scale 位解释。补充 FP4 末维展开的 int64 上界检查，避免零元素超大维度触发整数溢出。
4. 在用户指定的 conda/CANN 环境中完成四种源格式的 NPU 冒烟校验。最终测试独立记录数值校验、原接口对比和图模式状态，不用跳过项代替通过项。
5. 最终套件 52 项中 38 通过、14 跳过、0 失败；其中 CPU/Meta/FakeTensor 26 项、NPU eager 12 项通过。JUnit XML、动态链接输出和复现命令已归档；图模式因环境限制未验收。
