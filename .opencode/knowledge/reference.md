# 相关知识查阅手册

## 参考示例及应用场景

| 示例 | 路径 | 适用场景 |
|-----|------|---------|
| add_layer_norm | `knowledge/example/ops-nn/add_layer_norm/` | ops-nn仓的复杂融合规则重构 |
| quant_batch_matmul_v4_to_v3 | `knowledge/example/ops-nn/quant_batch_matmul_v4_to_v3/` | ops-nn仓含可选输入与输入重映射的 V4 算子替换为 V3 算子融合规则重构 |
| where | `knowledge/example/ops-nn/where/` | ops-nn仓简单融合规则重构 |
| - | - | - |

## 工具手册及公共知识

开发前请仔细阅读以下工具手册：
| 手册名称 | 路径 | 适用场景 |
|-----|------|---------|
| fusion_pass_notebook_pattern | `knowledge/common/pass_framework_relate/fusion_pass_notebook_pattern.md` | pass框架重构指南，含可选输入 Pattern 和输入重映射 Replacement |
| fusion_pass_utils | `knowledge/common/pass_framework_relate/fusion_pass_utils.md` | pass框架工具函数说明（GetInputsInfo、InferShape、输入 desc 保留、attr 默认值转换等） |
| fusion_pass_ut_guide | `knowledge/common/pass_framework_relate/fusion_pass_ut_guide.md` | pass新框架下的UT编写指南，含 CSV 参数化和输入重映射校验 |
| es_notebook | `knowledge/common/es_api_relate/es_notebook.md` | es工具手册 |
| es_api | `knowledge/common/es_api_relate/es_api.md` | es api接口手册 |
| operator_list | `knowledge/common/operator_list.json` | 算子目录及对应仓 |
| fusion_pass_common_errors | `knowledge/mistake_correction/fusion_pass_common_errors.md` | 常见错误与解决方案，含 optional input、输入重映射、attr 默认值转换问题 |
