# InternVlAddRmsNorm

## 功能说明

InternVlAddRmsNorm 融合 residual add 与 RMSNorm：

residual_out = x + residual

y = residual_out / sqrt(mean(residual_out * residual_out) + epsilon) * gamma

对外 ACLNN 接口为 aclnnInternVlAddRmsNorm。

领导汇报中的通用功能名为 aclnn_add_rms_norm。

## 输入输出

输入：
- x
- residual
- gamma
- epsilon

输出：
- y
- residual_out

## 数据类型

支持 FLOAT16、FLOAT、BFLOAT16。

## 调用说明

ACLNN 文档见 docs/aclnnInternVlAddRmsNorm.md。
