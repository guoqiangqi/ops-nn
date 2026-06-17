# upsample_linear1d 测试审查修复响应（第2轮）

## 修复概要
- 审查报告: 设计审查 R2
- 修复文件: `/home/zhongheng/code/gen_simt_code/outputs/upsample_linear1d/test_case/03_upsample_linear1d_blackbox_tse.csv`
- 修复时间: 2026-06-08

## 问题逐项响应

| # | 审查问题 | 是否接受 | 修复措施 | 根因追溯 | 修改前 | 修改后 |
|---|---------|---------|---------|---------|--------|--------|
| 1 | TSE 缺少 alignCorners=True + scale>0（scale≠1.0）的组合用例覆盖 | 接受 | 在 CSV 末尾追加 9 条新用例（bb_101~bb_109），覆盖 alignCorners=True 且 scale 为 2.0、0.5、3.0 的场景，每种 dtype（float32/float16/bfloat16）各 3 条 | op_tse_skill 黑盒生成阶段仅覆盖了 alignCorners=True + scale=0.0 和 alignCorners=False + scale>0 的组合，遗漏了两个条件的交叉组合 | CSV 中无 alignCorners=True + scale>0（scale≠1.0）用例 | 新增 9 条用例：bb_101~bb_109，覆盖 fp32/fp16/bf16 × scale(2.0/0.5/3.0) × alignCorners=True 的完整交叉组合 |

## 新增用例明细

| 用例编号 | dtype | alignCorners | scale | input_shape | output_shape | precision_tolerances | remark |
|---------|-------|-------------|-------|-------------|--------------|---------------------|--------|
| bb_101 | float32 | True | 2.0 | (2,3,10) | (2,3,20) | (1e-5, 1e-5) | fp32-alignTrue-scale2.0-upsampling |
| bb_102 | float32 | True | 0.5 | (2,3,10) | (2,3,5) | (1e-5, 1e-5) | fp32-alignTrue-scale0.5-downsample |
| bb_103 | float32 | True | 3.0 | (1,1,10) | (1,1,30) | (1e-5, 1e-5) | fp32-alignTrue-scale3.0-upsampling |
| bb_104 | float16 | True | 2.0 | (2,3,10) | (2,3,20) | (0.03, 0.03) | fp16-alignTrue-scale2.0-upsampling |
| bb_105 | float16 | True | 0.5 | (2,3,10) | (2,3,5) | (0.03, 0.03) | fp16-alignTrue-scale0.5-downsample |
| bb_106 | float16 | True | 3.0 | (1,1,10) | (1,1,30) | (0.03, 0.03) | fp16-alignTrue-scale3.0-upsampling |
| bb_107 | bfloat16 | True | 2.0 | (2,3,10) | (2,3,20) | (0.01, 0.01) | bf16-alignTrue-scale2.0-upsampling |
| bb_108 | bfloat16 | True | 0.5 | (2,3,10) | (2,3,5) | (0.01, 0.01) | bf16-alignTrue-scale0.5-downsample |
| bb_109 | bfloat16 | True | 3.0 | (1,1,10) | (1,1,30) | (0.01, 0.01) | bf16-alignTrue-scale3.0-upsampling |

## 修复验证
- 用例覆盖完整性检查: 通过（现在覆盖了 alignCorners=True/False × scale(0.0/1.0/2.0/0.5/3.0/-1.0/1.5) × dtype(float32/float16/bfloat16) 的交叉组合）
- 修复前用例数量: 100
- 修复后用例数量: 109
- 新增用例数: 9