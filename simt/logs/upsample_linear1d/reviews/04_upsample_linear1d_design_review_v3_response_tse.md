# upsample_linear1d 测试审查修复响应（第3轮）

## 修复概要
- 审查报告: 设计审查报告第3轮（指出 fp16 用例 #104-#106 的 precision_tolerances 异常）
- 修复文件: `/home/zhongheng/code/gen_simt_code/outputs/upsample_linear1d/test_case/03_upsample_linear1d_blackbox_tse.csv`
- 修复时间: 2026-06-08

## 问题逐项响应

| # | 审查问题 | 是否接受 | 修复措施 | 根因追溯 | 修改前 | 修改后 |
|---|---------|---------|---------|---------|--------|--------|
| 1 | 用例 #104（fp16 + alignCorners=True + scale=2.0）的 precision_tolerances 为 (0.03, 0.03)，超出 SE 文档要求的 fp16 最大绝对误差 <1e-3 | 接受 | 将 precision_tolerances 从 ((0.03, 0.03),) 修改为 ((0.001, 0.001),) | 生成时误将 fp16 alignCorners=True+scale 组合用例容差设为与 bf16 相近的宽松值，未严格按 SE 文档 dtype 精度约束设置 | ((0.03, 0.03),) | ((0.001, 0.001),) |
| 2 | 用例 #105（fp16 + alignCorners=True + scale=0.5）的 precision_tolerances 为 (0.03, 0.03)，超出 SE 文档要求的 fp16 最大绝对误差 <1e-3 | 接受 | 将 precision_tolerances 从 ((0.03, 0.03),) 修改为 ((0.001, 0.001),) | 同上根因 | ((0.03, 0.03),) | ((0.001, 0.001),) |
| 3 | 用例 #106（fp16 + alignCorners=True + scale=3.0）的 precision_tolerances 为 (0.03, 0.03)，超出 SE 文档要求的 fp16 最大绝对误差 <1e-3 | 接受 | 将 precision_tolerances 从 ((0.03, 0.03),) 修改为 ((0.001, 0.001),) | 同上根因 | ((0.03, 0.03),) | ((0.001, 0.001),) |

## 修复验证
- 用例覆盖完整性检查: 通过（仅修改 3 条用例的容差值，未删除或新增用例，总用例数仍为 109 条）
- 修复后用例数量: 109
- CSV 中 `0.03` 值已完全清除（grep 验证无残留）
- 所有 fp16 用例的 precision_tolerances 现已统一为 ((0.001, 0.001),)，与 SE 文档 fp16 精度要求一致