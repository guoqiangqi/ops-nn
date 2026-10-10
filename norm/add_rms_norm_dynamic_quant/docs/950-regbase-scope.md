# Ascend 950（regbase）修改范围与人工审核点

本次修复以固定主线 `9e3fffdfb715b692216c2d61cdf14238ba39c1c9` 为对照，只修改 Ascend 950 路径及其必要的共用入口。其他产品专用 kernel 和 tiling 不在本次检视、修改和上板验证范围。

## 修改范围

- SINGLE_ROW 修复位于 `op_kernel/arch35/`。无 smooth2 时通过 AllocTensor 获取 scratch，复制第二路计算源，避免空队列 DeQue 和破坏第一路的归一化结果。
- ACLNN V1 的新增 dtype 一致性检查位于 `Ops::NN::AclnnUtil::IsRegbase()` 分支内。分支为 false 时，保留固定主线原有的检查及返回行为。
- ACLNN V2 实现恢复固定主线的原 regbase 条件；不将 950 已有检查推广到其他产品。
- native V1/V2 的原 InferShape、InferDataType 和原辅助函数保留。新增 dispatch 仅在 GE 编译目标明确为 Ascend950 时调用 Regbase 函数；非 950 或查询失败时调用原函数。
- 推导阶段从 `fe::PlatformInfoManager::GeInstance()` 读取 GE 目标，避免根据当前 ACL 设备误判离线编译目标。新增 shape/dtype/mask 检查及动态维处理只在该 950 分支内执行。
- 原推导 UT 和其他产品的数据类型说明表保留原内容；新增接口说明明确标注 Ascend 950。

## 需要人工审核的共用代码

以下文件被多个产品共享，必须重点审核产品分流。静态对照只证明原函数及 false 分支保持原源码逻辑，不能替代其他产品上板结果。

| 共用文件 | 人工审核重点 |
|---|---|
| `op_host/op_api/aclnn_add_rms_norm_dynamic_quant.cpp` | 新增检查是否完全受 IsRegbase 条件保护；原检查顺序及错误返回是否保留 |
| `op_host/add_rms_norm_dynamic_quant_infershape.cpp` | 非 regbase 分支是否调用原函数；原辅助函数是否保持不变 |
| `../add_rms_norm_dynamic_quant_v2/op_host/add_rms_norm_dynamic_quant_v2_infershape.cpp` | 原 optional shape 检查和推导顺序是否保留在原函数中；新增函数是否仅用于 950 |
| `op_host/add_rms_norm_dynamic_quant_infershape_common.h` | GE 编译目标查询的适用阶段；查询失败是否回退原路径；是否错误依赖当前物理设备 |

## 验证边界

本轮使用任务内双 CANN、任务内 TTK 和 MyTestCase 保存输入验证 Ascend950PR_9579；构建最多 8 jobs，实际 TTK 测试显式 `--pc=1`。单独记录最终包、源码身份、逐批结果、实际加载库及输入哈希。完整本轮执行结果随 PR 描述更新。

不将 950 通过结果表述为其他产品上板通过。共用入口仍需人工审核；本轮不修改 TTK，不运行其他产品 kernel，不再次 rebase。
