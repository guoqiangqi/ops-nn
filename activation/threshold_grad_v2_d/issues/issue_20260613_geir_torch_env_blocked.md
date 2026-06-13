# issue: geir/torch 双通路环境级阻塞（非算子缺陷）

- 日期: 2026-06-13
- 算子: ops-nn/activation/threshold_grad_v2_d (ThresholdGradV2D)
- 平台: ascend950 / Ascend950PR_9579, CANN /workspace/Ascend0606
- 状态: 已知环境限制，用户确认接受并进入终检

## geir 通路
工程生成/编译/GEInit/Session/AddGraph 均 PASS，RunGraph FAIL。
根因：CANN 内置 libopsproto.so 残留旧版 ThresholdGradV2D V1 infershape
(InferShapeAndTypeTwoInOneOutBroadcast, 输出名 backprops)，与迁移算子规范 IR
(gradOutput/self/out) 命名冲突 → CallInferFuncV1 invalid OpDesc / IR 兼容失败。
非迁移算子缺陷，测试工程内不可解。需去内置旧 proto 的环境复跑。

## torch 通路
golden 自测 PASS；NPU 执行 FAIL：torch_npu 报 Unsupported soc version: Ascend950PR 9579，
当前 torch_npu 不识别 950PR 设备，板上不可达。非算子问题。

## 等价验证
aclnn 通路已由 TTK 137 用例(双千双万, thr=0/57 + thr≠0/72 全过) + run_example thr≠0 充分验证。
geir/torch 仅环境受限。

## config.ini 回滚
geir 调试在 toolkit opp/vendors/config.ini 加入的优先项已回滚（备份 logs/config.ini.bak）。
