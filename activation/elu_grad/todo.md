# 任务：EluGrad 迁移为 AscendC 架构

## 目标
仅针对 `activation/elu_grad` 目录，检查并完成从旧 TBE 形态到 AscendC 主架构的迁移收口。

## 待办事项
- [x] 检查 `elu_grad` 当前目录结构与实现主链
- [x] 定位残留的 TBE/旧平台/非 AscendC 派发痕迹
- [x] 修正 `elu_grad` 目录内不一致实现
- [x] 在容器内验证 `elu_grad` 的最小构建
- [x] 更新结果并确认 `todo.md`

## 进度
5/5
