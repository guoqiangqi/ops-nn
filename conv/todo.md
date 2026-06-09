# 任务：conv2d_v2 Scalar 优化

## 目标
深入分析 tilingkey_501 场景的 scalar bound 原因，穷尽 scalar 优化手段，给出详细方案。

## 待办事项
- [x] 1. 阅读参考文档（tilingkey_501.md, scalar_optimize_501.md）和 smallcasedemo
- [x] 2. 深入分析 conv2d_v2 kernel 核心循环代码，理解 scalar bound 根因
- [x] 3. 设计详细的 scalar 优化方案
- [x] 4. 创建 golden_demo + optimize_demo
- [x] 5. 编译运行并采集性能数据
- [x] 6. 输出 scalar 优化方案文档（scalar_optimize_final.md）
- [x] 7. 输出性能对比文档（perf_comparison.md）
- [x] 8. 对照 9 条编码原则，补充 uint64 变量排查

## 输出文件
- `scalar_optimize_final.md` — 完整优化方案（含 9 条原则对照 + uint64 排查）
- `perf_comparison.md` — 性能对比数据

## 进度
8/8 ✅ 完成
