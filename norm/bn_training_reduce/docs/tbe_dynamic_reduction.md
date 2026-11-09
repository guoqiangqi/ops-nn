# Ascend 950 动态 tuple-reduce 移植

本实现以 canndev `9e76f2ddf7` 的动态、未知 shape tuple-reduce 为参考：

- `ops/built-in/tbe/impl/dynamic/bn_training_reduce.py`
- `ops/built-in/op_tiling/tuple_reduce.{cc,h}`
- `auto_schedule/python/tbe/dsl/classifier/tuple_reduce_classifier.py`
- `auto_schedule/python/tbe/dsl/unify_schedule/vector/tuple_reduce/`

## 分块口径

NHWC 合轴为 `[NHW, C]`，NCHW/NCDHW 合轴为 `[N, C, spatial]`；保留值为 1 的轴，
与未知 shape 的动态分类一致。静态 shape 特化（包括静态 5HD）不属于本移植的参考范围。

Host 沿用 TBE NormalCut、ReduceCut、HybridCut 的候选搜索、整数评分和相等评分优先级。
UB 容量取目标平台值，按 TBE 的动态 buffer 估算预留 2048 字节。
核数取 `GetCoreNumAic()`：TBE 运行时的 `soc_info.core_num` 来自平台 `GetCoreNum()`，
会覆盖编译信息中的 VectorCore 数。在 Ascend950DT_9592 上对应 36，而非 72。

## 核内运算顺序

输入先转 FP32，再以独立乘法计算平方。sum 不再预缩放和还原。

- RA：每个通道按 R 顺序累加，累加器跨 UB tile 保持，不再合并独立 tile 的部分和。
- RAR：完整的 64 元素片段按外层 R、内层片段顺序逐 lane 累加，再执行横向规约；
  不足 64 的尾部另行累加和横向规约，随后加入输出。
- HybridCut：先按 UB tile 顺序折叠相同位置，再按上述规则规约 UB 内剩余的 R 轴。

不同通道独立计算；数据搬运可拆分，不改变同一输出的加法依赖顺序。

## 核间合并及验证边界

非确定性模式保持 FP32 原子加。TBE 与 ASC 的核到达顺序可能不同，因此即使每核部分和逐位一致，
最终结果也不保证逐位一致。确定性模式先写 workspace，再按 block index 递增合并；
这一合并顺序用于保持 ASC 的确定性接口，不代表 TBE 原子加的实际到达顺序。

Host UT 保存了 CANN 9.3.0、Ascend950DT_9592、253952 字节 UB 的 42 组独立参考分块，
覆盖 FP32、FP16、BF16。设备对齐需分别检查无原子路径的输出和原子路径的每核部分和。
TBE 对齐检查不能代替 FP64 精度统计或 cross-check L0 的验收，也不保证性能与原 ASC 相同。
