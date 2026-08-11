**状态**: ✅通过

# BNTrainingReduce 代码检视报告

## 检视概览

- 算子路径：`/home/ylj/cann/ops-nn-ylj/norm/bn_training_reduce`
- 代码侧别：混合（`op_graph/`、`op_host/` 按 Host/Tiling；`op_kernel/` 按 Kernel）
- 检视范围：`ascendc-topk.md` 的全部侧别匹配条款；`cpp-secure.md` 快速索引的全部侧别匹配安全红线
- SIMT：未发现 `__simt_vf__`、SIMT Thread API、SIMT 头文件或 SIMT 任务类型；仅有 `__simd_vf__`/RegBase 向量函数，因此不触发 SIMT 扩展红线
- 设计文档：检测到 `docs/aclnnBatchNormReduce.md`，但依角色约束，本次不扩展到设计一致性检视
- 检视日期：2026-08-10

## 实际检视文件

### Host

- `/home/ylj/cann/ops-nn-ylj/norm/bn_training_reduce/op_graph/bn_training_reduce_graph_infer.cpp`
- `/home/ylj/cann/ops-nn-ylj/norm/bn_training_reduce/op_graph/bn_training_reduce_proto.h`
- `/home/ylj/cann/ops-nn-ylj/norm/bn_training_reduce/op_host/bn_training_reduce_def.cpp`
- `/home/ylj/cann/ops-nn-ylj/norm/bn_training_reduce/op_host/bn_training_reduce_infershape.cpp`
- `/home/ylj/cann/ops-nn-ylj/norm/bn_training_reduce/op_host/arch35/bn_training_reduce_tiling_arch35.cpp`
- `/home/ylj/cann/ops-nn-ylj/norm/bn_training_reduce/op_host/arch35/bn_training_reduce_tiling_arch35.h`
- `/home/ylj/cann/ops-nn-ylj/norm/bn_training_reduce/op_host/arch35/bn_training_reduce_tiling_public.cpp`
- `/home/ylj/cann/ops-nn-ylj/norm/bn_training_reduce/op_host/arch35/bn_training_reduce_tiling_public.h`

### Kernel

- `/home/ylj/cann/ops-nn-ylj/norm/bn_training_reduce/op_kernel/bn_training_reduce.cpp`
- `/home/ylj/cann/ops-nn-ylj/norm/bn_training_reduce/op_kernel/arch35/bn_training_reduce.h`
- `/home/ylj/cann/ops-nn-ylj/norm/bn_training_reduce/op_kernel/arch35/bn_training_reduce_empty.h`
- `/home/ylj/cann/ops-nn-ylj/norm/bn_training_reduce/op_kernel/arch35/bn_training_reduce_kernel.h`
- `/home/ylj/cann/ops-nn-ylj/norm/bn_training_reduce/op_kernel/arch35/bn_training_reduce_struct.h`
- `/home/ylj/cann/ops-nn-ylj/norm/bn_training_reduce/op_kernel/arch35/bn_training_reduce_tiling_data.h`
- `/home/ylj/cann/ops-nn-ylj/norm/bn_training_reduce/op_kernel/arch35/bn_training_reduce_tiling_struct.h`

> `bn_training_reduce_infershape.cpp` 与 `bn_training_reduce_kernel.h` 当前仅含 `#if 0` 参考样例；文件已检查，但禁用样例不作为成品活跃逻辑判定。

## 适用规则

- TOPK（13 条）：`TOPK-1`、`TOPK-2`、`TOPK-3`、`TOPK-4`、`TOPK-5`、`TOPK-6`、`TOPK-7`、`TOPK-8`、`TOPK-9`、`TOPK-10`、`TOPK-11`、`TOPK-12`、`TOPK-13`
- C++ 安全红线 All（16 条）：`SEC-1.1`、`SEC-1.2`、`SEC-1.3`、`SEC-2.1`、`SEC-2.2`、`SEC-2.3`、`SEC-3.1`、`SEC-3.3`、`SEC-3.4`、`SEC-3.5`、`SEC-4.1`、`SEC-4.2`、`SEC-9.1`、`SEC-10.3`、`SEC-10.4`、`SEC-10.5`
- C++ 安全红线 Tiling（15 条）：`SEC-3.2`、`SEC-3.6`、`SEC-5.1`、`SEC-5.2`、`SEC-5.3`、`SEC-5.4`、`SEC-8.1`、`SEC-8.2`、`SEC-8.3`、`SEC-10.1`、`SEC-10.2`、`SEC-11.1`、`SEC-11.2`、`SEC-11.3`、`SEC-11.4`

注：`cpp-secure.md` 快速索引的 All 小节标题写“17 条”，实际表格为 16 条；本报告按实际表格逐条检视，共 31 条 C++ 安全规则。

## 检视统计

| 状态 | 条例数 | 占比 |
|------|------:|-----:|
| PASS | 44 | 100% |
| FAIL（发现问题） | 0 | 0% |
| SUSPICIOUS（需关注） | 0 | 0% |

## 发现问题（HIGH 置信度）

无。

## 需关注（MED 置信度）/疑似（LOW 置信度）

无。

## 关键校验结论

- Host 对输入/输出指针、rank、NCHW format、dtype、输出 shape/dtype、负维与空维均有分层校验；空 Tensor 在进入 Normal 路径的除法和切分前已分流。
- `coreNum`、UB、block/cache-line/vector size 在作为除数或切分边界前均由 `ValidateInputs` 保证为正；设计过程除数均可追溯到非零守卫。
- Shape 连乘、对齐、workspace 计算均使用 `int64_t`/`size_t` 并通过 `TryMulNonNegative`、`TryAddNonNegative` 或边界条件防溢出。
- Kernel 的 GM 偏移与循环边界使用 `int64_t`；`GetBlockIdx()` 在普通、Group 和 Empty 路径均受 `usedCoreNum` 保护。
- UB/GM 搬运长度、Reg repeat 次数和 `DataCopyExtParams` 窄字段均受 Host 的 UB、cache、核数及切分上界约束，未发现可触发的截断或越界路径。
- `AllocTensor`/`FreeTensor`、`EnQue`/`DeQue`、`SetFlag`/`WaitFlag` 均配对；Group 两阶段及两个输出之间有 `SyncAll`，未发现数据竞争。
- 未使用 atomic、动态资源申请、危险 C 字符串/内存函数、`thread_local` 或属性 CompileInfo 传递。

## 通过条例

上述 44 条适用规则全部 PASS。
