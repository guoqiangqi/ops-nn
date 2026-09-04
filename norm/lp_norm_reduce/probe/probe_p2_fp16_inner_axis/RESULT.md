# probe_p2_fp16_inner_axis 穿刺结果（迭代一 · 穿刺2）

**状态**: ✅通过

## 任务信息

| 项 | 内容 |
| --- | --- |
| Task Name | probe_p2_fp16_inner_axis |
| TilingKey | P2（TemplateNum=2，Σx²） |
| Dtype | float16（升 fp32 累加，cast 回 fp16/RINT） |
| Memory Strategy | double_buffer（atvoss ReduceSch 内建乒乓双缓冲，UB 由框架统一规划） |
| 验证目标 | P2 × fp16 × 非全轴路径——axes=[-1] 内层轴 + 负轴归一（[2,3] → [2]） |
| 运行环境 | NPU（Ascend950PR 真机，NPU 0，/dev/davinci6，CANN cann-9.2.0） |

## 验证摘要

| 验证项 | 结果 | 详情 |
| --- | --- | --- |
| 编译 | ✅ 通过 | `--aicore-only` 编译 kernel（atvoss ReduceSch 框架完整实例化）+ CXX host，无错误 |
| NPU 运行 | ✅ 通过 | 3 case 全部在真机执行完成，无 AIC error / 超时 / 挂死 |
| 精度比对 | ✅ 通过 | FP16 atol/rtol 1e-3：3 case matched_ratio=1.0，**max_abs_err=0（bitwise 精确）** |
| 负轴归一 | ✅ 通过 | axes=[-1]（归一 -1+rank=1）与 axes=[1] 输出 **bitwise 一致** |
| 输出 shape | ✅ 通过 | [2,3]×axes=[-1] → 输出 [2]；[4,100]×axes=[-1] → 输出 [4]（keepdim=false 归约维删除） |
| 确定性 | ✅ 通过 | 同 tiling 两次运行输出 md5 一致（bitwise reproducible） |

## 关键指标

- 编译产物：`lp_norm_reduce_probe`（host 可执行）+ `lp_norm_reduce_probe_kernel.aicore.o`（device binary，23608 B）
- 精度：case_axis_neg / case_axis_pos / case_r100 全部 **max_abs_err = 0.0**（严于容差要求 1e-3；fp16→fp32 平方累加→RINT cast 与 numpy golden 逐位一致）
- 精度路径覆盖：
  - fp16 输入非 32B 对齐尾块（R=3，CeilAlign(3,16)=16，DataCopyPad padding 单位元 0）
  - 较大 R 尾块（R=100，CeilAlign(100,16)=112，尾块 padding）
  - fp32 域二分累加（bisectionPos=1 单块路径 + DoCaching cache 层 0 写入/读出）
  - 混合 dtype 输出跳搬（fp32 resBuf → fp16 CopyOut，minDtypeBlockAlign）

## 测试用例

| Case | 输入 | axes（raw → 归一） | 期望输出 | 实测输出 | 结果 |
| --- | --- | --- | --- | --- | --- |
| case_axis_neg | [2,3] fp16（固定 seed 随机） | [-1] → [1] | [2] fp16（golden numpy fp32 累加） | [10.2656, 0.474365] | ✅ bitwise 一致 |
| case_axis_pos | 同上（同一输入文件） | [1] → [1] | 与 case_axis_neg 相同 | [10.2656, 0.474365] | ✅ 与 case1 bitwise 一致 |
| case_r100 | [4,100] fp16 | [-1] → [1] | [4] fp16 | [239.125, 205.75, 240, 173.75] | ✅ bitwise 一致 |

## 实现方式（Design Contract 符合性）

按 DESIGN.md §8 Design Contract 逐条对照：

- **Programming Model**：atvoss `ReduceSch` 模板框架实例 `ReduceSch<true, false, AR_PATTERN=11, A1R0=10, 0, P2Dag<half,float,half>::OpDag>`，无手写 kernel 分支；仅 dav-3510；无 `TILING_KEY_IS`/`BEGIN_TILING_DATA_DEF`（直调显式模板参数）。
- **Compute Chain**：P2 DAG = V2 `LpNormV2P2Dag` 删除尾节点（Sqrt + Maxs）后的前缀子集：`CopyIn → Cast<float> → Mul(x,x) → ReduceSumOp → Cast<half, RINT> → CopyOut`；不开根、不夹 epsilon（tiling struct 无 recp/epsilon 字段）；无 `ChechReduceAxisIsOne` 捷径；负轴归一 + std::set 去重（host 侧模拟 tiling 层，V2 `GetAndCheckReduceAxis` 同款逻辑）。
- **API Constraints**：仅使用 DESIGN §3.7 验证记录内 API（`ReduceSch`/`Vec::CopyIn`/`Vec::Cast`/`Vec::Mul`/`Vec::ReduceSumOp`/`Vec::CopyOut`/`Bind`/`Elems`/`DAGSch`/`MemOptCfg`/`Placeholder`/`MAKE_CONST`）；`Vec::Maxs` 未使用；host 侧 `aclrt*` 为直调工程基建（非算子 API）。
- **Precision Strategy**：fp16 升 fp32 计算累加（Cast→Mul→ReduceSum 全 fp32 域），最终 cast 回 fp16（RINT）；输出 dtype 恒同输入；FP16 容差 (1e-3, 1e-3) 从严通过（max_abs_err=0）。
- **Memory Strategy**：Buffer 模型按框架（`ReduceSch::Init` 内建 `InitBuffer(preBufSize + postBufSize + resBufSize + CACHE_BUF_SIZE 16KB)`，P2@fp16 系数 6：6×2048 + 3×256 + 16384 = 29440 B ≤ 248 KB）；workspace 16 MB（normal 路径不写）。

## 关键发现（可复用到主线 A1-Main / 迭代二）

1. **AR pattern normal 全载 tiling 字段语义（白盒推导 + NPU 实测闭环）**——手工构造 `ReduceOpTilingData` 驱动 `ReduceSch` kernel 的最小字段集：
   - `shape/stride/dstStride`：输入 shape [A,R] / 连续 stride [R,1] / 输出 [A] stride [1,1]
   - `ubFactorA ≥ A`、`ubFactorR ≥ R`（全载）；`factorATotalCnt = factorACntPerCore = factorRCntPerCore = 1`
   - `basicBlock ≥ A × CeilAlign(R, 16) × 2B`（fp16 CopyIn 块）；`resultBlock ≥ max(A×4, A×2)`；`useNddma = 0`
   - 模板参数 `<isContiguous=true, batchInvariant=false, PatternID=11(AR), LoopARCount=10(A1R0), LoopInnerARCount=0>`
   - kernel 侧消费链（SetLoopRange → SetIterRRange → CalculateIterA → LinearComputeR → PreReduce/ReduceCompute/UpdateCache → PostReduce）与推导一致，UB 布局行距 = CeilAlign(R, 32B/sizeof(half))
2. **tiling 字段填充先例交叉验证**：lp_norm_v2 kernel UT（`tests/ut/op_kernel/test_lp_norm_v2_apt.cpp`）的 ICPU 手工 tiling 填充方式与本穿刺 NPU 实测一致，主线 tiling UT 可参考。
3. **直调工程编译模型**：atvoss 头以 `#ifndef __CCE_AICORE__` 在 host 环境重定义 `__aicore__/__global__/__gm__` 为空（供 op_host tiling cpp include DAG），与 ccec `<<<>>>` 混合编译模式**不兼容**（宏冲突 + host pass 无 `__NPU_ARCH__`）；标准算子工程不受影响（`--aicore-only` 由 build 脚本处理）。直调验证需两阶段：`--aicore-only` 编 kernel → host 经 `aclrtBinaryLoadFromData/aclrtBinaryGetFunction/aclrtLaunchKernelWithArgsArray` 加载启动。
4. **P2 精度结论**：fp16 内部升 fp32 累加 + RINT 输出 cast 与 numpy golden 逐位一致（无舍入差），实测容差远优于验收口径 1e-3，spec `numerical_stability.promote_to_fp32_accumulation` 设计成立。
5. **AR 尾轴归约路径正确性**：非全轴 reduce（R=尾轴）经框架 CopyIn（DataCopyPad 尾块 padding 单位元 0）→ ReduceSum<AR>（srcShape={A, CeilAlign(R,16)}，32B 对齐列）→ DoCaching（cache 层 0）→ CopyFromReduce → Cast(RINT) → CopyOut（A 轴 dstStride 寻址）全链路 NPU 验证通过；负轴归一等价性由 tiling 层归一逻辑保证（归一后 axes 相同 → tiling 相同 → 输出 bitwise 一致）。

## 遗留与边界（非本穿刺范围，主线承接）

- AR/ARA pattern 自动判定、合轴、全载/分载决策由框架 `DoReduceTiling`（libnnopbase.so）内建，主线 tiling 接 `Tiling4ReduceOp<Dag>` 真实路径（本穿刺手工构造 AR normal 全载 tiling 等价验证 kernel 侧消费逻辑）。
- 空 Tensor / 0 维 / group 两阶段 / R 分载（R > ubFactorR）/ bf16 / fp32 / 其余 6 个 p 分支：迭代二穿刺与主线覆盖。
- 空输入 ±inf tiling 期报错检查：主线 tiling 层实现（本穿刺输入非空、p=2）。

## 复现方式

```bash
bash /workspace/cannbot-debug/LpNormReduce/ops-nn/norm/lp_norm_reduce/probe/probe_p2_fp16_inner_axis/run.sh
# 或跳过编译：
bash .../run.sh --skip-build
```
