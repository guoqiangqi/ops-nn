# 模板穿刺结果 — probe_ar_split_d（迭代 1 / 穿刺 2）

**状态**: ✅ 成功

| 项 | 内容 |
|---|---|
| 任务名 | probe_ar_split_d |
| TilingKey | AR_SPLIT_D（参考编码 7010） |
| Dtype | float16 |
| 算子 | l2_normalize（迭代 1） |
| **运行环境** | **cannsim 仿真**（camodel 直接执行，Ascend950PR_9599 仿真器）—— 实机 Ascend950PR_9579 当前 NPU Alarm（8C4BA00C），真实 NPU 运行不可用，按任务说明采用仿真验证 |
| 工程位置 | `ops-nn/norm/l2_normalize/probe/probe_ar_split_d/` |
| 复现命令 | `bash run.sh`（编译 -j16 → 生成数据 → cannsim 仿真 → FP64 golden 比对） |

## 验证摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| 编译 | ✅ 通过 | Kernel 直调工程，`--npu-arch=dav-3510`（ascend950），`make -j16`，产物 `build/l2n_split_d` |
| 主 case 精度 `[8,65536]` axis=[1] fp16 | ✅ 通过 | matched_ratio=1.00000000（≥0.99）、max_abs_error=7.63e-06（≤0.1）、mean_abs_error=3.44e-10；FP64 golden（canndev 公式：先 max 后 sqrt）、rtol=atol=0.001953125 |
| 尾 chunk 非对齐 case `[3,65537]` | ✅ 通过 | lastChunkSize=13697（非 64 对齐，尾 repeat 仅 1 有效 lane 的滑动掩码路径）+ 行数 3 < 核数（尾核路径）；matched_ratio=1.0、max_abs_error=0 |
| 公式顺序红线（eps=1e6） | ✅ 通过 | max 路径激活：output/x 比值 = 1/1000 = 1/sqrt(max(sq,1e6))；若误用 grad 顺序（先 sqrt 后 max）比值将为 1e-6 → 数值可观测证明 **先 Maxs(sq,eps) 后 Sqrt** |
| 全零输入（eps=1e-4） | ✅ 通过 | 输出全零（0/sqrt(max(0,eps)) = 0），eps 下限激活路径 / 零分母保护正确（spec extreme_inputs case 1） |
| 路由正确性 | ✅ 通过 | 全载阈值 17280（按运行时 UB 动态推导），R=65536 > 17280 → AR_SPLIT_D 两遍扫描路由成立 |
| UB 预算 | ✅ 成立 | 全部命名 buffer 计入：`(2·es+2·es+4)·chunkCols + tmpBufSize + 32 + 32 = 211520 + 8192(reserved) = 219712 ≤ ubSize=221184` |

## 运行时平台数据（动态获取，无硬编码）

```
[platform] vectorCoreNum=56/64（仿真器两次运行核数不同，均正常运行）, ubSize=221184 bytes (216.0 KB)  <- runtime queried, no hardcode
[route] AR_FULLLOAD fullloadThreshold=17280 (fp16, derived from UB budget)
[tiling] chunkCols=17280 (2VL-aligned, UB-derived), numChunks=4, lastChunkSize=13696/13697, tmpBufSize=4096
[tiling] rows=8, usedCoreNum=8, blockFactor=1（case2: rows=3, usedCoreNum=3）
```

- 核数与 UB 均经 `aclrtGetDeviceInfo(ACL_DEV_ATTR_VECTOR_CORE_NUM / ACL_DEV_ATTR_UBUF_PER_VECTOR_CORE)` 运行时查询；两次仿真核数不同（56→64）均正确适配，恰好验证"禁止硬编码"设计的必要性。
- 仿真器 UB=216KB（非 DESIGN 数值演算的 248KB 典型值）——chunkCols=17280 与全载阈值=17280 均按实际查询值动态推导，公式无需修改即收敛，验证了预算公式的平台无关性。

## 实现结构（与 DESIGN §3.5(3) 对照）

```
Pass1（每行）: chunk 循环 {
    CopyIn chunk（DataCopyPad，blockLen=有效字节，rightPadding=true 补零）
    VF: LoadAndCast(fp16→fp32 寄存器升精度) → Mul → store sq chunk 到 sqBuf（fp32 物化，Duplicate 预清零）
    Level 2 ReduceSum<float>(chunkResult, sqChunk, tmpBuf, count=有效长度)   ← ar-colsplit §4.2 处方
    V_S 同步 → GetValue(0) → rowAcc += value   ← 每行 1 个 fp32 标量累加器（grad dx_split_d.h:115-127 先例）
}  行末: rowAcc SetValue → tmpSumBuf[0] + S_V 同步
Pass2（每行）: chunk 循环 {
    CopyIn chunk（重读 x，两遍扫描）
    VF: DIST_BRC_B32 广播 rowAcc → Maxs(.,eps) → Sqrt（红线：先 Maxs 后 Sqrt）→ Div(x) → CAST_RINT 收缩 → store
    CopyOut y chunk（blockLen=有效字节）
}
```

- **跨 chunk partial 累加正确性**：主 case 4 个 chunk（17280×3 + 13696），行累加器次序固定（chunkIdx 升序标量累加），determinism（`stable_in_axis`）成立；case2 尾 chunk 13697 非对齐亦通过。
- **Memory Strategy 落地**：`inQueueX`/`outQueueY` DB=2 双缓冲（`InitBuffer(que, 2, chunkCols×es)`，Pass1/Pass2 复用同一队列）；行累加器为标量寄存器不占 UB；`tmpSumBuf` 逐行 1 个 fp32（32B 对齐分配）；workspace=0。

## 关键发现与偏差记录

1. **【结构等价偏离，需迭代二整合时知悉】** DESIGN §3.5(3) 原文为"行末 VF Maxs→Sqrt 后**写回 tmpSumBuf[row] 槽位**，Pass2 广播读取分母"；本实现采用数学等价结构：Pass1 行末仅 SetValue(rowAcc) + S_V 同步，Pass2 每个 chunk 的 `__VEC_SCOPE__` 内 `DIST_BRC_B32 广播 rowAcc → Maxs → Sqrt → denReg` 现算（同族 grad `LatterProcess` 已上板结构）。公式顺序红线（先 Maxs 后 Sqrt）严格保持，且经 eps=1e6 case 数值证明。动机：避免 VF 单元素写回槽位的非对齐 store 风险，复用已验证先例。若主线整合要求严格按 DESIGN 原文（Pass1 末尾写回槽位），可改回，公式与精度不受影响。
2. **【API 行为确认】** 3510 Level 2 `ReduceSum<T>(dst, src, sharedTmpBuffer, count)` 为 counter-mode（`DispatchReduceSumCounterMode`，count ≤ VL×4 直接归约 / 更大走 workLocal 两~三阶段），`count` 用有效长度即可、无行对齐要求；`sharedTmpBuffer` 需求 = `ceil(count/VL)` 个 fp32（与本工程 `ComputeReduceBufSize` 公式一致，可行域内恒为 4096B 下限）——与 DESIGN §3.6/§3.9 论断一致。
3. **【掩码语义确认】** `UpdateMask<float>(sreg)` 为 POST_UPDATE 滑动掩码（引用参数自动递减 VL），循环内每 repeat 传入"剩余 count"即可正确处理尾 repeat 不足 VL 的场景（case2 尾 chunk 13697 = 214×64+1 验证通过）。
4. **【仿真环境差异】** 仿真器核数（56/64）与 UB（216KB）与 950PR 实机典型值（28 AIV / 248KB）不同；tiling 全动态推导下无需任何代码修改即适配，正式工程在实机上的表现待 NPU Alarm 恢复后回归确认。
5. **【编译注意】** Kernel 直调工程中 `KERNEL_TASK_TYPE_DEFAULT` 依赖构建系统生成的 `kernel_tiling/kernel_tiling.h`（直调工程不可用），已按 add_custom 直调模板先例省略；tiling 以 `__gm__` 指针直传 kernel 类成员（直调标准形态）。

## 结论

AR_SPLIT_D 两遍扫描设计（double_buffer + 每行 1 个 fp32 行累加器 + Level 2 ReduceSum chunk 求和 + GetValue 标量累加 + DIST_BRC_B32 分母广播）在 ascend950/dav-3510 目标上**编译通过、cannsim 仿真精度全通过**（4 个 case：主场景 / 尾 chunk 非对齐 / 公式顺序红线 / 全零输入），设计假设成立，**可复用到主线**（迭代二整合时参考上方偏差记录 1）。

---
*生成时间：2026-09-02；生成者：CANNBot（ascendc-ops-developer）*
