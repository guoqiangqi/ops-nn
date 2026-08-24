# Embedding SIMD/PCIe 改动自检文档

分支 `feat/embedding-simd-template-clean`，提交 `a9fb112f4`（feat: Embedding算子支持PCIe through，新增SIMD kernel模板）。

## 1. 确认的逻辑问题

### 1.1 CopyOut 行 stride 与 UB padding 不一致（精度 bug）

- 位置：`op_kernel/arch35/embedding_simd_two_dim.h::NoSplitColProcess`、`op_kernel/arch35/embedding_simd_no_contiguous.h::NoSplitColProcess`
- 现象：每行写入 UB 的地址为 `xLocal[j * colsAlign]`（colsAlign = innerSize*dtypeSize 按 32B 向上对齐），但 CopyOut 使用 `srcStride = 0`、`blockCount = rows`（见 `embedding_simd_base.h::CopyOut`）。
- 触发条件：`innerSize*dtypeSize` 非 32B 整数倍（如 fp16 + innerSize=26 时行字节 52B，colsAlign=64B），且 `onceMaxRows > 1`。
- 后果：第 2 行及之后的输出会把 UB 中的 padding 字节当作有效数据搬出，输出错位。
- 修复建议：CopyOut 增加 srcStride 参数，多行搬移时传 `colsAlign`（int8 元素单位）。

### 1.2 SplitColProcess 缺少 MTE3 完成同步（数据竞争）

- 位置：`embedding_simd_two_dim.h::SplitColProcess`、`embedding_simd_no_contiguous.h::SplitColProcess`
- 现象：SplitColProcess 在 `AllocTensor` 后直接发起 CopyIn(MTE2)，没有 `SetFlag/WaitFlag(MTE3_V)` 等待（NoSplitColProcess 有该等待，SplitColProcess 仅 invalid 分支有）。
- 后果：VECIN/VECOUT 双缓冲复用同一块 UB 时，上一轮 CopyOut 的 MTE3 仍在读，下一轮 MTE2 写入同一 buffer，产生读-写竞争，结果可能出错。
- 修复建议：在 SplitColProcess 每次 `AllocTensor` 之后、发起 MTE2 拷贝之前，补 `SetFlag(MTE3_V)/WaitFlag(MTE3_V)`，与 NoSplitColProcess 保持一致。

### 1.3 PCIe 走 SIMD 缺少 2D 形状门禁（batch/outer>1 可能算错）

- 位置：`op_host/arch35/embedding_tiling_simt.cpp::DoOpTiling`
- 现象：`IsPcieThrough()` 为真时直接 `DoOpTilingForSimd()`，而 `IsSimdTwoDim()`（batchSize==1 && outerSize==1）定义后从未被调用（死代码）。
- 后果：batch/outer > 1 时，`gatherSize_ = indicesSize / batchSize_`，kernel 只按单 batch 行数分 core 并只写对应行数的 y，输出数量与位置均错误。
- 修复建议：`DoOpTilingForSimd` 开头用 `IsSimdTwoDim()` 校验，不满足时返回 GRAPH_FAILED（或补齐 batch 处理逻辑）。

### 1.4 空 gatherSize 除零 trap

- 位置：`embedding_simd_two_dim.h::Process`（loopSize = CeilDiv(innerSize_, maxElement=0)）；no_contiguous 版在 innerSize==0 时 `onceMaxRows` 同样除零。
- 现象：`SimdTwoDimTiling` 对 gatherSize==0 置 `maxElement=0`，kernel 中 `colsAlign > 0` 恒走 SplitColProcess → `CeilDiv(innerSize_, 0)` 除零。
- 后果：空 indices 场景（GEIR 图模式可达）设备侧除零 trap。
- 修复建议：`Process()` 开头增加 `if (tilingData_->gatherSize == 0) return;`。

## 2. 风险点（行为变化，需确认是否符合预期）

### 2.1 aclnn 门禁被删

- 位置：`op_api/aclnn_embedding.cpp:277`
- 变更：`IsUseNoContiguous(weight, indices, out)` → `!IsContiguous(weight) || !IsContiguous(indices)`。旧函数包含的约束（IsRegbase、x dtype 白名单、weight/indices 双 2D、indices stride 非 0、大小启发式、out 连续）全部失效，且旧函数成为死代码留在文件中。
- 风险场景（原走 Contiguous+GatherV2，现在进 Embedding tiling/kernel 可能报错或算错）：
  - 910B/非 Regbase 平台的非连续输入；
  - 1D/3D 权重（tiling IsCapable 仅支持 2D，IsSimtTwoDim 不满足会 GRAPH_FAILED）；
  - INT8/BOOL 等不在 EMBEDDING_AICORE_DTYPE_SUPPORT_LIST 的 dtype；
  - complex128（16B）非连续非 PCIe 场景，SIMT key 116/126 无对应 kernel 分支。
- 说明：去掉 out 连续检查无影响（结果统一 ViewCopy）。
- 建议：保留必要的门禁（平台、2D、dtype、stride），或明确这些限制已由 tiling 校验兜底。

### 2.2 UB→UB Copy 兼容性

- 位置：`embedding_simd_two_dim.h::NoSplitColProcess` 的 3 行去重命中分支，`Copy(xLocal[j*colsAlign], xLocal[backStep], len)`。
- 依赖 AscendC 的 LocalTensor→LocalTensor `Copy` 重载，需确认目标 devkit 版本支持（不支持则需改用跨 UB 拷贝 API）。

### 2.3 负索引语义

- 目前 out-of-range/负数 index 统一 Duplicate 0，未理会 `ATTR_NEG_INDEX_SUPPORT`。需确认 Embedding 算子对负索引的预期语义（报错 / 支持负索引 / 置零）。

## 3. 已验证无问题的点

- tiling key 设计：no-contiguous SIMD 用 150/151（按 indices dtype），two-dim SIMD 用 1000000299/1000000300，与 kernel 分派、TILING_DATA 注册一一对应；
- core 划分：blockFactor=0 时 usedCoreNum=tailBlockFactor（=gatherSize），GetYStartYEnd 首尾核行数自洽；
- 索引缓存窗口（GetIndex）单调递增假设在 NoSplit/Split 两条路径下均成立；
- CopyInNoContiguous 的 `srcStride=(xDim1Stride-1)*dtypeSize` 与 DataCopyExtParams 的 gap 语义一致（同仓 batch_norm_grad_common 可印证）；
- 每 buffer 计算：inQueue 双 buffer 总占用约 ubSize-8192，indexBuf 8KB，不超 UB；
- MargeAxis 后 innerSize 与 improveDtypeSize 压缩后的字节偏移计算一致；
- 去重命中的 backOffset 为 int32 且不超过 UB 大小，无溢出；
- 空 gatherSize 时 no_contiguous 路径的 SetSimdTilingData 仍会填入 maxElement（>0），无 1.4 之外的除零。
