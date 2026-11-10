# ChunkFlashKDA

对已经完成预处理的 Q、K、V、gate 前缀和 beta 执行分块 KDA，返回输出和最终递推状态。
Q/K 已经过 L2Norm，Q 已乘 scale；beta 已经过 sigmoid。gate 是每条序列内按 `chunk_size` 独立计算的 FP32 前缀和，支持 32、64，默认 32。
算子不重复执行这些预处理。

## 函数原型

```python
chunk_flash_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_cumsum: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    layout_qkv: str,
    metadata: torch.Tensor,
    *,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]
```

| 参数 | 类型与布局 |
|:---|:---|
| q、k | BF16，BNSD `[B,Nq,S,128]`、BSND `[B,S,Nq,128]` 或 TND `[T,Nq,128]` |
| v | BF16，对应布局的值头 Nv；Nv 必须是 Nq 的整数倍 |
| g_cumsum | FP32，形状与 v 相同；局部前缀周期为 `chunk_size` |
| beta | FP32，形状为 v 去掉最后一维，保存 sigmoid 的结果 |
| chunk_size | gate 前缀长度，支持 32、64，默认 32；与 Prolog 和 metadata 一致 |
| initial_state | FP32 `[B,Nv,Dv,Dk]`，Dk=Dv=128，不修改输入 |
| layout_qkv | `BNSD`、`BSND` 或 `TND` |
| metadata | 同一设备上的连续 int32 调度张量 |

输入张量必须连续并位于同一设备。gate 的逐 token 增量应在 `[-5,0]`，与 Prolog 的 gate 激活范围一致。
输出采用 v 的布局和 BF16 类型，末态采用初态的形状和 FP32 类型。

```python
from samples.chunk_flash_kda.chunk_flash_kda import chunk_flash_kda
from samples.chunk_flash_kda.chunk_flash_kda_metadata import chunk_flash_kda_metadata

metadata = chunk_flash_kda_metadata(q, v, initial_state, "BSND", chunk_size=32)
out, final_state = chunk_flash_kda(
    q, k, v, g_cumsum, beta, initial_state, "BSND", metadata, chunk_size=32,
)
```

TND 必须传入设备端 int32 `cu_seqlens [B+1]`；BNSD/BSND 可用它描述各序列的有效长度。
偏移必须从 0 开始，长度必须为正；TND 最后一个偏移须等于 T。
每条序列都从自身第一个 token 重新划分 `chunk_size`-token gate 前缀，不能按 packed 存储的全局位置划分。
metadata 由 AICPU 异步生成，消费端检查状态后执行；正常路径没有 host 回读或额外流同步。
跨流使用时，调用者须建立生产到消费的依赖。

## 实现

沿用 FlashKDADev 的 C32 求解块，两个相邻 C32 块成对调度，每个 AIV 处理其中一个块的完整 head 维。
分别保留两个 32×32 对角逆及 W/U 计算，再执行两块之间的修正和 FP32 状态累加。
根据输入的 C32/C64 前缀坐标取得边界，不重复计算 gate cumsum；块内 QK 和跨块状态输出均直接使用已缩放的 Q。
读取下一任务的 gate/Q/K 与上一任务的三角处理、beta 加权操作交错，gate 与 beta 都按任务奇偶使用独立缓冲。
阶段间的工作区按有限 chunk 组复用，核数来自运行设备，不固定为 32 核。

## 验证

接口版的 21 项 NPU 用例验证 C32/C64 前缀和预缩放 Q。
NPU 测试使用独立 FP32 逐 token 递推参考，阈值为 `atol=rtol=5e-3`，覆盖 32/64 边界、尾块、三种布局、GQA、不同衰减强度及较小核配额。
