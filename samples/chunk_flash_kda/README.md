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
metadata 需由本目录的配套接口生成；接口会记录前缀周期，不能复用旧版本的调度张量。

## 实现

文件与模板组织对应 FlashKDADev：

| 文件 | 职责 |
|:---|:---|
| `chunk_flash_kda.py` | 公共接口、工作区、AOT 编译及图模式注册 |
| `chunk_flash_kda_metadata.py` | AICPU 调度与模板选择 |
| `chunk_flash_kda_staged.py` | staged 计算与公共资源 |
| `chunk_flash_kda_persistent.py` | persistent 递推，片内保留状态 |
| `chunk_flash_kda_warped.py` | warped 生产与消费流水 |

metadata 默认选择 staged、persistent 或 warped，也支持通过 `template` 指定模板。
沿用 Dev 的矩阵数据类型、累加顺序、分核、预取和双缓冲，两个相邻 C32 求解块按 64-token 块成对调度。
根据输入的 C32/C64 前缀周期取得边界，不重复执行 Q/K 归一化、Q 缩放、gate 激活与前缀累加或 beta sigmoid。
删除归一化系数为 1 的运算、重复 Q 转换和 gate 缓冲的重复覆盖；必要的当前块缓存仍按原生命周期保留。
工作区按有限 chunk 组复用，核数来自当前设备与流配额，不固定为 32 核。

## 验证

这是直接删减迁移的基线版本，尚未完成后续流水优化。
原有 NPU 测试和独立 FP32 逐 token 参考保持不变，阈值为 `atol=rtol=5e-3`。
本次以未修改的原始 FlashKDA 为精度基线，沿用 Dev 的中间矩阵精度，不额外引入 FP32 增精度或误差补偿路径。
原有独立参考测试为 17 项通过、4 项零／弱衰减末态超差；补充同源对照中，原始 FlashKDA 在同类 shape 也出现末态超差，输出均通过。
这些差异保留记录，不作为本次删减迁移的阻断项；golden 与测试门限保持不变。
