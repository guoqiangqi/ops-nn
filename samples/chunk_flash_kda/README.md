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
两个相邻 C32 求解块按 64-token 块成对调度；根据输入的 C32/C64 前缀周期取得边界，不重复执行 Q/K 归一化、Q 缩放、gate 激活与前缀累加或 beta sigmoid。
staged 按组生成中间量并递推；persistent 在片内保留 FP32 状态；warped 将生产与消费按有限工作区组织成流水。
操作数按最后一次使用安排缓冲复用和预取，发布粒度综合考虑流水首尾成本及生产、消费节拍。
工作区按有限 chunk 组复用，核数来自当前设备与流配额。

## 性能

Nq=Nv=12，Dk=Dv=128，32 AIC / 64 AIV。T 是整次调用的 token 总数，S=T/B 是每条序列的长度。
表中耗时为完整计算 kernel 的 Task Duration 均值，单位 μs；每项 32 个有效样本，四组交错采样。
每次校验、预热和计时下发前均完成 1 GiB L2 驱逐与同步，驱逐不计时；metadata、编译及 Host 开销不包含在内。

| 布局 | B | 总 T | S | 自动 | staged | persistent | warped | 自动 aic_mac_ratio |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| TND | 1 | 8192 | 8192 | 331.712 | 355.727 | 401.577 | 332.244 | 35.52% |
| BSND | 1 | 8192 | 8192 | 331.877 | 355.929 | 381.882 | 331.467 | 35.49% |
| TND | 4 | 8192 | 2048 | 234.972 | 338.383 | 234.443 | — | 35.38% |
| BSND | 4 | 8192 | 2048 | 234.809 | 338.531 | 234.036 | 340.903 | 35.41% |
| TND | 1 | 16384 | 16384 | 589.413 | 636.187 | 775.113 | 589.322 | 39.11% |
| BSND | 1 | 16384 | 16384 | 589.922 | 636.763 | 780.339 | 589.794 | 39.10% |
| TND | 8 | 16384 | 2048 | 347.194 | 552.749 | 347.178 | — | 38.61% |
| BSND | 8 | 16384 | 2048 | 347.580 | 553.553 | 347.460 | 608.151 | 38.52% |

三列模板耗时来自显式指定模板。`—` 表示该布局和 metadata 条件下请求 warped 会回退到 staged，未将回退耗时当作 warped 结果。
BSND 的等长序列省略 cu_seqlens；TND 使用 packed offsets。
`aic_mac_ratio` 为 profiler 的实测指标。

## 验证

原有 NPU 测试和独立 FP32 逐 token 参考保持不变，阈值为 `atol=rtol=5e-3`。
沿用 Dev 的中间矩阵精度，以未修改的原始 FlashKDA 为精度基线。
原有独立参考测试为 17 项通过、4 项零／弱衰减末态超差；补充同源对照中，原始 FlashKDA 在同类 shape 也出现末态超差，输出均通过。
这些差异保留记录；golden 与测试门限保持不变。
