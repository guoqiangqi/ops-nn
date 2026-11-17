# ChunkFlashKDA

对已经完成预处理的 Q、K、V、gate 前缀和 beta 执行分块 KDA，返回输出和最终递推状态。
Q/K 已经过 L2Norm，beta 已经过 sigmoid。ChunkFlashKDA 在现有 Q 向量计算中应用 scale。gate 是每条序列内按 `chunk_size` 独立计算的 FP32 前缀和，支持 32、64，默认 32。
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
    scale: float,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]
```

| 参数 | 类型与布局 |
|:---|:---|
| q、k | BF16，BNSD `[B,Nq,S,128]`、BSND `[B,S,Nq,128]` 或 TND `[T,Nq,128]` |
| v | BF16，对应布局的值头 Nv；Nv 必须是 Nq 的整数倍 |
| g_cumsum | FP32，形状与 v 相同；局部前缀周期为 `chunk_size` |
| beta | FP32，形状为 v 去掉最后一维，保存 sigmoid 的结果 |
| scale | 必填的 Q 缩放系数，例如 `128 ** -0.5`；如果 Q 已缩放，传入 `1.0`。 |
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
staged 和 warped 的局部 score、求逆、W/U 和状态更新以 32 token 为单位。
persistent 将相邻两个 C32 合成一个递推步，计算组内跨块 score 并更新一次状态。尾块按有效长度处理。
gate 前缀支持 32、64，按所选模板换算为计算所需的局部前缀。
求逆保留 16×16 对角块及块间组合，不执行整块 32×32 FP16 Neumann 连乘。
C32 路径只初始化 32×32 单位矩阵，供相邻两个 C32 共用。

staged 按组生成中间量并递推，分组兼顾工作区和活跃状态链数量；persistent 在片内保留 FP32 状态，
分离 score、求逆和状态输出的缓冲所有权，让下一块局部计算尽早推进。
warped 将生产与消费按有限工作区组织成流水；消费核固定负责一条状态链时，可跨组保留状态。
固定消费核完成旧窗口输入的读取后即可归还 GM 窗口，片内状态与操作数继续由环形缓冲管理；最后一组保留完整收尾。
状态链驻留时，独立的 U 初始化和 W/Q 操作数预装排在状态反馈等待之前。
操作数按最后一次使用安排复用和预取。gate 与 V 使用流式读取策略，Q/K 保留共享查询头的缓存复用。
工作区按有限 chunk 组复用，核数来自当前设备与流配额。

## 性能

Nq=Nv=12，Dk=Dv=128，32 AIC / 64 AIV。T 是整次调用的 token 总数，S=T/B 是每条序列的长度。
表中耗时为完整计算 kernel 的 Task Duration 均值，单位 μs；每项 32 个有效样本，四组交错采样。
每次校验、预热和计时下发前均完成 1 GiB L2 驱逐与同步，驱逐不计时；metadata、编译及 Host 开销不包含在内。

| 布局 | B | 总 T | S | 原版 FlashKDA | 自动 | staged | persistent | warped | 自动 aic_mac_ratio |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BSND | 1 | 8192 | 8192 | 364.535 | 324.361 | 364.405 | 448.828 | 324.815 | 22.00% |
| TND | 1 | 8192 | 8192 | 365.222 | 324.354 | 363.469 | 441.218 | 325.091 | 21.98% |
| BSND | 4 | 8192 | 2048 | 252.755 | 236.236 | 330.423 | 235.749 | 312.226 | 36.52% |
| TND | 4 | 8192 | 2048 | 251.175 | 235.231 | 330.770 | 235.547 | — | 36.73% |
| BSND | 1 | 16384 | 16384 | 647.150 | 627.921 | 699.881 | 873.500 | 628.131 | 22.69% |
| TND | 1 | 16384 | 16384 | 648.651 | 627.576 | 700.101 | 876.297 | 627.891 | 22.69% |
| BSND | 8 | 16384 | 2048 | 371.111 | 355.657 | 560.679 | 356.772 | 648.742 | 37.32% |
| TND | 8 | 16384 | 2048 | 371.010 | 355.481 | 559.823 | 355.365 | — | 37.32% |

原版 FlashKDA 指 `samples/flash_kda`，使用其默认自动选路；与本算子使用同一组原始输入、权重参数及初始状态。
本算子接收对应的预处理输入，预处理不计入本表。原版 FlashKDA 包含自身的预处理计算。
三列模板耗时来自显式指定模板。`—` 表示该布局和 metadata 条件下请求 warped 会回退到 staged，未将回退耗时当作 warped 结果。
BSND 的等长序列省略 cu_seqlens；TND 使用 packed offsets。
`aic_mac_ratio` 为 profiler 的实测指标。

## 上板流水

以下实测流水采集于单位矩阵初始化缩减及递推预取调整前，用于观察计算组织。

下图记录旧版 C32 persistent 在 BSND `[1,128,12,128]` 上的流水。上方为原始活动，下方放大同一次采样的计算区间。
局部 score 和求逆可以成对生产，状态依次按四个 C32 递推；图下列出各计算阶段。

![四个 C32 的实测流水](images/pipeline_c32.png)

[查看 SVG](images/pipeline_c32.svg)。采样活动可能合并多条指令，未把单个忙区当成一个函数，也不把流水空白直接计为同步耗时。


下图为 BSND `[1,1024,12,128]` 的 warped 路径，采用两个 G8 发布窗口，每个窗口包含 16 个 C32。
上下对比同一编号采样通道的实际活动，共用时间轴；不根据采样编号推定物理核角色，也不把空白直接当作同步耗时。
此短调用用于观察流水，长序列的完整调用耗时以上表为准。

![warped 发布窗口的实测流水对照](images/pipeline_warped_windows.png)

[查看 SVG](images/pipeline_warped_windows.svg)。

## 验证

独立 FP32 参考按 32 token 分块递推，阈值保持 `atol=rtol=5e-3`；不模拟实现中的低精度中间矩阵。
原有用例的函数、参数和容差保持不变，仅按 C32 更新参考递推组织。
原有 21 项 NPU 用例为 17 项通过、4 项零／弱衰减末态超差；未修改的原始 FlashKDA 在同类 shape 也存在末态超差，输出均通过。
优化前后的真实 C32 版本在代表 shape、长序列、尾块、GQA、前缀周期 32/64 和 32/28 核上逐字节对照输出与末态。
已知的独立参考差异保留记录，不放宽门限，也不将“对照逐字节一致”表述为独立参考全部通过。
