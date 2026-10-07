# DecEncFusedKernel

一路输入复用八次的融合逐元素算子，MC62（1952 / 5102）专用，AIV only。

## 算子语义

输入 `x[1, 4, 2160, 3840]` fp32 被复用八次，和八张参数张量分八路做互不相关的计算，
八路结果拼成 `y[1, 32, 2160, 3840]` fp32。

设 `o` 为该路内的输出通道（0..3），`i` 为输入通道，`t` 为空间块号（0..15）：

| 路 | 计算 | 参数 | 形状 |
|---|---|---|---|
| 0 | `y[o] = x[o] * channelScale[o]` | `channel_scale` | `[1,4,1,1]` |
| 1 | `y[o] = x[o] ^ globalExponent` | `global_exponent` | `[1,1,1,1]` |
| 2 | `y[o] = x[o] + globalBias` | `global_bias` | `[1,1,1,1]` |
| 3 | `y[o] = Σᵢ channelMix[o,i] · x[i]` | `channel_mix` | `[1,4,4,1,1]` |
| 4 | `y[o] = x[o] * tileScale[t,o]` | `tile_scale` | `[16,4,1,1]` |
| 5 | `y[o] = x[o] ^ tileExponent[t]` | `tile_exponent` | `[16,1,1,1]` |
| 6 | `y[o] = x[o] + tileBias[t]` | `tile_bias` | `[16,1,1,1]` |
| 7 | `y[o] = Σᵢ tileMix[t,o,i] · x[i]` | `tile_mix` | `[16,4,4,1,1]` |

第 k 路的四个输出通道落在 `y` 的 `[4k, 4k+4)`。

## 两个要点

**concat 不是一个算子。** 需求里最后那一步 concat 在这里没有对应的计算 —— 八路各自
直接写到自己那段输出通道上，片上不存在"拼接"这个步骤。

**前处理/后处理的 transpose 不搬数据。** 路 4..7 的描述带一组
`reshape → transpose → reshape` 前处理和它的逆后处理。因为夹在中间的计算是逐像素的
（逐元素，或只在通道间做 4×4 混合，都不跨像素），这组搬运在数学上完全抵消，唯一的
效果是决定每个像素取 16 组参数里的哪一组：

```
t = (h / 540) * 4 + (w / 960)
```

这个式子依赖 perm 恰好是 `(0,2,4,1,3,5)`。**换成别的 perm 这里就错，而且不会报任何
错** —— 只是 16 组参数被张冠李戴。详见
`op_kernel/dec_enc_fused_kernel_shape.h` 里"t 是什么"那一节。

## 性能性质

纯带宽瓶颈。每个输出元素的算术量只有一次乘法（混合路四次乘加），而访存是
读 133 MB + 写 1.06 GB ≈ 1.2 GB，所以能达到的时间基本就是 1.2 GB ÷ HBM 带宽。

融合的收益全在"`x` 只读一次"上：不融合的话 `x` 要被读八遍（8 × 133 MB = 1.06 GB），
融合之后片上复用，GM 侧只剩一遍。写出的 1.06 GB 是算子的输出，省不掉。

一切设计取舍都服从这一条：先保证 MTE3 不断流，向量指令数在噪声里。这也是 pow 路
愿意多花两条指令做零值保护、混合路不吝惜四次乘加的理由。

## 这一版只支持一个形状

上表的形状和 fp32 是**唯一**支持的组合，别的全部在 tiling 拒掉并打日志
（`op_host/op_tiling/dec_enc_fused_kernel_tiling.cpp`）。

这不是偷懒：几何（UB 布局、分块表、参数分段）全是编译期常量，按这个形状定死 ——
分块号 `t` 的算式写死了 540 和 960，参数表下标写死了 16 组，UB 预算写死了 4 个输入
通道。别的形状不是"慢一点"，是**算错或越界**，所以在 tiling 期干净地拒掉。

形状判据的唯一出处是 `op_kernel/dec_enc_fused_kernel_shape.h`，host 和 device 共用。
**不要在 tiling 里另写一份常量** —— 同仓 fused_conv2d 吃过这个亏：两边各推一份几何，
结果输出只写了三分之一，上板才发现。

## 分块与 UB

| 量 | 值 |
|---|---|
| 分块 | 6 行 × 960 列，必落在单一空间块内 |
| 分块总数 | 1440（16 个空间块 × 90） |
| 一个通道分块 | 5760 元素 / 23,040 字节 |
| UB 占用 | 231,904 / 253,952 字节 |
| 分核 | 1440 ÷ 8 AIV = 180 分块/核，整除 |

分块高度必须整除 540（否则跨 `hBlk` 边界，一个分块里会出现两组参数），宽度取整个
空间块宽 960（再宽就跨 `wBlk`）。6 是 UB 装得下的最大约数 —— 下一个约数 9 要
345,600 字节，超了。

输出一次只做一个通道：一个分块要出 32 个输出通道，它们在 GM 里两两相隔一整张通道
平面，无论如何都是 32 次独立搬出。既然搬出次数固定，攒齐再搬只会把 UB 吃掉 8 倍 ——
一个通道算完就搬，V 和 MTE3 之间天然形成 32 级流水。

## 已知边界

pow 路按 `exp(s · ln x)` 实现（硬件没有 pow），约定输入域是 `x ∈ [0, 1]` 且指数
`s > 0`，`x == 0` 处出 0。`x == 0` 且 `s ≤ 0` 时数学上该出 `+inf`（`s < 0`）或 1
（`s == 0`），这里一律出 0。`s` 是运行期张量值，tiling 期看不到，拦不住。

## 文件

```
op_host/
  dec_enc_fused_kernel_def.cpp          算子注册（ABI、dtype、mc62 配置）
  dec_enc_fused_kernel_tiling.h         tiling data（host 侧，TILING_DATA_DEF）
  op_tiling/..._tiling.cpp              tiling、形状拦截、shape/dtype 推导
  config/mc62/..._binary.json           二进制配置
op_kernel/
  dec_enc_fused_kernel.cpp              算子入口（AIV_ONLY）
  dec_enc_fused_kernel_shape.h          几何，host/device 共用的唯一出处
  arch35/..._struct.h                   tiling data 的 device 侧镜像
  arch35/..._impl.h                     kernel 主体，regbase（MicroAPI）向量通路
```
