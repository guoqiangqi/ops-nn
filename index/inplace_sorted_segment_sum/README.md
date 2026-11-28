# InplaceSortedSegmentSum

在 Ascend 950 上，沿指定维度按已排序的分段 ID 对浮点数据求和。Torch 接口直接累加到传入的目标张量，并返回该张量。

## Torch 接口

```python
from cann_ops_nn import sorted_segment_sum_

updated = sorted_segment_sum_(destination, source, segment_ids, dim=None)
```

- `source` 为至少一维的 FP32 张量，支持 ND、NCHW 和 NCDHW 稠密布局。`destination` 必须为连续 FP32 张量，其分段轴长度为 `num_segments`，其他维度与源张量一致。
- `dim` 支持正轴和负轴。默认沿倒数第二维分段，一维输入默认沿第 0 维分段。
- `segment_ids` 为 INT32 或 INT64 向量，长度等于源张量分段轴的大小，同一组 ID 应用于其余维度的所有切片。调用者须保证 ID 非递减，且位于 `[0, num_segments)`。
- 三个张量必须在同一 NPU 上。目标张量不得与其他输入重叠，空分段保留目标原值。分段轴的输入和输出长度须在 INT32 范围内。

## 按形状分派

将分段轴前后的维度分别压成 `B` 和 `C`，源和目标视为
`[B, N, C]` 与 `[B, G, C]`。kernel 只实例化 SIMT 和 SIMD 两种入口。
SIMT 共用计算循环。宽度为 1 时直接用线性下标定位输出行。

SIMD 入口按下表顺序选择搬入方式。

| 形状条件 | 搬入方式 | 分工 |
| --- | --- | --- |
| `C % 8 = 0`、`C >= 512` 且 `B * G < AIV 核数` | 按列切分 | 每个任务处理一个分段的 256 列 |
| 其余 `512 <= C <= 1024` 且 `C % 64 = 0` | 整行搬入 | 在每个批次内按分段分组。确认均匀短段后，把相邻分段的多行合并搬入 |
| 其余 `C % 8 = 0` | 对齐行分块 | 每个任务处理一个输出行，分段边界供各列块复用 |
| 其余形状 | 补齐行分块 | 按连续输出行分组，`DataCopyPad` 搬入并用掩码处理尾列 |

- FP32 每 8 列为 32 字节。对齐行的 SIMD 门槛为 `C >= 80`，或者 `C >= 16` 且 `N >= 32 * G`。
- 非对齐行的 SIMD 门槛为 `C >= 40`，或者 `C >= 16` 且 `N >= 128 * G`。
- `N/G` 是 tiling 可见的平均分段长度。实际分段边界在设备上二分查找，各模板均按源行顺序累加。
- 非对齐行按 `8 / gcd(C, 8)` 行划分任务，保持输出行的写入归属。DMA 步长超出可表达范围时使用 SIMT。

### 合并前后实测

在同一张 Ascend 950DT 上，对相同输入采集每组 32 次设备 kernel 耗时，取中位数。

| 形状和分布 | 合并前（µs） | 合并后（µs） |
| --- | ---: | ---: |
| `B=1, N=320, G=320, C=768`，每段 1 行 | 4.91 | 4.93 |
| `B=1, N=1920, G=320, C=768`，每段 6 行 | 6.47 | 6.45 |
| `B=1, N=8192, G=128, C=768`，每段 64 行 | 11.99 | 11.95 |
| `B=4, N=1920, G=320, C=768`，每段 6 行 | 24.82 | 11.66 |

## ACLNN

`aclnnInplaceSortedSegmentSum` 接收连续 ND 目标 `[B, I, C]`、源 `[B, N, C]` 和 ID `[N]`，并更新目标。Torch 绑定将分段轴前后的维度分别合并为 `B` 和 `C`，用 ACL 描述符映射到相同的底层存储。

## TTK 精度测试

加载自定义算子包的环境，并使 Torch 扩展包 `cann_ops_nn` 可导入。在 `ops-test-kit` 仓库内运行以下命令，`OPS_NN_ROOT` 为 `ops-nn` 的路径。

```bash
assets="$OPS_NN_ROOT/index/inplace_sorted_segment_sum/tests/assets"
python3 -m ttk e2e -i "$assets/sorted_segment_sum_e2e.csv" \
  --plugin "$assets/golden.py" --seed 353 --pc 1
```
