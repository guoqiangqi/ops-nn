# InplaceSortedSegmentSum

在 Ascend 950 上，沿指定维度按已排序的分段 ID 对浮点数据求和。Torch 接口直接累加到传入的目标张量，并返回该张量。

## Torch 接口

```python
from cann_ops_nn import sorted_segment_sum_

updated = sorted_segment_sum_(destination, source, segment_ids, dim=None)
```

- `source` 为至少一维的 FP32、FP16 或 BF16 张量，支持 ND、NCHW 和 NCDHW 稠密布局。`destination` 必须连续，且 dtype 与 `source` 一致，其分段轴长度为 `num_segments`，其他维度与源张量一致。
- `dim` 支持正轴和负轴。默认沿倒数第二维分段，一维输入默认沿第 0 维分段。
- `segment_ids` 为 INT32 或 INT64 向量，长度等于源张量分段轴的大小，同一组 ID 应用于其余维度的所有切片。调用者须保证 ID 非递减，且位于 `[0, num_segments)`。
- 三个张量必须在同一 NPU 上。目标张量不得与其他输入重叠，空分段保留目标原值。分段轴的输入和输出长度须在 INT32 范围内。

## 按形状分派

将分段轴前后的维度分别压成 `B` 和 `C`，源和目标视为
`[B, N, C]` 与 `[B, G, C]`。kernel 只实例化 SIMT 和 SIMD 两种入口。
SIMT 共用计算循环。宽度为 1 时直接用线性下标定位输出行。
FP16 和 BF16 使用 FP32 按源行顺序累加，写回时转换一次。宽行和长段使用 SIMD
批量搬入，短窄行使用 SIMT。空分段保留原值。

- 低精度宽行（`C >= 64`）使用 SIMD。窄行在 `C >= 8` 且 `N >= 128 * G` 时使用 SIMD。
  如果 SIMT 的任务数不超过 AIV 核数的四分之一，窄行门槛降为 `N >= 32 * G`。
  对 `N >= 512`、`N >= 4 * G`，且 `C >= 16` 或 `B * G <= 256` 的输入也使用 SIMD，
  避免较小的平均段长掩盖偏斜索引中的长段。
- 对齐的 64–4096 列宽行在平均段长为 1–8 的整数时采用整行分块。设备端检查各段的
  首尾索引与块外相邻索引，符合等长布局时合并搬入连续源行，否则按实际边界搬入完整行。
  对齐输出且首尾索引相同的输入可直接处理唯一的非空段，并按 64 列分块。
- 其余低精度 SIMD 按连续输出元素分块。48–63 列用 64 元素块，更窄的行用 16 元素块。
  宽行通常取 256 元素，输出行较多的均匀宽短段可扩大到 2048 元素。输出行较少时，
  设备端可定位单个长段并给它分配专用核心，按 64 元素切列，其他段继续使用 256 元素块。
  均匀短段的多个连续片段可共用一轮搬入及写回同步。内部任务边界按目标地址的 32 字节对齐，
  带非零存储偏移量的连续张量可使用该路径。

FP32 SIMD 入口按下表顺序选择搬入方式。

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

同精度标杆按源行顺序用 FP32 累加，最后转换为目标 dtype。TTK 精度 2.0
（`cross_check`）将 golden 切换到 `Promote`，以 FP64 累加并保留 FP64 结果。
三方比对需要为同一份输入提供同精度标杆输出。

加载自定义算子包的环境，并使 Torch 扩展包 `cann_ops_nn` 可导入。在 `ops-test-kit` 仓库内运行以下命令，`OPS_NN_ROOT` 为 `ops-nn` 的路径。

```bash
assets="$OPS_NN_ROOT/index/inplace_sorted_segment_sum/tests/assets"
python3 -m ttk e2e -i "$assets/sorted_segment_sum_e2e.csv" \
  --plugin "$assets/golden.py" --seed 353 --pc 1 --compare binary --golden-mode Enable
```

使用本地标杆时，以相同用例和 seed 运行上述命令，追加
`--no-prof --dump in,golden --manual-data-dirs "$BASELINE_DATA"`。将每个用例目录中的
`golden_<slot>_...` 重命名为 `xpu_cpu_<slot>_...`，让 TTK 回放输入和标杆并重新计算 FP64 golden。

```bash
python3 -m ttk e2e -i "$assets/sorted_segment_sum_e2e.csv" \
  --plugin "$assets/golden.py" --seed 353 --pc 1 --compare cross_check \
  --manual-data-dirs "$BASELINE_DATA"
```
