# NormalizeBatch（Ascend 950 / arch35）

## 算子简介

变长序列批归一化：按 `seq_len[n]` 给出的有效长度统计均值/方差，对整个 (n, c, d) 行/平面做标准化。

```
L  = clamp(seq_len[n], 1, d)                  统计长度（运行时钳制）
N  = L（per_feature）/ c*L（all_features）
E(x) = sum(x[0:L]) / N                        统计只用前 L 个元素
var  = |E(x²) − E(x)²| · N/(N−1)              无偏修正 + abs 防负（N<2 时 var=0）
y    = (x − E(x)) / (sqrt(var) + epsilon)     ★ eps 加在 sqrt 之后；整行 d 都被归一化
```

- 参考实现：canndev `ops/built-in/tbe/impl/normalize_batch.py`（TIK，仅 910 系列）
- 接口：`input_x (n,c,d) float32` + `seq_len (n,) int32` → `output_y (n,c,d) float32`；
  attr `normalize_type`（必填，`per_feature`/`all_features`）、`epsilon`（默认 1e-5）

## 语义对齐要点（对拍必查）

1. **归一化范围 ≠ 统计范围**：仅前 L 个元素参与统计，整行 d 个元素都被归一化；
2. `per_feature` 每 (n,c) 行独立统计；`all_features` 同一 n 的所有 c 共享统计量（N = c·L）；
3. eps 位置在 sqrt 之后（`y = (x-mean)/(std+eps)`），非 `sqrt(var+eps)`；
4. 无偏修正 N/(N−1)，N<2 时 var=0（TIK 原实现 N=1 产生 NaN，本实现做防御）；
5. `seq_len` 值在 kernel 内钳制到 [1, d]（TIK 无防御，本实现补上）。

## 模板分级（TilingKey 双 bool 轴：isAllFeatures × isBigD）

| 模板 | 准入 | 策略 | x 读取 |
|---|---|---|---|
| per_feature + SmallD | 行 `CeilAlign(d,VL)×4B ≤ UB 预算` | 行驻 UB 单遍（统计+归一化） | 1 次 |
| per_feature + BigD | 行放不下 | d 分段两遍（统计趟+归一化趟） | 2 次 |
| all_features + SmallD | 平面 `c×rowStride×4B ≤ UB 预算` | 平面驻 UB 单遍 | 1 次 |
| all_features + BigD | 平面放不下 | 行 × d 分段两遍 | 2 次 |

切分模型：`seq_len` 为运行时 GM 数据，tiling 只见静态 (n,c,d)——batch 维（per_feature
n·c 行 / all_features n 平面）均分切核（大小核均衡），统计长度 L 核内读取后钳制。

## 实现要点

- **除法后置**：统计趟只掩码累加 sum/sumsq（`Add/Mul` + `UpdateMask(cnt)`，L 外与
  pad 区垃圾不入和），mean/rstd 每行标量域算一次，归一化趟纯 `Adds+Muls`；
- **行距 `rowStride = CeilAlign(d, VL)`**：保证行内 `LoadAlign` 整 VL 读取不越行缓冲
  末尾；[d, rowStride) 的垃圾由掩码保证不影响语义；
- **流水/同步全显式**：CopyIn(MTE2) → TQueBind EnQue/DeQue(MTE2→V) → VF 统计 →
  V_S → 标量统计 → VF 归一化 → V_MTE3 → CopyOut(MTE3) → MTE3_MTE2（buffer 复用）；
  `seq_len` 一次拷入 + MTE2_S；
- **尾块非对齐**：DataCopyPad 精确 blockLen，无需 TIK 的 atomic_add 输出技巧。

## 目录结构

```
normalize_batch/
├── CMakeLists.txt
├── README.md
├── op_graph/                     # 图模式 proto + Verifier
├── op_host/
│   ├── normalize_batch_def.cpp   # OpDef（仅 ascend950）
│   ├── normalize_batch_infershape.cpp
│   ├── arch35/                   # tiling（四模板判定 + batch 切核）
│   └── config/ascend950/         # binary json
├── op_kernel/
│   ├── normalize_batch.cpp       # 入口（TPL 双 bool 轴实例化）
│   └── arch35/
│       ├── normalize_batch_tiling_struct.h
│       ├── normalize_batch_struct.h
│       └── normalize_batch_kernel.h   # 四模板合一 kernel 类
└── tests/
    ├── assets/golden.py          # numpy 参考实现（四个语义细节已编码）
    └── ut/op_host/arch35/         # tiling UT（四模板 key + 合法域 + 非法拒绝）
```

## 测试

- tiling UT：`tests/ut/op_host/arch35/test_normalize_batch_tiling.cpp`
  （四模板 TilingKey 选择 / 合法域 / 非法拒绝）；
- golden：`tests/assets/golden.py`（float64 全程，四个语义细节已编码）；
- ST 用例建议直接翻译 canndev
  `ops/built-in/tests/st/NormalizeBatch/NormalizeBatch_case_ascend910.json`
  （`[8,2,1024] per_feature`、`[3,2,60000]` 等），另补 seq_len=d / seq_len=2 /
  seq_len=1 / d 非 8 对齐 / n=1 / c=1 边界。

## 约束与后续扩展

- 当前仅 float32（对齐 TIK 口径）；fp16/bf16 扩展需在 `StatsFromUb/NormalizeInUb`
  加 Cast 链（fp32 累加）；
- `seq_len` 整体驻 UB（n·4B），超大数据量 n 需改为分段读取；
- 性能优化空间：per_feature 短行（d < VL）可 c 折叠批处理（[rows, d] 布局 +
  2D Reduce）提升 lane 利用率；BigD 统计趟与归一化趟可 double-buffer 流水。
