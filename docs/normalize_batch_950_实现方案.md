# NormalizeBatch 算子 950（arch35）实现方案

> 开发仓：`gitcode.com/zoujiamin123/ops-nn-normlizeBatch`（ops-nn-dvlite fork）
> 参考实现：`canndev` 仓 `ops/built-in/tbe/impl/normalize_batch.py`（TIK，仅 910 系列）
> 本仓 graph 侧 proto 已存在：`common/inc/op_graph/op_nn_proto_extend.h:2681`（REG_OP(NormalizeBatch)）

---

## 一、算子语义（从 TIK 实现逐条提炼，对拍必须对齐）

### 接口
| 项 | 规格 |
|---|---|
| input_x | float32，shape (n, c, d)，ND |
| seq_len | int32，shape (n,)，每 batch 实际参与统计的元素个数 |
| output_y | float32，shape (n, c, d) |
| normalize_type | 必填 String：`per_feature` / `all_features` |
| epsilon | Float，默认 0.00001 |

### 数学定义（canndev normalize_batch.py:577-613）

```
L  = seq_len[n]                                   # 统计长度（运行时值）
N  = L                (per_feature)
   = c * L            (all_features)

E(x)   = sum(x[0:L]) / N                          # 统计只用前 L 个元素
var    = |E(x²) − E(x)²| * N/(N−1)                # 无偏修正 + abs 防负
std    = sqrt(var)
y      = (x − E(x)) / (std + epsilon)             # ★ eps 加在 sqrt 之后
```

### 四个易错语义细节
1. **归一化范围 ≠ 统计范围**：只有 d 维前 L 个元素参与统计，但**整行 d 个元素都被归一化**（超出部分用同一 mean/std，输出非零）；
2. `per_feature`：每个 (n,c) 行独立统计；`all_features`：同一 n 的**所有 c 共享**统计量（N = c·L）；
3. **eps 位置**是 `std + eps`，不是 `sqrt(var + eps)`（TIK `vadds` 在 `vsqrt` 之后）；
4. **无偏修正** `N/(N−1)`：`seq_len=1`（per_feature）或 `c·L=1`（all_features）时除零，host 侧需校验拒绝（TIK 原实现无防御，950 版补上）。

dtype 约定：TIK 仅 float32 / rank=3 / d>1。950 版本 v1 保持 float32 对齐口径，fp16/bf16（fp32 累加）留作后续扩展。

---

## 二、工程脚手架

```bash
python3 scripts/opgen/opgen_standalone.py \
    --op_type norm --op_name normalize_batch \
    --soc ascend950 <output_path>
```

生成目录结构（对齐仓内其他算子，如 `norm/l2_normalize`、`norm/mvn_v2`）：

```
norm/normalize_batch/
├── CMakeLists.txt
├── README.md
├── examples/arch35/
├── op_graph/                        # 无融合需求，保持空壳
├── op_host/
│   ├── normalize_batch_def.cpp      # 算子注册（复用已有 proto）
│   ├── normalize_batch_infershape.cpp
│   ├── arch35/
│   │   ├── normalize_batch_tiling.h
│   │   └── normalize_batch_tiling.cpp
│   └── config/ascend950/            # ini 注册
├── op_kernel/
│   ├── normalize_batch.cpp          # 入口分发
│   └── arch35/
│       ├── normalize_batch_tiling_struct.h
│       ├── normalize_batch_small_d.h    # 模板1
│       └── normalize_batch_big_d.h      # 模板2
└── tests/
    ├── ut/op_host/arch35/
    └── assets/
```

---

## 三、Kernel 设计：2 个 VF 模板 + 形状分级

**核心难点**：seq_len 是运行时 GM 数据 → 统计范围 tiling 时未知 → 静态切核只能按 batch 维切，统计长度在核内动态处理。

### 统一执行框架（每个核）

```
每核分到一段 batch（per_feature: n×c 行；all_features: n 个 (c,d) 平面）
  ① 搬本核涉及的 seq_len[n'] 到 UB（每核几个 32B 块，开销可忽略）
  ② 统计趟：沿 d 归约 sum(x)、sum(x²)——x² 用 vmul 现算，不落 GM
  ③ 标量算每行 mean / rstd（除法后置：一趟累加结束才做一次除法 + sqrt + 倒数）
  ④ 归一化趟：(x + neMean) * recStd 整行 VF，尾块精确 mask 写出
```

### 模板分级（tiling IsCapable 准入）

| 模板 | 准入 | 策略 |
|---|---|---|
| **SmallD** | `ncBatch × dAlign × sizeof(T) × 2 ≤ UB可用` | 整行驻 UB（x + x² 双份）；**c 折叠批处理**：`[行, d]` 布局一次 Reduce 出多行统计量；统计/归一化各一趟，x 不重读 GM |
| **BigD** | SmallD 放不下 | d 分段两遍循环：统计趟（Reduce 累加）+ 归一化趟（重读 GM）；每段 VL 对齐，尾段精确 mask |
| SIMT（可选，v1 不做） | 兜底 | 两个 VF 模板已覆盖全形状 |

### 各模式差异

| | per_feature | all_features |
|---|---|---|
| batch 单元 | 一行 (c_j, d) | 一个平面 (c, d) |
| 统计粒度 | 每行独立 mean/rstd | c 个行 sum 累加后统一 mean/rstd |
| N | L | c·L |
| 行间累加 | 无 | Reduce 多槽 + Add（参照 non_zero `VfReduceSum`） |

### arch35 实现要点（对应统一优化套路）

- **除法后置**：统计趟只累加 sum/sumsq，mean/rstd 每行标量域算一次（倒数转乘法，归一化趟纯 `Adds+Muls`）；
- **尾块非对齐**：`d` 不对齐时用 `DataCopyPad` 精确 blockLen 写出——**不需要 TIK 的 atomic_add 技巧**（老硬件非对齐输出的补丁）；
- **UB 对齐**：`dAlign = CeilAlign(d, 32B/sizeof(T))`，padding 区统计趟 mask 排除、归一化趟跳过；
- **seq_len 读取**：一次 `DataCopyPad` 搬 n 个 int32，标量 `GetValue` 转换（O(n)，n 小）；`all_features` 的 N = c·L 在标量域乘好；
- 精度：sum/sumsq 均 fp32 累加（输入即 fp32），与 TIK 口径一致。

---

## 四、tiling 设计

静态已知 (n, c, d)，仅 seq_len 运行时：

```
batch = (normalize_type == per_feature) ? n * c : n
realCoreNum = min(batch, coreNum)
normalCoreProcessNum = CeilDiv(batch, realCoreNum)     # 尾核单独参数

# SmallD 准入（c 折叠批大小）
ncBatch = min(c 或剩余, FloorAlign(UB可用 / (2 * dAlign * sizeof(T)), 对齐粒度))
# BigD 分段
eachLoopDNum = FloorAlign((UB可用 - reserve) / (2 * sizeof(T)), VL)
```

tiling data 字段：n/c/d、batch 切分（normalCoreProcessNum/tail）、模板选择 flag、normalize_type、epsilon、各 buffer size。

---

## 五、测试方案

### 用例来源
- **直接翻译 canndev ST json**（`ops/built-in/tests/st/NormalizeBatch/NormalizeBatch_case_ascend910.json`）：
  `[8,2,1024] per_feature`、`[3,2,60000]`（大 d → BigD）、`all_features` 系列等；
- 补边界用例：
  - seq_len == d（全有效）／ seq_len == 2（无偏修正最小 N）／ seq_len == 1（防御校验，期望报错）；
  - d 非 8 对齐（尾块路径）、n=1、c=1、c 很大（all_features 行间累加）；
  - normalize_type 非法值、epsilon<=0（host 校验）。

### numpy 参考实现注意点（四个语义细节）
```python
def ref_normalize_batch(x, seq_len, normalize_type, eps):
    n, c, d = x.shape
    y = np.empty_like(x)
    for i in range(n):
        L = int(seq_len[i])
        if normalize_type == "per_feature":
            for j in range(c):
                seg = x[i, j, :L]                      # 只统计前 L 个
                N = L
                mean = seg.sum() / N
                var = abs((seg * seg).sum() / N - mean * mean) * N / (N - 1)
                y[i, j, :] = (x[i, j, :] - mean) / (np.sqrt(var) + eps)   # 整行归一化, eps 在 sqrt 后
        else:
            seg = x[i, :, :L]
            N = c * L
            mean = seg.sum() / N
            var = abs((seg * seg).sum() / N - mean * mean) * N / (N - 1)
            y[i, :, :] = (x[i, :, :] - mean) / (np.sqrt(var) + eps)
    return y
```

### 执行
- UT 跑 `ascend950pr_9599`；
- tiling UT 参照 `tests/ut/op_host/arch35/` 现有 TestSpec 多通路范式。

---

## 六、实施顺序（估 3~4 天）

| 步骤 | 内容 | 工作量 |
|---|---|---|
| 1 | opgen 脚手架 + def/infershape/host 校验 | 0.5 天 |
| 2 | SmallD 模板 + tiling（先跑通 per_feature） | 1 天 |
| 3 | all_features 分支 + BigD 模板 | 1 天 |
| 4 | UT 用例 + 调优对拍 | 1 天 |

## 七、验收标准
1. canndev ST 用例全量通过（per_feature + all_features）；
2. numpy 对拍 rtol=1e-5（fp32）；
3. d 不对齐 / n=1 / c=1 边界通过；
4. tiling UT 覆盖两模板准入边界。
