# TTK 算子测试框架使用经验（基于 fake_quant_affine_cachemask 调试实践）

> 工具路径：`/workspace/ttk/ops-test-kit`
> 适用：Ascend C 自定义算子在 NPU 上的精度/性能验证
> 参考算子：`fake_quant_affine_cachemask`（arch35 / ascend950）

---

## 0. 一图看总流程

```
ops-nn 源码  ──build──▶  *.run 安装包  ──install──▶  /home/developer/Ascend/vendors/custom_nn/
                                                                │
                                                                ▼
                       TTK csv 用例 + golden plugin  ──python3 -m ttk kernel──▶  NPU 实测
                                                                │
                                                                ▼
                                              result.csv + ttk-*.log + ttk-compare.log
```

---

## 1. 环境装包

### 1.1 编译安装包

```bash
cd /workspace/code/<op_name>/ops-nn

# CRITICAL：source 一次 CANN setenv 让 asc_opc 进 PATH，
# 否则 build 不会真正编译 kernel，只生成空 binList。
source /home/developer/Ascend/cann-9.0.0-beta.2/bin/setenv.bash

rm -rf build build_out                            # 干净重编可避免 stale 二进制
bash build.sh --soc=ascend950 --pkg --ops=<op_name>
cp build_out/cann-ops-nn-custom-linux.x86_64.run ./cann-ops-nn-custom_linux-x86_64.run
./cann-ops-nn-custom_linux-x86_64.run --install-path=/home/developer/Ascend --quiet
```

### 1.2 装包正确性快速核对

```bash
# 1. kernel config json 必须存在（apt = 入口 cpp 文件 stem）
ls /home/developer/Ascend/vendors/custom_nn/op_impl/ai_core/tbe/kernel/config/ascend950/
# 应看到 <op_name>_apt.json（或对应入口名）

# 2. binList 不能为空
cat /home/developer/Ascend/vendors/custom_nn/op_impl/ai_core/tbe/kernel/config/ascend950/<op_name>_apt.json | head -10

# 3. .o 二进制 md5 是否随源码修改而变化（验证修改实际入编译）
md5sum /home/developer/Ascend/vendors/custom_nn/op_impl/ai_core/tbe/kernel/ascend950/<op_name>/*.o | head
```

**踩坑**：
- 没 source `setenv.bash` → `asc_opc` 不在 PATH → build 表面成功但 `binList: []`，TTK 跑测时落空。
- `def.cpp` 中 `.ExtendCfgInfo("opFile.value", "xxx_apt")` 决定真正编译的 kernel cpp 入口；判别"哪份代码在跑"必须看这一行 + `apt.cpp` 的 `#include`。

### 1.3 跑测前 source 客户端环境

```bash
cd /workspace/ttk/ops-test-kit
source /home/developer/Ascend/cann/bin/setenv.bash
source /home/developer/Ascend/vendors/custom_nn/bin/set_env.bash
```

---

## 2. 执行命令

### 2.1 基本命令

```bash
LD_PRELOAD=/opt/buildtools/python-3.12.9/lib/libpython3.12.so \
TTK_DISABLE_BUILTIN=0 \
python3 -m ttk kernel \
  -i <cases.csv> \
  --plugin <golden.py> \
  --seed=42 \
  -b=release \
  -d=false \
  --proc-no-reuse
```

| 参数 | 含义 | 何时用 |
|------|------|--------|
| `-i <csv>` | 用例 csv | 必填 |
| `--plugin <golden.py>` | 自定义 golden | 接 torch / numpy reference 时必填 |
| `--seed=42` | 固定输入 RNG | **必加**，否则跨核间数据不可对账 |
| `-b=release` | bin 模式编译 | 走真实 NPU |
| `-d=false` | 关闭 dyn shape 通路 | 静态 shape 算子常用 |
| `--proc-no-reuse` | 关闭进程复用 | 怀疑跨用例污染 / NO_OUTPUT / INVALID_TILING 时 |
| `-t <name1> <name2>` | 只跑指定用例 | 调试单 case 必用 |
| `--compare=bin` | 仅 bin 路径对比 | 多通路调试时缩小范围 |
| `--tc=N` | 每用例只跑 N 次 | 性能采样用 |

### 2.2 LD_PRELOAD 的必要性

CANN runtime 通过 `dlopen` 加载 libpython 时找不到某些 ctypes 符号，**显式 preload libpython 强行注入**才能正常运行：
```
LD_PRELOAD=/opt/buildtools/python-3.12.9/lib/libpython3.12.so
```
未加会得到 `undefined symbol` 类奇怪错误。

### 2.3 失败重试

如遇 `NO_OUTPUT` / `INVALID_TILING (10)` / 不稳定 PASS%：
1. 加 `--proc-no-reuse` 排除进程复用污染
2. 单跑该用例 3 次（`-t`），看是否真不稳定
3. 用 `--seed=42` 锁输入；若锁了还波动 → 真 bug

---

## 3. CSV 用例编写

### 3.1 列定义

26 列，必填 / 常用的：

| 列 | 必填？ | 示例 / 说明 |
|----|--------|------|
| `testcase_name` | ✅ | `fq_ph_fp32_int32_axis2_dim2_17`，简洁可定位失败 |
| `op_name` | ✅ | 与 ops-nn def 的 op 名严格一致 |
| `input_shapes` | ✅ | `'((2,4,8,17), (8,), (8,))'` —— 整体一个 str |
| `input_dtypes` | ✅ | `"('float32', 'float32', 'int32')"` |
| `input_formats` | ✅ | `"('ND', 'ND', 'ND')"` |
| `output_shapes` | ✅ | `'((2,4,8,17), (2,4,8,17))'` |
| `output_dtypes` | ✅ | `"('float32', 'bool')"` |
| `output_formats` | ✅ | `"('ND', 'ND')"` |
| `input_ori_*` / `output_ori_*` | ✅ | 与 `input_*` 同值 |
| `attributes` | ✅ | `"{'axis': 2, 'quant_min': 0, 'quant_max': 15}"` |
| `input_data_ranges` | ✅ | `'((-50,50), (0.01,1.0), (-10,10))'` 各输入分别 (min,max) |
| `precision_tolerances` | ✅ | `'((1e-3, 1e-3), (0, 0))'` 每个输出一对 (rtol, atol) |
| `is_enabled` | ✅ | `TRUE` |
| `absolute_precision` | — | `0`（按 rtol 判定）/ `1`（按 atol 判定） |

### 3.2 容差选取经验

| dtype | 推荐 tolerance |
|-------|---------------|
| fp32 | `(1e-6, 1e-6)` 或 `(1e-5, 1e-5)` |
| fp16 | `(1e-3, 1e-3)` |
| bf16 | `(1e-3, 1e-3)`（与 fp16 一致，prac 验证够用）|
| bool / mask | `(0, 0)`（必须 bitwise 一致）|

**踩坑**：bf16 早期用 `(1e-2, 1e-2)` 太松，会掩盖 kernel 真实精度问题；后改为 `1e-3`。

### 3.3 用例覆盖策略

针对 fake_quant_affine_cachemask 100 条 CSV 的覆盖矩阵：

| 维度 | 覆盖点 |
|------|--------|
| dtype 矩阵 | (fp32/fp16/bf16) × (zp = same / int32) = 6 组合 |
| rank | 1, 2, 3, 4, 5, 6, 7, 8 |
| axis | 每个 rank 的每个合法 axis（含 tail = PC / 非 tail = PH） |
| 维度大小 | 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1024, 2048, 4096, 8192 |
| 对齐 | 32B 对齐 / 非对齐（off-by-1/7/odd-prime）|
| qmin/qmax | int8 `[-128,127]`, uint8 `[0,255]`, int4 `[-8,7]`, uint4 `[0,15]`, 大范围 `[-32768,32767]` |
| mask 边界 | all-True / all-False / 混合（通过 `input_data_ranges` 控制 x 范围相对 qmin*s / qmax*s） |

**用脚本批量生成 csv 比手写更靠谱**：见 `/tmp/gen_cases.py`，DictWriter + `csv.QUOTE_MINIMAL` 输出。

### 3.4 失败 case 抽子集

```python
import csv
NAMES = {'fq_ph_xxx', 'fq_pc_yyy', ...}
with open('full.csv') as f:
    r = csv.DictReader(f)
    rows = [x for x in r if x['testcase_name'] in NAMES]
    fields = r.fieldnames
with open('subset.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=fields, quoting=csv.QUOTE_MINIMAL)
    w.writeheader(); [w.writerow(x) for x in rows]
```
然后 `-i subset.csv` 跑，迭代速度提升 10×+。**强烈推荐**：定位失败问题先抽子集，9/9 PASS 后再回归全量。

---

## 4. Golden Plugin 编写

### 4.1 文件结构

`quant_golden.py` 完整骨架：

```python
import numpy as np
import torch
try:
    import ml_dtypes
    BF16_NP = ml_dtypes.bfloat16
except ImportError:
    BF16_NP = None

def fake_quant_affine_cachemask(x, scale, zero_point, axis, quant_min, quant_max, **kwargs):
    # ...你的 golden 计算...
    return y, mask

__golden__ = {
    "kernel": {"fake_quant_affine_cachemask": "fake_quant_affine_cachemask"},
    "aclnn":  {"fake_quant_affine_cachemask": "fake_quant_affine_cachemask"},
}
```

`__golden__` dict 由 TTK 自动发现，key 是 op_name，value 是函数名。

### 4.2 输入类型

TTK 传入的是 **numpy ndarray**，attribute 是 python primitive（`int` / `float` / `str`），通过 `**kwargs` 自动展开 attribute 字段（key 与 csv 中 attributes dict 的 key 一致）。

### 4.3 bf16 处理（重要踩坑）

- numpy 原生**没有 bf16**；TTK 用 `ml_dtypes.bfloat16` 扩展 dtype 持有 bf16 数组
- `torch.from_numpy()` **不识别** `ml_dtypes.bfloat16` 数组，需先经 `astype(np.float32)`
- 正确转换链：

```python
def _is_bf16(arr):
    return BF16_NP is not None and isinstance(arr, np.ndarray) and arr.dtype == BF16_NP

def _np_to_torch_fp32(arr):
    if _is_bf16(arr):
        return torch.from_numpy(np.ascontiguousarray(arr.astype(np.float32)))
    return torch.from_numpy(np.ascontiguousarray(arr)).to(torch.float32)

def _fp32_torch_to_np_with_dtype(t, out_dtype_np):
    arr = t.numpy()                          # fp32 numpy
    if BF16_NP is not None and out_dtype_np == BF16_NP:
        return arr.astype(BF16_NP)           # ml_dtypes 直接 astype
    return arr.astype(out_dtype_np)
```

错误做法（曾踩过）：用 `uint16` view bit pattern——`torch.ops.aten.*` 完全不识别。

### 4.4 调用 torch 作为标杆

`torch.ops.aten.fake_quantize_per_*_affine_cachemask` 是高可信标杆。**统一走 `per_channel`** 是关键技巧（per_tensor 接口对 `zp ∈ [qmin, qmax]` 和 `int` 类型有限制，per_channel 接受任意 axis + 任意 float zp）：

```python
# PerTensor 用 unsqueeze(0) + axis=0 调 per_channel
if scale.size <= 1:
    x_u = x_t.unsqueeze(0)
    y_t, m_t = torch.ops.aten.fake_quantize_per_channel_affine_cachemask(
        x_u, s_t, z_t, 0, int(qmin), int(qmax))
    y_t = y_t.squeeze(0); m_t = m_t.squeeze(0)
else:
    ax = axis % x.ndim
    y_t, m_t = torch.ops.aten.fake_quantize_per_channel_affine_cachemask(
        x_t, s_t, z_t, int(ax), int(qmin), int(qmax))
```

### 4.5 Golden 自我校验

调试遇到大面积失败时，**先怀疑 golden**：写一份 fp64 numpy 手写 reference，与 plugin 在多个失败 case 上对比 `max_diff`：

```python
def numpy_ref(x, scale, zp, axis, qmin, qmax):
    x_f = x.astype(np.float64)
    s_f = np.asarray(scale).astype(np.float64)
    z_f = np.asarray(zp).astype(np.float64)
    # broadcast s/z to right shape
    # ...
    q = np.round(x_f / s + z)                 # round-to-nearest-even
    q_clamped = np.clip(q, qmin, qmax)
    y = (q_clamped - z) * s
    mask = (q >= qmin) & (q <= qmax)
    return y.astype(x.dtype), mask
```
fp64 计算 + numpy 公式手写，是最高可信参考。`max_diff == 0` → golden 正确，问题在 kernel。

---

## 5. 结果与日志

### 5.1 result.csv

`<csv_stem>_result.csv` 在跑测目录下生成，包含每个用例的全字段 + 实测列：
- `precision_status`: `PASS` / `FAIL` ← 主验收字段
- `bin_precision`: `'y_match%, mask_match%'`，直接告诉精度偏差幅度
- `bin_perf_us`, `bin_block_dim`, `bin_tiling_key`, `bin_tiling_data`: 性能 / tiling 数据

快速统计：
```python
import csv
from collections import Counter
with open('xxx_result.csv') as f:
    rows = list(csv.DictReader(f))
print(Counter(r['precision_status'] for r in rows))
for r in rows:
    if r['precision_status'] != 'PASS':
        print(r['testcase_name'], r['bin_precision'])
```

### 5.2 日志文件分工

| 文件 | 用途 |
|------|------|
| `ttk-error.log` | VEC_ERROR / TILING_FAILURE / GOLDEN_FAILURE 等关键错误 |
| `ttk-info.log` | 每条用例的 `STATUS / PRECISION_STATUS` summary |
| `ttk-debug.log` | 详细 RTS 调用，体积大，按需 grep |
| `ttk-compare.log` | 失败用例的 elem-by-elem 差异（Expected vs Actual）—— **定位规律的金矿** |
| `ttk-warning.log` / `ttk-critical.log` | 略 |

### 5.3 ttk-compare.log 的使用

```bash
grep -A30 "<failed_case_name>.*OnComparison" ttk-compare.log | tail -35
```

输出形如：
```
Output 0 Precision is 29.77%
Output 0 Compare Difference length 764
Index: 000 RealIndex: 000000 Expected: 2.85... Actual: 1.81... Diff: -0.36
Index: 001 RealIndex: 000001 Expected: 7.12... Actual: 4.84... Diff: -0.31
...
```

**规律识别经验**：
- `Actual` 全为 `1.0` → mask buffer 被当 y 写出
- `Actual[row0]` ≈ `Expected[row1]`（互换） → 行索引错位 / scale 段错位
- `Actual` 与 `Expected` 差距小但全部偏一致量 → 1-ulp 量化舍入误差
- `Actual` 是 floor 32B 对齐位置的值 → DataCopyPad sub-32B granule 问题

### 5.4 dump 输出

`xxx_bin_output_N.npy` 是 NPU 实际输出（N=0/1/...对应每个 output），可在 Python 中 load 比对：
```python
y_actual = np.load('fq_xxx_bin_output_0.npy')
mask_actual = np.load('fq_xxx_bin_output_1.npy')
```

---

## 6. 调试工作流（按效率从高到低）

1. **抽失败子集 csv**（不超过 10 条）→ `-i subset.csv -t <name>` 单跑
2. **`grep -A30 <name>.*OnComparison` ttk-compare.log**：看错位模式
3. **golden 自校验**（fp64 numpy ref + plugin 比对）：排除 golden bug
4. **对比 result.csv 中 `bin_precision`**：y 与 mask 哪个错，错多少
5. **核对装包**：md5sum kernel .o，确认源码修改入了编译
6. 全量回归（100 case）只在子集 PASS 后做一次

---

## 7. 高频踩坑清单

| 现象 | 原因 | 修复 |
|------|------|------|
| `binList: []` / 跑测全失败 | 没 source `setenv.bash`，`asc_opc` 不在 PATH | source 一下重编 |
| 改了 arch35 头但 .o md5 不变 | 入口 cpp 不 include 你改的头 | 看 `def.cpp` 的 `opFile.value` |
| bf16 GOLDEN_FAILURE | numpy 不识别 ml_dtypes.bfloat16 → torch | 用 `.astype(np.float32)` 中转 |
| 同 seed 不同 run 精度不同 | 进程复用污染 / kernel 同步缺失 | `--proc-no-reuse` + 排查 V/MTE2 sync |
| 容差 0.01 看似全 PASS | 太松，掩盖真 bug | 收紧到 1e-3 |
| per_tensor 标杆报 `zp must be between qmin/qmax` | torch per_tensor 接口限制 | 统一走 per_channel + unsqueeze |
| `VEC_ERROR encountered` | VF 内 Reg::DataCopy 地址非 32B 对齐 | tiling 加守卫强制单行处理 |

---

## 8. 一键回归脚本（推荐保存）

`run_regress.sh`：
```bash
#!/bin/bash
set -e
cd /workspace/code/<op_name>/ops-nn
source /home/developer/Ascend/cann-9.0.0-beta.2/bin/setenv.bash
rm -rf build build_out
bash build.sh --soc=ascend950 --pkg --ops=<op_name>
cp build_out/cann-ops-nn-custom-linux.x86_64.run ./cann-ops-nn-custom_linux-x86_64.run
./cann-ops-nn-custom_linux-x86_64.run --install-path=/home/developer/Ascend --quiet

cd /workspace/ttk/ops-test-kit
source /home/developer/Ascend/cann/bin/setenv.bash
source /home/developer/Ascend/vendors/custom_nn/bin/set_env.bash
LD_PRELOAD=/opt/buildtools/python-3.12.9/lib/libpython3.12.so \
  TTK_DISABLE_BUILTIN=0 \
  python3 -m ttk kernel -i "${1:-cases.csv}" --plugin "${2:-golden.py}" \
    --seed=42 -b=release -d=false --proc-no-reuse "${@:3}"

python3 -c "
import csv
from collections import Counter
import sys
csv_name = sys.argv[1].replace('.csv', '_result.csv')
rows = list(csv.DictReader(open(csv_name)))
c = Counter(r['precision_status'] for r in rows)
print(f'Total: {len(rows)}, status:', dict(c))
for r in rows:
    if r['precision_status'] != 'PASS':
        print(' ', r['testcase_name'], '|', r['bin_precision'])
" "${1:-cases.csv}"
```

调用：`./run_regress.sh fake_quant_affine_cachemask_9_remain.csv quant_golden.py -t fq_ph_fp32_int32_axis0_3d`
