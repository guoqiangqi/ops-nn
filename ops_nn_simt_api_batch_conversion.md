# ops-nn SIMT API 批量转换报告

## 概述

对 file.txt 中列出的 7 个算子完成 SIMT C++ 到 C 风格 API 的批量转换。

## 转换时间

2026-04-25

## 算子列表

| # | 算子名 | 目录 | 转换文件数 |
|---|-------|------|-----------|
| 1 | ctc_loss_v2 | loss/ctc_loss_v2 | 2 |
| 2 | ctc_loss_v2_grad | loss/ctc_loss_v2_grad | 1 |
| 3 | deformable_offsets | conv/deformable_offsets | 1 |
| 4 | deformable_offsets_grad | conv/deformable_offsets_grad | 1 |
| 5 | nll_loss | loss/nll_loss | 2 |
| 6 | nll_loss_grad | loss/nll_loss_grad | 1 |
| 7 | sparse_softmax_cross_entropy_with_logits | loss/sparse_softmax_cross_entropy_with_logits | 2 |

**总计**：10 个头文件，7 个算子

## API 转换详情

### 通用转换（所有算子）

| C++ API | C API | 替换次数 |
|---------|-------|---------|
| `Simt::GetThreadIdx()` | `threadIdx.x` | 多处 |
| `Simt::GetThreadIdx<0>()` | `threadIdx.x` | 多处 |
| `Simt::GetThreadIdx<1>()` | `threadIdx.y` | 多处 |
| `Simt::GetThreadNum()` | `blockDim.x` | 多处 |
| `Simt::GetThreadNum<0>()` | `blockDim.x` | 多处 |
| `Simt::GetThreadNum<1>()` | `blockDim.y` | 多处 |
| `Simt::GetBlockIdx()` | `blockIdx.x` | 多处 |
| `Simt::GetBlockNum()` | `gridDim.x` | 多处 |
| `Simt::VF_CALL` | `asc_vf_call` | 多处 |
| `Simt::Dim3` | `dim3` | 多处 |
| `Simt::ThreadBarrier()` | `asc_syncthreads()` | 多处 |

### 特殊转换（特定算子）

| 算子 | API | C API | 说明 |
|------|-----|-------|------|
| ctc_loss_v2 | `Simt::Log1p` | `log1pf` | 数学函数（float类型）|
| ctc_loss_v2 | `Simt::Exp` | `expf` | 数学函数（float类型）|
| ctc_loss_v2 | `Simt::Max` | `fmaxf` | 数学函数（float类型）|
| deformable_offsets_grad | `Simt::AtomicAdd` | `asc_atomic_add` | 原子操作 |
| deformable_offsets | `Simt::UintDiv` | **保持原样** | 快速除法（不转换）|

### ⚠️ 待手动处理

**nll_loss_simt.h** 中有 6 处 `Simt::Cast` 需要手动处理：

```cpp
// 以下 Cast 使用了模板形式，需要手动转换为 CUDA 风格类型转换
Simt::Cast<bfloat16_t, float, RoundMode::CAST_EVEN>(value);  // float → bfloat16_t
Simt::Cast<half, float, RoundMode::CAST_EVEN>(value);        // float → half
```

**建议处理方式**：
- 保持原样（Simt::Cast 在 C API 中也有对应实现）
- 或使用 `__float2half_rn(value)` 等 CUDA 风格转换

## 文件修改统计

```
10 files changed, 198 insertions(+), 196 deletions(-)
```

| 文件 | 修改行数 |
|------|---------|
| ctc_loss_v2_fp16.h | 27 |
| ctc_loss_v2_fp32.h | 29 |
| ctc_loss_v2_grad.h | 42 |
| deformable_offsets.h | 6 |
| deformable_offsets_grad.h | 24 |
| nll_loss_simt.h | 132 |
| nll_loss_mix.h | 72 |
| nll_loss_grad.h | 54 |
| sparse_softmax..._full_load.h | 4 |
| sparse_softmax..._split_r.h | 4 |

## 头文件添加

所有转换文件（除 ctc_loss_v2_grad.h 已包含）都添加了：
```cpp
#include "simt_api/asc_simt.h"
```

位置：在 `#include "kernel_operator.h"` 之后，namespace 定义之前。

## 转换方法

使用 `sed` 工具批量执行字符串替换：

```bash
# 示例命令（ctc_loss_v2_fp16.h）
sed -i '21a #include "simt_api/asc_simt.h"' "$FILE"
sed -i 's/Simt::GetThreadIdx<0>()/threadIdx.x/g' "$FILE"
sed -i 's/Simt::GetThreadNum<0>()/blockDim.x/g' "$FILE"
sed -i 's/Simt::VF_CALL</asc_vf_call</g' "$FILE"
sed -i 's/Simt::Dim3/dim3/g' "$FILE"
# ... 其他 API 替换
```

## Git Diff 验证

所有修改仅涉及：
- 头文件添加
- API 名称替换
- 未引入额外格式改动

## 编译产物对比

⚠️ **注意**：由于编译环境配置问题，未执行编译产物备份对比。建议在正确的编译环境中重新验证。

## 后续工作

1. **手动处理 Simt::Cast**（nll_loss_simt.h 中 6 处）
2. 编译验证所有转换后的代码
3. 精度测试验证

---

**报告生成位置**：`/home/chenfeng/ops-nn/ops_nn_simt_api_batch_conversion.md`