# max_pool_v3 测试用例文档

> 本文档由 AscendC-operator-testcase-gen 生成，供精度评估 (precision-eval) 和性能评测 (performance-eval) 复用。

## 算子标杆

| 项目 | 值 |
|------|-----|
| 算子名称 | max_pool_v3 |
| NPU 调用 (op_api UT) | `aclnnMaxPoolV3(x, ksize, strides, pads, ceilMode, out, executor)` |
| NPU 调用 (ATK) | `torch.ops.npu.aclnnMaxPoolV3(x, ksize, strides, pads, ceilMode)` |
| CPU 参考实现 | `torch.nn.functional.max_pool2d(x.to(float32), kernel, stride, padding, dilation=1, ceil_mode).to(ori_dtype)` |
| NPU 标杆 | `torch.nn.functional.max_pool2d(x_npu, kernel, stride, padding, dilation=1, ceil_mode)` |

## 测试配置

```python
SUPPORTED_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
# bfloat16 仅 ascend910b 及以上支持

TEST_SHAPES = [
    # 极小 shape（kernel launch 开销主导）
    ("Tiny",   "1x1x4x4 k2s2",       (1, 1, 4, 4)),
    ("Tiny",   "1x1x5x5 k2s2 ceil",  (1, 1, 5, 5)),
    ("Tiny",   "1x1x4x4 k3s2 p1",    (1, 1, 4, 4)),
    # 小 shape
    ("Small",  "1x2x6x6 k3s1",       (1, 2, 6, 6)),
    ("Small",  "1x3x8x8 k2s2",       (1, 3, 8, 8)),
    ("Small",  "1x3x7x7 k1s1",       (1, 3, 7, 7)),
    ("Small",  "1x1x6x6 k2s3",       (1, 1, 6, 6)),
    ("Small",  "2x4x10x10 k2s2",     (2, 4, 10, 10)),
    ("Small",  "1x2x9x9 k3s3",       (1, 2, 9, 9)),
    # 中 shape（典型生产场景）
    ("Medium", "2x8x14x14 k3s2",     (2, 8, 14, 14)),
    ("Medium", "1x1x10x10 k5s1",     (1, 1, 10, 10)),
    ("Medium", "2x4x7x7 k3s2",       (2, 4, 7, 7)),
    ("Medium", "2x6x9x9 k3s2 p1",    (2, 6, 9, 9)),
    # 大 shape（访存带宽主导）
    ("Large",  "4x16x32x32 k2s2",    (4, 16, 32, 32)),
    ("Large",  "1x64x56x56 k3s2 p1", (1, 64, 56, 56)),
    ("Large",  "1x128x16x16 k4s4",   (1, 128, 16, 16)),
    # 生产 shape（模型典型场景）
    ("Prod",   "8x32x64x64 k2s2",    (8, 32, 64, 64)),
    ("Prod",   "1x128x112x112 k2s2", (1, 128, 112, 112)),
]

GENERAL_SHAPES = [
    # 边界测试
    ("Boundary", "1x1 kernel",        (1, 3, 7, 7)),   # k1s1 → identity
    ("Boundary", "stride > kernel",   (1, 1, 12, 12)),  # s4 > k2
    ("Boundary", "all positive",      (2, 4, 10, 10)),  # range [1, 100]
    ("Boundary", "all negative",      (1, 2, 9, 9)),    # range [-100, -1]
    ("Boundary", "empty tensor",      (1, 1, 0, 2)),
    # 边界 padding 组合
    ("Padding",  "full pad k3s2",     (1, 1, 4, 4)),   # pad [1,1,1,1]
    ("Padding",  "asymmetric pad",    (1, 3, 15, 15)),  # pad [1,0,2,0]
    ("Padding",  "1x1+pad identity",  (2, 3, 8, 8)),   # k1s1 pad1
    # ceil_mode 组合
    ("Ceil",     "ceil+pad combo",    (1, 1, 5, 5)),   # k3s2 p[1,0,1,0] ceil
    ("Ceil",     "fp16 ceil+pad",     (2, 8, 11, 11)),  # k3s2 p1 ceil
    # 大 kernel 窗口
    ("Kernel",   "large kernel 5x5",  (1, 1, 10, 10)),  # k5s1
    ("Kernel",   "large kernel k6s2", (1, 1, 8, 8)),    # k6s2
    # dtype 专用
    ("DType",    "bf16 ceil+pad",     (2, 6, 9, 9)),   # k3s2 p1 ceil bf16
    ("DType",    "bf16 global pool",  (2, 32, 64, 64)), # k2s2 bf16
]
```

用例总数 = (18 TEST_SHAPES + 14 GENERAL_SHAPES) × 3 dtypes = **96 理论用例**（排除平台限制后实际有效 ~60+）

## 典型用例

| # | 类别 | Shape | DType | Kernel | Stride | Pads | ceilMode |
|---|------|-------|-------|--------|--------|------|----------|
| 1 | Tiny | [1,1,4,4] | fp32 | 2×2 | 2×2 | 0 | 0 |
| 2 | Tiny | [1,1,5,5] | fp32 | 2×2 | 2×2 | 0 | 1 |
| 3 | Tiny | [1,1,4,4] | fp32 | 3×3 | 2×2 | 1 | 0 |
| 4 | Small | [1,2,6,6] | fp16 | 3×3 | 1×1 | 0 | 0 |
| 5 | Small | [1,3,8,8] | fp16 | 2×2 | 2×2 | 0 | 0 |
| 6 | Small | [1,3,7,7] | fp32 | 1×1 | 1×1 | 0 | 0 |
| 7 | Small | [1,1,6,6] | fp32 | 2×2 | 3×3 | 0 | 0 |
| 8 | Small | [2,4,10,10] | fp32 | 2×2 | 2×2 | 0 | 0 |
| 9 | Small | [1,2,9,9] | fp32 | 3×3 | 3×3 | 0 | 0 |
| 10 | Medium | [2,8,14,14] | fp16 | 3×3 | 2×2 | 0 | 0 |
| 11 | Medium | [1,1,10,10] | fp32 | 5×5 | 1×1 | 0 | 0 |
| 12 | Medium | [2,4,7,7] | bf16 | 3×3 | 2×2 | 0 | 0 |
| 13 | Medium | [2,6,9,9] | bf16 | 3×3 | 2×2 | 1 | 1 |
| 14 | Large | [4,16,32,32] | fp16 | 2×2 | 2×2 | 0 | 0 |
| 15 | Large | [1,64,56,56] | fp32 | 3×3 | 2×2 | 1 | 0 |
| 16 | Large | [1,128,16,16] | fp32 | 4×4 | 4×4 | 0 | 0 |
| 17 | Prod | [8,32,64,64] | bf16 | 2×2 | 2×2 | 0 | 0 |
| 18 | Prod | [1,128,112,112] | fp16 | 2×2 | 2×2 | 0 | 0 |

## 泛化用例

| # | 类别 | Shape | DType | Kernel | Stride | Pads | ceilMode | 测试目的 |
|---|------|-------|-------|--------|--------|------|----------|---------|
| G1 | Boundary | [1,3,7,7] | fp32 | 1×1 | 1×1 | 0 | 0 | 恒等映射 |
| G2 | Boundary | [1,1,12,12] | fp32 | 2×2 | 4×4 | 0 | 0 | stride极端值 |
| G3 | Boundary | [2,4,10,10] | fp32 | 2×2 | 2×2 | 0 | 0 | 全正值 |
| G4 | Boundary | [1,2,9,9] | fp32 | 3×3 | 3×3 | 0 | 0 | 全负值 |
| G5 | Padding | [1,1,4,4] | fp32 | 3×3 | 2×2 | [1,1,1,1] | 0 | 全padding |
| G6 | Padding | [1,3,15,15] | fp16 | 3×3 | 2×2 | [1,0,2,0] | 0 | 非对称pad |
| G7 | Padding | [2,3,8,8] | fp16 | 1×1 | 1×1 | [1,1,1,1] | 0 | 恒等+pad |
| G8 | Ceil | [1,1,5,5] | fp32 | 3×3 | 2×2 | [1,0,1,0] | 1 | ceil+pad组合 |
| G9 | Ceil | [2,8,11,11] | fp16 | 3×3 | 2×2 | [1,1,1,1] | 1 | fp16 ceil+pad |
| G10 | Kernel | [1,1,10,10] | fp32 | 5×5 | 1×1 | 0 | 0 | 大kernel |
| G11 | Kernel | [1,1,8,8] | fp16 | 6×6 | 2×2 | 0 | 0 | kernel>输入一半 |
| G12 | DType | [2,6,9,9] | bf16 | 3×3 | 2×2 | [1,1,1,1] | 1 | bf16 ceil+pad |
| G13 | DType | [2,32,64,64] | bf16 | 2×2 | 2×2 | 0 | 0 | bf16大shape |
| G14 | Error | [1,1,4,4] | float64 | 2×2 | 2×2 | 0 | 0 | 非法dtype(double) |
| G15 | Error | [1,1,4,4] | int32 | 2×2 | 2×2 | 0 | 0 | 非法dtype(int32) |
| G16 | Error | [1,1,4,4] | fp32 | — | — | — | — | `nullptr` x |
| G17 | Error | [1,1,4,4] | fp32 | — | — | — | — | `nullptr` `ksize` |
| G18 | Error | [1,1,4,4] | fp32+fp16 | 2×2 | 2×2 | 0 | 0 | dtype不匹配 |

## 使用说明

本用例文档同时供以下 skill 消费：

- **精度评估** (`ascendc-operator-precision-eval`): 遍历 `TEST_SHAPES` + `GENERAL_SHAPES`，每个 shape 遍历全部 `SUPPORTED_DTYPES`
- **性能评测** (`ascendc-operator-performance-eval`): 从 `TEST_SHAPES` 选取代表性 shape（小/中/大/生产），每个 shape 遍历全部 dtype
