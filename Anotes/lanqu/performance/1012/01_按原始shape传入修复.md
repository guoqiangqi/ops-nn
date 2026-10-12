# 01 按原始 shape 传入修复（不压缩，对齐 A3 基线接口口径）

日期：2026-10-12；同日因代码回退丢失修改，**重新应用并落盘**（本文件即重应用记录）。

## 1. 问题

msprof profile 融合算子时输入 shape 显示为压缩形态（M=1024 业务 shape）：

```
"3670016;14,96,224,16,64;86016;1024;14"     ← 修复前
```

而 A3 融合前基线单算子（ops-transformer gmm/grouped_matmul + vllm-ascend
dequant_situ_quant）的业务 shape 口径是：

```
Grouped_matmul:  x(M,3584) INT8 ND; weight(14,3584,6144) INT4 FRACTAL_NZ;
                 weight_scale_bx(14,1,6144) UINT64 NCL; group_list(14,) INT64;
                 x_scale(M,) FLOAT → y(M,6144) BF16 ND
DequantSituQuant: x(M,6144) BF16 ND → y(M,3072) INT8 + scale(M,) FLOAT
（M ∈ {1024, 21504, 25600, 516096, 512000}，K=3584，N=6144，E=14）
```

## 2. 根因

torch extension 默认经 `TensorWrapper` → `aclnn_common.h::PrepareTensorMeta`
创建 aclTensor，该函数对 **ND/NCL 基础格式张量把 storageDims 压平成
[元素总数]**：x (M,3584) → `[M×3584]`、deqScale (14,1,6144) → `[86016]`。
msprof 的 op 记录取的正是 storageDims，于是显示压缩形态。weight 不受影响
（FRACTAL_NZ 私有格式走真实 5D 分形存储形状）。

## 3. 修复内容（`torch_extension/csrc/grouped_matmul_situ_quant.cpp`）

1. 新增 `CreateAclTensorWithTrueStorage`：以**视图形状 = 存储形状 = 原始业务
   形状**手工创建 aclTensor；格式按维度映射（2D→ND、3D→NCL、4D→NCHW、
   5D→NCDHW，与 PrepareTensorMeta 同规则但存储形状不压平）。
2. `x`（ACL_INT8, (M,K) ND）、`deqScale`（ACL_UINT64, (E,1,N) NCL = 基线
   weight_scale_bx 口径）、`y`（ACL_INT8, (M,N/2) ND）改走该函数。
3. `per_token_scale` / `group_list` / `y_scale`（1D）保持 TensorWrapper
   （1D 无压缩，且为 ACLNN_CMD 提供设备锚点）；`weight` 保持
   `CreateInt4NzWeightTensor`（3D 逻辑视图 + 5D NZ 物理存储，与基线一致）。

## 4. 修复后 msprof 显示与基线口径对照

| 张量 | 修复前 | 修复后 | 基线口径 |
|---|---|---|---|
| x | `3670016` | `1024,3584` | (M,K) INT8 ND ✓ |
| weight | `14,96,224,16,64` | 不变 | (E,K,N) INT4 FRACTAL_NZ；5D=分形物理布局 (E, N/64=96块, K/16=224块, 块深16, 块宽64)，基线单算子同为 NZ，显示一致 |
| deqScale | `86016` | `14,1,6144` | weight_scale_bx (E,1,N) UINT64 NCL ✓ |
| y | （压平） | `1024,3072` | DequantSituQuant 输出 (M,N/2) INT8 ND ✓ |
| perTokenScale / groupList / yScale | `1024`/`14`/`1024` | 不变 | 1D |

全量形态（M=1024）：`1024,3584;14,96,224,16,64;14,1,6144;1024;14`。

## 5. 影响域说明

- **性能：零影响**（既不加速也不减速）。改的仅是 aclTensor 描述信息；
  内存契约不变（同基址、同总字节数），tiling 读视图形状（从未变过），
  kernel 收到的地址与参数完全相同。性能杠杆仍在：Blaze 模板逐 tile 握手、
  bf16 epilogue 无生产先例、段间结构——须分段实测裁决。
- **精度：零影响**（数值路径零改动）。
- **验证**：torch extension 为 JIT 编译，源码变更后自动重编（wheel 模式需
  重建 wheel）；重跑任意业务 shape + msprof 确认 Input Shapes 为未压缩形态。

## 6. 重新应用清单（2026-10-12 第二次应用）

```
matmul/grouped_matmul_situ_quant/torch_extension/csrc/grouped_matmul_situ_quant.cpp
    + CreateAclTensorWithTrueStorage（含口径注释）
    + xAcl/deqScaleAcl/yAcl 替换 xWrapper/deqScaleWrapper/yWrapper
Anotes/lanqu/performance/1012/README.md          （目录重建）
Anotes/lanqu/performance/1012/01_按原始shape传入修复.md （本文件）
```
