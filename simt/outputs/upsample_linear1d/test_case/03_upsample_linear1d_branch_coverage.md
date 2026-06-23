# upsample_linear1d 白盒分支覆盖报告

## 1. TilingKey 覆盖

| TilingKey | 名称 | 代码路径 | dtype 覆盖 | 用例数 | 状态 |
|-----------|------|---------|-----------|--------|------|
| 0 | MODE_COPY | UpsampleLinear1dCopySimt (grid-stride copy) | bfloat16,float16,float32 | 15 | ✅ |
| 1 | MODE_INTERP | UpsampleLinear1dInterpSimt (线性插值) | bfloat16,float16,float32 | 15 | ✅ |

触发条件：
- TilingKey=0: `inputLength == outputLength`（tiling.cpp:185-188）
- TilingKey=1: `inputLength != outputLength`

覆盖率: 2/2 = 100%

## 2. 索引宽度覆盖

无索引宽度分支定义。kernel 使用 uint64_t 索引，无 INT32_MAX 边界检查。

## 3. 业务逻辑分支覆盖

### 3.1 ComputeRwidthAndOffset 分支（tiling.cpp:114-139）

| 分支 | 描述 | 触发条件 | dtype 覆盖 | 用例数 | 状态 |
|------|------|---------|-----------|--------|------|
| align_true_gt1 | alignCorners=True, outputSize>1 → rwidth=(L-1)/(outputSize-1), srcOffset=0 | alignCorners=True, outputLength>1 | bfloat16,float16,float32 | 15 | ✅ |
| align_true_eq1 | alignCorners=True, outputSize==1 → rwidth=0, srcOffset=0 (避免除零) | alignCorners=True, outputLength==1 | bfloat16,float16,float32 | 15 | ✅ |
| align_false_scales_pos | alignCorners=False, scales>0 → rwidth=1/scales, srcOffset=rwidth*0.5-0.5 | alignCorners=False, scales>0 | bfloat16,float16,float32 | 15 | ✅ |
| align_false_scales_neg | alignCorners=False, scales<=0 → rwidth=L/outputSize, srcOffset=rwidth*0.5-0.5 | alignCorners=False, scales<=0 | bfloat16,float16,float32 | 15 | ✅ |

覆盖率: 4/4 = 100%

### 3.2 Kernel 内分支（simt.h:83-89）

| 分支 | 描述 | 触发条件 | dtype 覆盖 | 用例数 | 状态 |
|------|------|---------|-----------|--------|------|
| srcidx_clamp | srcIdx<0 → clamp到0 (simt.h:83-85) | alignCorners=False, srcOffset<0 (rwidth<1) | bfloat16,float16,float32 | 15 | ✅ |
| edge_pixel_dup | 末端像素复制: w1==L-1 → w1p=0 (simt.h:89) | 插值到达输入末端 | bfloat16,float16,float32 | 15 | ✅ |

覆盖率: 2/2 = 100%

**注**: srcidx_clamp 和 align_false_scales_pos 在相同输入条件下触发（scale=2.0→rwidth=0.5→srcOffset=-0.25），但分别覆盖 kernel 内的不同代码分支。

业务逻辑总覆盖率: 6/6 = 100%

## 4. dtype 覆盖统计

| dtype | 用例数 | 值域覆盖 |
|-------|--------|---------|
| float32 | 48 | normal(-1,1), inf, nan, boundary(0,10) |
| float16 | 44 | normal(-1,1), inf, nan, boundary(0,65504) |
| bfloat16 | 43 | normal(-1,1), inf, nan |

所有分支均覆盖 3 种 dtype 组合（与 SE 文档 5.7 章节一致）。

## 5. 汇总

| 维度 | 总数 | 已覆盖 | 覆盖率 |
|------|------|--------|--------|
| TilingKey | 2 | 2 | 100% |
| ComputeRwidthAndOffset | 4 | 4 | 100% |
| Kernel 内分支 | 2 | 2 | 100% |
| 业务逻辑合计 | 6 | 6 | 100% |
| **白盒用例总数** | **135** | | |

## 6. 特殊用例补充（generate_special_cases）

额外 15 条特殊用例覆盖：
- alignCorners=True/False 组合
- scale=1.0（identity，tk_copy）
- scale=2.0（upsampling，tk_interp）
- scale=0.5（downsampling）
- output_size=1（最小输出，rwidth=0）
- L==outputSize（直接复制）
- 小L=2（末端像素复制突出）
- inf/nan 值域传播
- float16 boundary 值域
- 语音上采样大 shape