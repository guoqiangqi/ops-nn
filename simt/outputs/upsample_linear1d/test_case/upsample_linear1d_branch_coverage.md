# upsample_linear1d 白盒分支覆盖报告

## 1. TilingKey 覆盖

| TilingKey | 名称 | dtype 覆盖 | 用例数 | 状态 |
|-----------|------|-----------|--------|------|
| 0 | MODE_COPY | bfloat16,float16,float32 | 15 | ✅ |
| 1 | MODE_INTERP | bfloat16,float16,float32 | 15 | ✅ |

覆盖率: 2/2 = 100%

## 2. 索引宽度覆盖

无索引宽度分支定义

## 3. 业务逻辑分支覆盖

| 分支 | 描述 | dtype 覆盖 | 用例数 | 状态 |
|------|------|-----------|--------|------|
| align_true_gt1 | alignCorners=True, outputSize>1 → rwidth=(L-1)/(outputSize-1), srcOffset=0 | bfloat16,float16,float32 | 15 | ✅ |
| align_true_eq1 | alignCorners=True, outputSize==1 → rwidth=0, srcOffset=0 (避免除零) | bfloat16,float16,float32 | 15 | ✅ |
| align_false_scales_pos | alignCorners=False, scales>0 → rwidth=1/scales, srcOffset=rwidth*0.5-0.5 | bfloat16,float16,float32 | 15 | ✅ |
| align_false_scales_neg | alignCorners=False, scales<=0 → rwidth=L/outputSize, srcOffset=rwidth*0.5-0.5 | bfloat16,float16,float32 | 15 | ✅ |
| srcidx_clamp | srcIdx<0 → clamp to 0 (alignCorners=False, srcOffset<0, rwidth<1) | bfloat16,float16,float32 | 15 | ✅ |
| edge_pixel_dup | 末端像素复制: w1==L-1 → w1p=0 (boundary interpolation) | bfloat16,float16,float32 | 15 | ✅ |

覆盖率: 6/6 = 100%

## 4. 汇总

| 维度 | 总数 | 已覆盖 | 覆盖率 |
|------|------|--------|--------|
| TilingKey | 2 | 2 | 100% |
| 业务逻辑 | 6 | 6 | 100% |
| **白盒用例总数** | **135** | | |
