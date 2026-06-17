# stride_add 白盒分支覆盖报告

## 1. TilingKey 覆盖

| TilingKey | 名称 | dtype 覆盖 | 用例数 | 状态 |
|-----------|------|-----------|--------|------|
| 0 | STRIDE_ADD_MODE_0 | bfloat16,float16,float32 | 112 | ✅ |

覆盖率: 1/1 = 100%

## 2. 索引宽度覆盖

| 模式 | 边界值 | dtype 覆盖 | 用例数 | 状态 |
|------|--------|-----------|--------|------|
| 32-bit | totalElements = 4294967295 | bfloat16,float16,float32 | 48 | ✅ |
| 64-bit | totalElements = 4294967296 | float16,float32 | 2 | ✅ |

覆盖率: 2/2 = 100%

## 3. 业务逻辑分支覆盖

| 分支 | 描述 | dtype 覆盖 | 用例数 | 状态 |
|------|------|-----------|--------|------|
| empty_tensor | totalElements=0(N=0 or H=0 or W=0)→needCoreNum=1,perCoreElements=0,kernel fast return | bfloat16,float16,float32 | 176 | ✅ |
| bf16_promotion | bf16→fp32→add→bf16 type promotion path(if constexpr bfloat16_t branch) | bfloat16 | 224 | ✅ |

覆盖率: 2/2 = 100%

## 4. 汇总

| 维度 | 总数 | 已覆盖 | 覆盖率 |
|------|------|--------|--------|
| TilingKey | 1 | 1 | 100% |
| 索引宽度 | 2 | 2 | 100% |
| 业务逻辑 | 2 | 2 | 100% |
| **白盒用例总数** | **591** | | |
