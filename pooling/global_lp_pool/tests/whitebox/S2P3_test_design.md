# GlobalLpPool 白盒测试设计

## 1. 输入概览
| 输入类别 | 是否提供 | 说明 |
|----------|----------|------|
| torch 接口 | 否 | 无 PyTorch API |
| tiling 代码 | 是 | P0: global_lp_pool_tiling_arch35.cpp |
| kernel 代码 | 是 | Pattern F (ASCENDC_TPL_SEL), 2 keys |
| 资料描述 | 是 | DESIGN.md, BUILD_AND_TEST.md |

## 2. 事实摘要
| 项目 | 结论 | 来源类别 | 类型 |
|------|------|----------|------|
| 输入 rank | 4D 或 5D | infershape | 约束 |
| dtype | bf16, fp16, fp32 | REG_OP | 约束 |
| p 值分支 | 1.0/2.0/通用, 3 路径 | kernel PreElewiseVf | 分支 |
| 空 tensor | EMPTY_A (usedCoreNum=0), EMPTY_R (identity 0.0f) | tiling + kernel | 分支 |
| tiling key | isEmptyTensor + isTailR, Pattern F (2 keys) | kernel dispatch | 分支 |
| R chunk 尾部清理 | ZeroRowTailVf | kernel | 实现 |
| VL 填充 | preIn +128B, tmpBuf +256B | tiling CalcBufferSizes | 实现 |

## 3. 代码路径全景

```
global_lp_pool (DAV_3510/arch35)
├── isEmptyA (A==0)
│   └── [P1 EMPTY_A] usedCoreNum=0 → 跳过 kernel
├── isEmptyR (R==0, A>0)
│   └── [P2 EMPTY_R] 输出 identity (0.0f) × aUb chunk
└── Normal (A>0, R>0, isTailR=1)
    ├── p == 1.0
    │   ├── dtype float    → [P3] Abs → ReduceSum → 直通
    │   └── dtype bf16/fp16 → [P4] Cast → Abs → ReduceSum → Cast
    ├── p == 2.0
    │   ├── dtype float    → [P5] Mul(x²) → ReduceSum → Sqrt
    │   └── dtype bf16/fp16 → [P6] Cast → Mul(x²) → ReduceSum → Sqrt → Cast
    └── p ∉ {1.0, 2.0}
        ├── dtype float    → [P7] Abs→Ln→Muls(p)→Exp → ReduceSum → Ln→Muls(1/p)→Exp
        └── dtype bf16/fp16 → [P8] Cast → Abs→Ln→Muls(p)→Exp → ReduceSum → Cast → Ln→Muls(1/p)→Exp → Cast
```

共 8 条路径，分为 5 个 group。

## 4. 测试分组

| Group | Tiling Key | 路径 | 路由维度 | 说明 |
|-------|-----------|------|---------|------|
| ? | ? |  | N/A |  |
| ? | ? |  | N/A |  |
| ? | ? |  | N/A |  |
| ? | ? |  | N/A |  |
| ? | ? |  | N/A |  |

## 5. 参数空间

| 参数 | 范围 | 来源 |
|------|------|------|
| A (batch×channel) | [1, 65536] | tiling UB budget |
| R (spatial dims) | [1, 65536] | tiling UB budget |
| p | [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0] | operator spec |
| dtype | bf16, fp16, fp32 | REG_OP |
| rank | 4, 5 | infershape |

## 6. 网络用例 (来自 S2P1_low_configs.json)

已采集 18 个真实网络 shape 配置，覆盖 ResNet/VGG/GoogLeNet/EfficientNet 等常见 backbone。
