算子配置
1. x1 x2 dtype: fp8 e4m3 fp8 e5m2
2. x1_scale :fp8 e8m0
3. x2_scale :fp8 e8m0 
4. y :fp8
5. y_scale :fp8 e8m0
6. format :NZ
7. 全载/非全载
8. 带bias/不带bias
9. 转置组合：FT FF TT TF
10. 激活方式: gelu_tanh/gelu_erf
11. 量化算法:0(OCP)/1(cuBLAS)

UT 要求：
1. 功能用例：通路功能，覆盖不同功能，4条用例个数
2. 资料用例：demo调用
3. 异常用例：
    异常场景：nullptr，shape异常，dtype异常，format异常和空tensor异常
    （覆盖四种调用方式，aclnn直调（推荐），torch接口，静态图模式，动态图模式），每类五条

---

## UT 实现覆盖

### 文件结构
```
tests/ut/
├── CMakeLists.txt
├── op_host/
│   ├── CMakeLists.txt
│   ├── test_aclnn_quant_matmul_activation_quant.cpp          # 31条ACLNN直调用例
│   ├── test_quant_matmul_activation_quant_infershape.cpp     # 3条InferShape用例
│   └── test_quant_matmul_activation_quant_tiling.cpp         # 4条tiling用例
└── op_kernel/
    ├── CMakeLists.txt
    ├── test_quant_matmul_activation_quant.cpp                # 2条kernel用例
    └── quant_matmul_activation_quant_data/
        ├── gen_data.py                                       # 测试数据生成
        └── compare_data.py                                   # 输出比对
```

### 用例覆盖 (共40条)

**功能用例 (4条)** — aclnn直调
| 用例 | 转置 | bias | 激活 | 量化 | dtype |
|------|------|------|------|------|-------|
| func_case1 | FF | 无 | gelu_tanh | OCP(0) | E4M3FN |
| func_case2 | FT | 有 | gelu_erf | cuBLAS(1) | E4M3FN |
| func_case3 | TF | 无 | gelu_tanh | OCP(0) | E5M2 |
| func_case4 | TT | 有 | gelu_erf | cuBLAS(1) | E5M2 |

**资料用例 (1条)**
- demo_case: 对齐文档示例 (E4M3FN + transposeX2 + gelu_tanh + OCP)

**异常用例 (25条)** — aclnn直调，每类5条
| 类别 | 覆盖点 |
|------|--------|
| nullptr | x1空、x2空、x1Scale空、x2Scale空、yOut空 |
| shape异常 | K维不匹配、x1不足2D、x1超6D、x2 NZ存储shape不匹配、输出shape不匹配 |
| dtype异常 | x1错、x2错、x1Scale错、yOut与x1不一致、yScale错 |
| format异常 | x1非ND、x2非NZ、x1Scale非ND、x2Scale非ND、yOut非ND |
| 空tensor | x1含0维、x2含0维、x1Scale含0维、x2Scale含0维、输出含0维 |

**Kernel用例 (2条)** — 仅在`__CCE_KT_TEST__`下运行
| 用例 | 转置 | bias |
|------|------|------|
| kernel_basic | FF (A_TRANS=0, B_TRANS=0) | 无 |
| kernel_transposeX2 | FT (A_TRANS=0, B_TRANS=1) | 有 |

**InferShape用例 (3条)** — 测试形状推导注册及基本通路
| 用例 | 场景 |
|------|------|
| basic_ff_nobias_e4m3 | FF + nobias + E4M3FN + NZ格式x2 |
| transpose_x2_bias_e5m2 | FT + bias + E5M2 + gelu_erf + cuBLAS |
| batch_3d | 3D batch维度 + ND格式x2 |

**Tiling用例 (4条)** — 直接测试tiling函数，使用`TilingContextFaker`
| 用例 | 场景 | 期望结果 |
|------|------|----------|
| tiling_basic_ff | FF + nobias + E4M3FN + gelu_tanh + OCP | SUCCESS |
| tiling_ft_bias | FT + bias + E4M3FN + gelu_erf + cuBLAS | SUCCESS |
| tiling_failed_kmismatch | K维不匹配 | FAILED |
| tiling_failed_dtype | x1用FLOAT16 (不支持) | FAILED |

### 已覆盖的算子配置
- [x] dtype: E4M3FN / E5M2
- [x] x1_scale / x2_scale: E8M0
- [x] format: x1 ND, x2 NZ (FRACTAL_NZ)
- [x] 转置组合: FF, FT, TF, TT
- [x] bias: 带 / 不带
- [x] 激活: gelu_tanh / gelu_erf
- [x] 量化算法: OCP(0) / cuBLAS(1)
- [ ] 全载/非全载 (待kernel运行时覆盖)

### 待补充
- torch接口、静态图模式、动态图模式的异常用例（当前仅覆盖aclnn直调）