# DynamicHiF4Quant

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                             |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

基于 HiF4（HiFloat4）量化规范的动态量化算子，采用三层分层缩放架构（Block=64 + Sub-block=8 + Micro-block=4），对输入张量进行在线量化。

## 算子简介

**DynamicHiF4Quant** 继承自 DynamicMxQuant 算子架构，扩展为支持 HiF4 的三层缩放因子计算。对输入张量沿指定 axis 方向按 64 个元素为一组（Block），计算三层缩放因子 Ea/Eb/Ec，将输入值归一化后量化为 S1P2 格式的 HiFloat4 元素。

最终数值通过三层缩放因子组合计算：

```txt
final_value = element_value × Ec × Eb × Ea
```

| 层级 | 名称 | 元素数 | 缩放因子格式 | 位数 |
|------|------|--------|-------------|------|
| Level 0 | Block (Ea) | 64 | E6M2 (FP8) | 8 bit |
| Level 1 | Sub-block (Eb) | 8 | E1M0 | 1 bit |
| Level 2 | Micro-block (Ec) | 4 | E1M0 | 1 bit |

总位预算：4.5 bits/element（元素 4.0 + Block Scale 0.125 + Sub Scale 0.125 + Micro Scale 0.25）。

## 算子接口

### 图模式 IR

```cpp
REG_OP(DynamicHiF4Quant)
    .INPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
    .OUTPUT(y, TensorType({DT_HIFLOAT4}))
    .OUTPUT(scale, TensorType({DT_HIFLOAT4_SCALE}))
    .ATTR(axis, Int, -1)
    .ATTR(scale_alg, Int, 0)
    .OP_END_FACTORY_REG(DynamicHiF4Quant)
```

### Torch NPU API

```yaml
- func: npu_dynamic_hi_f4_quant(Tensor x, *, int axis=-1, int scale_alg=0) -> (Tensor, Tensor)
```

### aclnn 两段式接口

```cpp
aclnnStatus aclnnDynamicHiF4QuantGetWorkspaceSize(
    const aclTensor* x,           // 输入张量，支持 FP16/BF16
    int64_t axis,                 // 量化轴，取值 -1 或 -2
    int64_t scale_alg,            // Eb/Ec 阈值选择，0或1，默认0
    const aclTensor* y,           // 输出张量，HIFLOAT4 格式
    const aclTensor* scale,       // 输出缩放因子，HIFLOAT4_SCALE 格式
    uint64_t* workspaceSize,      // 输出 workspace 大小
    aclOpExecutor** executor      // 输出执行器
);

aclnnStatus aclnnDynamicHiF4Quant(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream
);
```

## 参数说明

| 参数名 | 输入/输出 | 数据类型 | 形状约束 | 说明 |
|--------|-----------|----------|---------|------|
| x | 输入 | FP16/BF16 | 2-7 维，量化轴需 64 倍数 | 输入张量 |
| axis | 输入 | INT64 | -1 或 -2 | 量化轴 |
| scale_alg | 输入 | INT64 | 0 或 1 | Eb/Ec 阈值选择，0:4/2，1:3.75/1.875 |
| y | 输出 | HIFLOAT4 | 与 x 相同 | S1P2 格式量化输出 |
| scale | 输出 | HIFLOAT4_SCALE | 见形状推导 | 三层缩放因子打包 |

### 输出形状推导

- `y.shape = x.shape`（S1P2 打包，每 2 个 4-bit 元素打包为 1 个 uint8）
- `rank(scale) = rank(x) + 1`，将 axis 那一维替换为 `ceil(dim / 64)`，末尾追加维 1

示例：

```txt
x.shape = [1024, 512], axis = -1
  → y.shape = [1024, 512]
  → scale.shape = [1024, 8, 1]

x.shape = [1024, 512], axis = -2
  → y.shape = [1024, 512]
  → scale.shape = [16, 512, 1]
```

## 约束说明

- 输入 x 的维度范围为 [2, 7]
- axis 仅支持 -1 和 -2
- axis = -1 时，输入 x 的尾轴（-1 轴）大小必须为 64 的倍数
- axis = -2 时，输入 x 的 -1 轴和 -2 轴大小都必须为 64 的倍数
- scale_alg 仅支持 0 和 1，默认 0
- 输出 y 为 HIFLOAT4 格式（S1P2），每 2 个 4-bit 元素打包为 1 个 uint8
- 输出 scale 为 HIFLOAT4_SCALE 格式，每 Block 4 字节（Ea + Eb + Ec 打包）

## 数据格式

### S1P2 元素格式（4-bit）

`[S][P][M][M]` — 符号位 + 1 位位置位 + 2 位尾数

| P 值 | 数值类型 | 隐式前导位 | 表示 |
|------|---------|-----------|------|
| P=1 | Normal | 1 | 1.M, 指数 2^0 |
| P=0 | Subnormal | 0 | 0.M, 固定指数 |

解码公式：`value = (-1)^S × (P + M × 0.25)`

编码表（非负值）：

| 十六进制 | 数值 | 十六进制 | 数值 |
|:---:|:---:|:---:|:---:|
| 0x0 | +0.0 | 0x4 | +1.0 |
| 0x1 | +0.25 | 0x5 | +1.25 |
| 0x2 | +0.50 | 0x6 | +1.5 |
| 0x3 | +0.75 | 0x7 | +1.75 |

### E6M2 格式（8-bit Block Scale Ea）

`[E5 E4 E3 E2 E1 E0][M1 M0]` — 6 位指数 + 2 位尾数

```txt
value = (1 + M × 0.25) × 2^(E - 48)
```

- E ∈ [0, 63]，实际指数 = E - 48
- M ∈ [0, 2]（M=3 为 NaN: 0xFF）
- 范围：1.00×2⁻⁴⁸ ~ 1.50×2¹⁵

### Scale 打包布局（每 Block 4 字节）

| 字节 | 内容 |
|------|------|
| Byte 0 | Block Scale (Ea, E6M2, 8-bit) |
| Byte 1 | Sub-block Scales (Eb, 8×1-bit packed) |
| Byte 2-3 | Micro-block Scales (Ec, 16×1-bit packed) |

## 量化算法流程

```txt
输入 V64 (64个BF16数值)
  │
  ├─ Vmax16: 相邻4元素取绝对值最大 → 16个值
  │
  ├─ Vmax8: 相邻2个Vmax16取最大 → 8个值
  │
  ├─ Vmax: 8个Vmax8的最大值 → 1个值
  │
  ├─ Ea (E6M2): BF16 to E6M2 格式转换 → Block Scale
  │
  ├─ E6M2_REC: 2-bit M2 查表倒数 → BF16
  │
  ├─ Eb: Vmax8 × E6M2_REC >= 4 ? 1 : 0 → Sub-block Scale
  │
  ├─ Ec: Vmax16 × E6M2_REC × 2^-Eb >= 2 ? 1 : 0 → Micro-block Scale
  │
  ├─ Vin = V64 × E6M2_REC × 2^-Eb × 2^-Ec → 归一化输入
  │
  └─ S1P2: Vin_BF16 to S1P2, 溢出饱和 → 量化输出
```

## 代码结构

```txt
ops-nn/quant/dynamic_hi_f4_quant/
├── CMakeLists.txt                              # 编译配置
├── README.md                                   # 本文档
├── design/
│   └── DynamicHiF4Quant算子需求分析与设计说明书.md
├── docs/
│   └── aclnnDynamicHiF4Quant.md                # aclnn 接口文档
├── examples/
│   └── test_aclnn_dynamic_hi_f4_quant.cpp      # aclnn 调用示例
├── op_graph/
│   ├── CMakeLists.txt
│   └── dynamic_hi_f4_quant_proto.h             # 算子原型
├── op_host/
│   ├── dynamic_hi_f4_quant_def.cpp             # 算子定义（信息库）
│   ├── dynamic_hi_f4_quant_infershape.cpp      # 形状推导
│   ├── arch35/
│   │   ├── dynamic_hi_f4_quant_tiling_arch35.h # Tiling 头文件
│   │   └── dynamic_hi_f4_quant_tiling_arch35.cpp # Tiling 实现
│   └── config/
│       ├── dynamic_hi_f4_quant_binary.json     # 二进制配置
│       └── dynamic_hi_f4_quant_simplified_key.ini
├── op_kernel/
│   ├── dynamic_hi_f4_quant.cpp                 # Kernel 入口
│   └── arch35/
│       ├── dynamic_hi_f4_quant_struct.h        # 模板参数定义
│       ├── dynamic_hi_f4_quant_tilingdata.h    # TilingData 结构体
│       ├── dynamic_hi_f4_quant_tail_axis.h     # -1 轴量化模板
│       └── dynamic_hi_f4_quant_not_tail_axis.h # -2 轴量化模板
└── tests/
    └── ut/
        ├── op_host/
        │   ├── test_dynamic_hi_f4_quant_infershape.cpp
        │   └── test_dynamic_hi_f4_quant_tiling.cpp
        └── op_kernel/
            ├── test_dynamic_hi_f4_quant_apt.cpp
            └── dynamic_hi_f4_quant_data_utils.h
```

## 调用示例

```cpp
#include "aclnnop/aclnn_dynamic_hi_f4_quant.h"

// 1. 初始化 ACL
aclInit(nullptr);
aclrtSetDevice(deviceId);
aclrtCreateStream(&stream);

// 2. 创建输入/输出张量
// x: FP16, shape=[2, 128]
// y: HIFLOAT4, shape=[2, 128]
// scale: HIFLOAT4_SCALE, shape=[2, 2, 1]

// 3. 获取 workspace 大小
uint64_t workspaceSize = 0;
aclOpExecutor* executor;
aclnnDynamicHiF4QuantGetWorkspaceSize(x, -1, y, scale, &workspaceSize, &executor);

// 4. 分配 workspace 并执行
void* workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}
aclnnDynamicHiF4Quant(workspace, workspaceSize, executor, stream);
aclrtSynchronizeStream(stream);
```

## 参考信息

- 论文: https://arxiv.org/pdf/2602.11287
- 算子编程范式: AscendC regbase（David V121 芯片）
- 性能目标: 平均 IPC > 1.2
- 精度要求: 二进制一致
