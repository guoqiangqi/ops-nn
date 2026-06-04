# Conv2D 算子

标准 2D 卷积算子，基于 Ascend C Cube 单元实现。

## 算子概述

| 项目 | 内容 |
|-----|------|
| 算子名称 | conv2d |
| 功能 | 标准 2D 卷积（Im2Col + 矩阵乘法） |
| 支持数据类型 | FP32（输入、权重、输出） |
| 目标芯片 | Ascend950 (dav-3510 / arch35) |
| 调用方式 | Kernel 直调 (`<<<>>>`) |
| 计算单元 | Cube（矩阵乘单元） |

## 数学公式

```
输入:
  x     - shape=[N, Ci, Hi, Wi], dtype=FP32, layout=NCHW
  filter - shape=[Co, Ci, Kh, Kw], dtype=FP32, layout=NCHW

输出:
  y     - shape=[N, Co, Ho, Wo], dtype=FP32, layout=NCHW

卷积公式:
  y[n, co, ho, wo] = Σ_{ci=0}^{Ci} Σ_{kh=0}^{Kh} Σ_{kw=0}^{Kw}
                     x[n, ci, ho*strideH + kh*dilationH - padTop,
                        wo*strideW + kw*dilationW - padLeft] *
                     filter[co, ci, kh, kw]

输出尺寸:
  Ho = (Hi + padTop + padBottom - dilationH*(Kh-1) - 1) / strideH + 1
  Wo = (Wi + padLeft + padRight - dilationW*(Kw-1) - 1) / strideW + 1

Im2Col 变换:
  A (M × K) × B (K × N) = C (M × N)
  
  其中:
  M = Ho × Wo (输出空间位置数)
  K = Ci × Kh × Kw (卷积核展开维度)
  N = Co (输出通道数)
```

## API 映射表

### 数据搬运 API

| 数学操作 | 对应 API | 关键参数 | 数据布局 |
|---------|---------|---------|---------|
| Fmap GM→L1 (NCHW→NZ) | `DataCopy(Dn2NzParams)` | dnNum=1, nValue=Hi×Wi, dValue=Ci | NCHW → NZ |
| Weight GM→L1 (NCHW→NZ) | `DataCopy(Dn2NzParams)` | dnNum=Co, nValue=Kh×Kw, dValue=Ci | NCHW → NZ |
| Fmap L1→L0 (Im2Col) | `LoadData(LoadData3DParamsV2)` | padList, l1H/l1W, filterH/W, strideH/W | NZ → NZ |
| Weight L1→L0 | `LoadData(LoadData2DParamsV2)` | mStartPosition, kStartPosition, mStep, kStep | NZ → NZ |

### 矩阵计算 API

| 数学操作 | 对应 API | 关键参数 | 数据布局 |
|---------|---------|---------|---------|
| 矩阵乘累加 | `Mmad` | m, n, k, cmatrixInitVal | AL0 × BL0 → CL0 |
| 结果输出 | `Fixpipe(FixpipeParamsArch3510)` | mSize, nSize, quantPre=NoQuant | CL0 → GM |

### Buffer 管理 API

| 用途 | API | 说明 |
|-----|-----|------|
| 双缓冲管理 | `TQue<TPosition, DEPTH>` | 支持 L1/L0 PingPong |
| 队列操作 | `EnQue/DeQue/AllocTensor/FreeTensor` | 自动同步 |

## 编译运行指南

### 环境要求

- CANN Toolkit 9.0.0+
- Ascend C 编译器 (bisheng/ccec)
- 目标架构: dav-3510 (Ascend950)

### 编译步骤

```bash
# 生成测试数据
python3 scripts/gen_data.py --output_dir .

# 编译
mkdir -p build && cd build
cmake ..
make -j
cd ..
```

### 运行命令

```bash
./build/conv2d <batch> <cin> <hi> <wi> <cout> <kh> <kw> \
               <stride_h> <stride_w> <dilation_h> <dilation_w> \
               <pad_top> <pad_bottom> <pad_left> <pad_right> \
               <core_num> <input_dir> <output_dir> <test_name>

# 示例：ResNet50 首层
./build/conv2d 1 3 224 224 64 7 7 2 2 1 1 3 3 3 3 20 ./input ./output resnet50_first
```

### 一键运行

```bash
bash scripts/run.sh
```

## 测试结果

### ResNet50 首层验证

| 项目 | 值 |
|-----|-----|
| 输入 Shape | [1, 3, 224, 224] |
| 输出 Shape | [1, 64, 112, 112] |
| 卷积参数 | Kh=7, Kw=7, stride=2, pad=3, dilation=1 |
| 输出元素数 | 802,816 |
| max|diff| | 0.000000 |
| mean|diff| | 0.000000 |
| pass_rate | 100.00% |
| 精度标准 | rtol=atol=1e-4 |

**验证状态**: ✅ PASS

### Tiling 参数

| 参数 | 值 | 说明 |
|-----|-----|------|
| core_num | 20 | 使用核数 |
| singleCoreM | 640 | 单核处理 M 量 |
| mAL1 | 640 | Fmap 全载 L1 |
| mL0 | 512 | L0 M 方向切分 |
| kL0 | 32 | L0 K 方向切分 |
| nL0 | 64 | L0 N 方向切分 |
| nBL1 | 16 | Weight L1 N 方向切分 |
| TilingKey | 0x108 | 模板参数编码 |

## 已知限制

### 首版限制

| 限制项 | 说明 | 后续版本计划 |
|--------|------|-------------|
| 数据类型 | 仅支持 FP32 | V1.2 支持 FP16/BF16 |
| Bias | 不支持 bias 输入 | V1.2 支持 bias |
| OutputOrder | 固定 M_MODE | V1.x 支持 HW_MODE |
| L0 PingPong | 关闭双缓冲 | V1.1 开启性能优化 |
| 多 batch | 仅支持 batch=1 | V1.2 支持多 batch |

### 硬件约束

| 约束项 | 值 | 处理方式 |
|--------|-----|----------|
| Dn2Nz dstNzC0Stride 上限 | nBL1×Kh×Kw ≤ 512 | Tiling 中限制 |
| Load3D mValue 越界 | posM+mValue ≤ maxLocalM | Kernel 钳制 |
| Mmad m 参数 | m ≥ M0(=16) | 对齐处理 |
| nL0 上限 | nL0 ≤ 64 | Tiling 中限制 |

## 文件结构

```
conv2d/
├── conv2d.asc              # Kernel 入口 + Host main
├── op_kernel/
│   └── conv2d_kernel.h     # Kernel 模板类实现
├── op_host/
│   ├── conv2d_tiling_data.h # TilingData 结构定义
│   ├── conv2d_tiling.h      # Tiling API 声明
│   └── conv2d_tiling.cpp    # Tiling 计算实现
├── scripts/
│   ├── gen_data.py          # PyTorch golden 数据生成
│   ├── verify_result.py     # 精度比对脚本
│   └── run.sh               # 一键编译运行脚本
├── docs/
│   ├── DESIGN.md            # 技术设计文档
│   ├── PLAN.md              # 开发计划文档
│   └── develop-memory.md    # 实战踩坑总结
├── CMakeLists.txt           # 构建配置
├── data_utils.h             # 数据读写工具
└── README.md                # 本文件
```

## 参考资料

| 资源 | 路径 | 说明 |
|-----|------|------|
| 技术设计 | docs/DESIGN.md | 详细数据流和 API 映射 |
| 开发计划 | docs/PLAN.md | 阶段进度和测试结果 |
| 踩坑总结 | docs/develop-memory.md | 实战问题记录 |
| 审查报告 | docs/REVIEW.md | 代码质量评估 |

---

**版本**: V1.0  
**更新日期**: 2026-04-23  
**状态**: 功能验证通过，精度 100%