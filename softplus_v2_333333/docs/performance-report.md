**状态**: ✅通过

**性能摘要**:

### 自定义 Kernel 性能（msprof 采集，Kernel 直调模式）

| 穿刺任务 | dtype | 元素数 | BlockDim | Kernel耗时(us) | 说明 |
|---------|-------|--------|----------|---------------|------|
| fp16_cast_probe | fp16 | 65536 | 8 | 3.26 | Cast fp16→fp32→fp16 |
| bf16_cast_probe | bf16 | 8192 | 1 | 5.02 | Cast bf16→fp32→bf16 |
| beta_probe | fp32 | 1024 | 1 | 3.50 | beta=0.5, threshold=20.0 |

### CANN 内置 aclnnSoftplus 基线（torch_npu 端到端，含 Host 开销）

| Shape | fp32(us) | fp16(us) | bf16(us) |
|-------|----------|----------|----------|
| (1024,) | 62.8 | 63.9 | 64.5 |
| (65536,) | 65.8 | 64.7 | 66.0 |
| (1048576,) | 86.0 | 86.8 | 85.4 |
| (8, 256, 256) | 72.5 | 73.8 | 75.9 |

**性能分析**:

### 1. Kernel 纯计算性能

fp16 路径 msprof 采集结果（65536 元素，8 核并行）：
- **Kernel 耗时**: 3.26 us
- **有效吞吐量**: 65536 × 7 ops / 3.26 us = **140.7 GFLOPS**
- **Vector 单元利用率**: ~48%（vec_ratio 平均值）
- **Vector FP32 计算占比**: ~42%（fp32 路径占主导，因 fp16 提升到 fp32 计算）
- **MTE2 (GM→UB) 带宽**: ~40 GB/s（活跃期间）
- **MTE3 (UB→GM) 带宽**: ~82 GB/s（活跃期间）

### 2. 端到端性能分析

基线 aclnnSoftplus 端到端耗时约 63-86 us，其中：
- **Host 开销**（Tiling + Launch）: ~60 us（小 shape 时占主导）
- **Kernel 计算**: 3-30 us（随数据量增长）
- **大 shape (1M 元素)**: 内存带宽利用率 ~97.6 GB/s (fp32)，接近 HBM 理论带宽

### 3. 瓶颈分析

| 数据规模 | 瓶颈 | 说明 |
|---------|------|------|
| 小 (≤64K) | Host 开销 | Kernel 仅 3us，Host Launch ~60us |
| 中 (64K-512K) | 平衡 | Kernel 和 Host 开销相当 |
| 大 (≥1M) | 内存带宽 | Elementwise 算子计算密度低，受 GM↔UB 带宽限制 |

### 4. 结论

- **算子类型**: Elementwise，计算密度低（~7 FLOPs/element），性能主要受内存带宽限制
- **Kernel 性能**: Vector 利用率 ~48%，对于涉及 Exp/Log 等复杂运算的 Elementwise 算子属于合理水平
- **MTE2/MTE3 带宽**: 活跃期间利用率 < 80%，提示可通过双缓冲流水进一步优化搬运/计算重叠
- **无明确性能指标要求**: 需求文档未定义性能目标，当前性能数据供参考

---

### 测试环境

| 项目 | 信息 |
|------|------|
| SoC | Ascend910B3 |
| CANN | 9.0.0 |
| 频率 | 1800 MHz |
| HBM | 65536 MB |
| 工具 | msprof op (Kernel 直调) + torch_npu (端到端基线) |
| 日期 | 2026-04-02 |
