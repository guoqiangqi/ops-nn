# 算子开发完整流程

```
1. 环境准备
   - 安装 CANN 开发套件
   - source set_env.sh

2. 设计 Tiling 策略
   - 确定数据如何在多核间和核内划分

3. 实现 Kernel（Device 代码）
   - 编写 .asc 文件，包含 __global__ __aicore__ 核函数
   - 实现 CopyIn → Compute → CopyOut 流水线
   - 选择 Pipe 式编程或静态 Tensor 编程
   - 处理流水线阶段间同步

4. 实现 Tiling（Host 代码）
   - 编写 Tiling 函数计算 tiling 参数
   - 封装为 TilingData 结构体传给 Device

5. 编译
   - CMake 集成：find_package(ASC)
   - 设置目标 NPU 架构：--npu-arch=dav-XXXX
   - 选择运行模式：npu / cpu / sim

6. 调试（CPU 域）
   - cmake -DCMAKE_ASC_RUN_MODE=cpu
   - gdb 调试、printf 打印
   - 验证功能正确性

7. 运行与 Profiling（NPU 域）
   - 在真实硬件上运行
   - msprof op 采集性能数据
   - 分析瓶颈（计算、访存、流水线）

8. 优化
   - Tiling 优化（负载均衡）
   - DoubleBuffer 重叠搬运与计算
   - 访存优化（对齐、大数据块搬运）
   - 向量计算优化（UB 融合、Counter 模式）
   - 迭代至性能目标达成

9. 部署
   - 适配 PyTorch/ONNX/TensorFlow 框架
   - 封装为算子库
   - 或使用 GE 图模式部署
```
