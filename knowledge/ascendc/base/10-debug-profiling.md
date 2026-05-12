# 调试与性能分析

## CPU 域孪生调试

- 相同的 kernel 代码在 CPU 上使用 GCC 编译运行，用于功能/精度调试
- 支持 gdb 单步调试、`printf` 数据打印
- 多进程调试（每个核一个子进程）
- 注意事项：`__aicore__`、`__global__`、`__gm__` 等内置关键字在 CPU 模式下定义为空，需注意函数签名冲突

## NPU 域上板调试

- **printf**：打印标量和字符串（SIMD 和 SIMT 均支持）
- **DumpTensor**：仅 SIMD，打印指定 Tensor 数据及元数据头
- **msSanitizer**：内存错误检测（越界、竞争、未初始化读取、同步错误）
- **msDebug**：仅 SIMD，全功能调试器（断点、变量/内存打印、单步、核切换、核 dump 分析）

## 性能分析（msprof）

### 上板 Profiling

`msprof op` 在真实 NPU 硬件上采集性能数据。输出文件：
- ArithmeticUtilization.csv：算力利用率
- L2Cache.csv：L2 缓存
- Memory.csv：内存带宽
- MemoryL0.csv：L0 内存
- MemoryUB.csv：UB 内存
- OpBasicInfo.csv：算子基本信息
- PipeUtilization.csv：流水线利用率
- ResourceConflictRatio.csv：资源冲突率
- visualize_data.bin：可视化数据

### 仿真 Profiling

`msprof op simulator` 无需硬件即可进行性能流水线仿真（仅 SIMD）。输出：
- trace.json（Chrome Trace Viewer/Perfetto 使用）
- visualize_data.bin（MindStudio Insight 使用）

### Roofline 分析

判断算子是**计算受限**（compute-bound）还是**访存受限**（memory-bound）。

### 指令流水线分析

指令级别的时间可视化，分析指令流水线效率。
