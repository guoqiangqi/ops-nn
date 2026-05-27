# Median 算子

## 功能介绍
Median 算子用于计算输入张量的中值，广泛应用于图像去噪、信号处理、数据统计分析等场景。
中值计算能够有效抑制脉冲噪声与椒盐噪声，同时保留数据边缘与细节信息。

## 接口形式
```c++
void MedianImpl(const float* input, float* output, int64_t num_elements);

参数说明
input：输入张量数据指针
output：输出中值结果指针
num_elements：输入元素总个数
实现结构
Host 端实现：median_host.cpp
API 接口层：median_api.cpp
Kernel 核函数：median_kernel.cpp（待实现 NPU 加速）
功能特性
支持任意长度一维数据中值计算
支持奇数 / 偶数元素个数处理
Host 端可独立运行验证结果
后续支持 NPU 硬件加速
约束与限制
当前仅支持 float 数据类型
当前仅支持一维数据计算
多维计算与动态形状将在后续版本支持