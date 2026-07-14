# Sleep

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |    √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- 接口功能：在当前执行流中插入设备侧可控延时片段。该算子通过 SIMT `clock()` 忙等待（busy-spin）实现精确的延时控制，语义与 CUDA `spin_kernel` / `torch.cuda._sleep` 一致。

- 实现方式：A5 (Ascend 950) 上使用 SIMT 编程模式，通过 `asc_vf_call` 启动单线程 SIMT VF，VF 内部调用 `clock()`（对标 CUDA `clock64()`）进行 elapsed-subtraction 循环。

- 计算公式：

  对于给定的时钟周期数 cycles，Sleep 算子执行以下计算：

  1. 获取当前 clock 计数器值作为起始时间：

     $$
     start = clock()
     $$

  2. 忙等待直到经过的 cycle 数达到指定值：

     $$
     while(clock() - start < cycles): spin
     $$

  3. 实际休眠时间（秒）与 clock 频率相关：

     $$
     t_{sleep} = \frac{cycles}{f_{clock}}
     $$

- 典型用途：
  - 性能测试中模拟计算延迟
  - 同步测试和时序控制
  - 基准测试中的延迟注入
  - Stream 异步/并发行为验证

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|--------|--------------|------|---------|---------|
| cycles | 输入 | 休眠的时钟周期数，必须为正整数（cycles > 0）。受 AICore 看门狗超时限制，A5 @1.65GHz 下最大约 1.782e12（~18 分钟）。 | INT64 | ND |

## 约束说明

- cycles 参数必须为正整数（cycles > 0）
- cycles 以单元素张量输入（aclTensor*，INT64，shape=(1,)）传入
- 该算子无输出张量
- 该算子使用忙等待机制，在休眠期间会占用 NPU 计算资源
- 仅支持 Ascend 950PR/Ascend 950DT (A5)
- AICore 默认执行超时时间为 18 分钟。A5 芯片主频 1.65GHz 下，cycles 最大值约 1.782e12。如需更长时间，用户可修改 AICore 超时配置。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn调用 | [test_aclnn_sleep](./examples/arch35/test_aclnn_sleep.cpp) | 通过[aclnnSleep](./docs/aclnnSleep.md)接口方式调用Sleep算子。 |
