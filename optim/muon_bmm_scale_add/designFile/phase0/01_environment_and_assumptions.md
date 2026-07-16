# MuonBmmScaleAdd Phase 0 环境与实现假设

## 当前环境

- CANN 环境：`/home/renzetao/Desktop/CANN/9.1.0/cann/set_env.sh`
- CANN 版本：9.1.0
- `ccec`/`bisheng`/`opc`：可用
- 设备驱动与 `npu-smi`：当前环境不可用
- 仓库构建 SoC：使用 `ascend950`；CANN API 中 `ASCEND950` 与 `ASCEND910_95` 为同一枚举值

## 用户确认的编码假设

2026-07-16 用户确认：代码阶段按每个 AIV 可用 256 KiB 本地空间实现，不以当前本机平台配置的
248 KiB 可见值阻塞编码；暂不要求本机编译通过，完整代码完成后再进行上板测试。

因此当前实现固定：

```text
accChunk  = 128 KiB  [0, 128 KiB)
biasChunk =  64 KiB  [128, 192 KiB)
outChunk  =  64 KiB  [192, 256 KiB)
```

## 后续上板必须验证

1. `KERNEL_TYPE_MIX_AIC_1_2` 下 AIC/AIV logical core 映射和实际 core 数。
2. AIV 256 KiB 本地地址范围是否可以完整声明、由 Fixpipe 写入并由 VF/MTE3 访问。
3. CrossCore mode、flag ID、AIV1 offset 和 credit/清零语义。
4. BF16 ND GM->L1->L0、MMAD、双 Fixpipe 窗口和所有 tail 参数。
5. 单份 L1、L0A/L0B ping-pong、单 L0C、AIV 单 buffer 的 Init/Run/End event 配平。
6. no-beta 编译产物、BF16 rounding、NaN/Inf 传播和最终精度阈值。

上述项目在上板前保持为验证项，但按用户决定不阻塞当前代码实现。
