# GroupedMatmulSituQuant：纯 MX 收口、流水掩盖与 M-tail 精度修复

> **2026-10-15 更正：**本文记录的 `baseM=64` 和 `INT8 + FP32 row scale`
> 属于对齐 A5 基线之前的阶段性方案，已被
> [a5_baseline_alignment.md](./a5_baseline_alignment.md) 取代。当前实现固定
> `baseM=256`，输出为 `E4M3 + E8M0`，并直接复用仓内 SituMxQuant arch35
> kernel。下文仅用于追溯定位过程，不应再作为当前接口或 tiling 结论。

日期：2026-10-14

## 1. 本轮结论

本轮按最新产品约束把算子收口为唯一输入组合：

```text
x      = MXFP8 E4M3
weight = MXFP4 E2M1
scaleA = FP8 E8M0
scaleB = FP8 E8M0
output = INT8 + FP32 row scale
```

`x=INT8`、packed INT4 weight、pre-expanded INT8 weight 及其 Stage-0 权重展开代码、测试、Torch helper
均已删除。OpDef 现在只有一组完全等长的 dtype/format 配置，因此也不会再触发
`ascendc_bin_param_build.py` 对 zipped 配置取下标时的 `list index out of range`。

针对当前唯一失败的 MX `mx_m_tail_baseM`，本轮没有继续改 Situ 数学，也没有再次猜测归约原语；
而是将问题隔离到 MX GMM tile 几何：旧代码把 S8S4 的 baseM 策略复用于 MX，case
`M=300, groups=[256,44], K=512, N=256` 会选 `baseM=256`，生成 `M256×N256` tile。
ops-tensor MX A8W4 的公开样例只覆盖 baseM 16/32，而已经通过且达到约 140 us 的 M=1024
业务 case 实际使用 baseM 64。因此本轮规则改为：

```text
totalM <= 16                     -> baseM 16
平均每 expert M <= 256           -> baseM 64
平均每 expert M > 256（prefill） -> baseM 256
```

这样 m-tail 从一个 M256 tile + 一个 M44 tile，改为 `4×M64 + M44`；M=1024 保持 M64，
21k/25k/512k 级 prefill 仍保持 M256。它是一个按组件已用 tile 几何收敛的通用规则，不是
硬编码 `M=300` 特判。当前机器没有 Ascend 950，故代码层面已修复、静态检查已通过，板端精度仍需
运行 regression suite 才能写成“已验证通过”。

本地已完成 `py_compile`、残留 INT 符号扫描和 `git diff --check`。完整仓库构建在当前 macOS
机器上未启动：系统 `/bin/bash` 是 3.2，而仓库 `build.sh` 第 15 行使用关联数组，入口直接报
`declare: -A: invalid option`；这不是本次算子代码的编译诊断。需要在配有 GNU Bash 4+ 和 CANN
Ascend 950 工具链的构建机执行下文构建命令。

## 2. 140 us 是否实现了流水掩盖

答案是：**Stage-1 内部实现了 AIV weight prologue 与 AIC MMAD 的流水掩盖；Stage-1 和 Stage-2
之间没有流水掩盖。**

当前一次 launch 使用 `KERNEL_TYPE_MIX_AIC_1_2`，一个 AIC 对应两个 AIV。ops-tensor
`GmmWeightQuantMxKernel` 的同一 tile 在两种核上走不同分支：

```text
AIV0/AIV1                                      AIC
---------                                      ---
FP4 weight GM -> UB                           x/scaleA GM -> L1
ScaleB GM -> UB
FP4 nibble -> FP8
FP8 weight + ScaleB -> L1
CrossCoreSetFlag(AIV_READY) ----------------> CrossCoreWaitFlag(AIV_READY)
                                               L1 -> L0, MX MMAD
CrossCoreWaitFlag(AIC_FREE) <--------------- CrossCoreSetFlag(AIC_FREE)
复用下一组 UB/L1 slot                           继续下一 K tile
```

组件内部有三层重叠：

1. AIV 内部用四个 GM→UB 输入槽和四个 FP8 输出槽，把 MTE2、vector 转换、MTE3→L1 交叠；
2. weight/scale 的 L1 使用 ping/pong，AIC 消费一槽时 AIV 准备下一槽；
3. AIV 发 `AIV_READY`，AIC 消费后发 `AIC_FREE` credit，允许下一批覆盖旧槽。

这解释了 profiler 中 `cube=103.77 us`、`vector=90.38 us`，但端到端约 140 us：两个 engine
时间不是串行相加，Stage-1 时间轴存在重叠。不过 GMM 将完整 BF16 `(M,N)` 写到 GM 后，入口执行
`AscendC::SyncAll()`；只有全部 GMM tile 可见后，Stage-2 AIV 才逐行做 Situ/absmax/量化。因此：

- 不能用 `103.77 + 90.38` 估算总耗时；
- 也不能简单说总耗时应等于 `max(103.77,90.38)`；
- 140 us 还包含 launch、跨核等待、全核 barrier、BF16 GM 中间结果和 Stage-2。

若要量化“掩盖了多少”，应看 msprof timeline 中同一 Stage-1 时间窗的 AIC/AIV activity，而不是只看
engine 汇总值。结构上能确认有流水，精确 overlap 百分比不能仅由三个汇总数字反推。

## 3. 为什么前面 INT 精度修改一直没有解决

历史上三个 INT 失败是 `empty_experts`、`m_tail_baseM`、`linear_beta_off`。前面依次尝试过：

- 调整末 expert/single-tile 调度；
- 恢复额外一次 `WholeReduceMax`；
- 改 Tanh/Sigmoid 的临时区和计算顺序；
- 比较 packed INT4 与 pre-expanded INT8。

板端结果否定了前两个假设：packed 与 pre-expanded 在相同 case 同错，证明 INT4 解包不是根因；
额外归约和末 tile workaround 也没有改变失败集合。之后仓内维护版证据表明 Situ 应只保留
`ComputeReduceMax` 内部的最终 `WholeReduceMax`，额外再归约会把最终标量和旧 lane 一起归约。

本轮产品约束已经明确删除 `x=INT8` 支持，所以不再为不可达的 INT 路线继续累积补丁。保留失败代码会
带来三类实际风险：OpDef 组合数量不一致再次造成编译错误；host tiling 同时维护两套 workspace；测试
结果把 INT 缺陷误认为 MX 缺陷。因此本轮删除而不是隐藏 INT 分支。

MX 只剩 m-tail 失败，而且 empty expert、linear-beta-off 已通过，这说明共享 Situ 数学不是首要嫌疑。
该失败又唯一命中 `baseM=256,N=256` 的小/中 M tile 几何，因此先收紧 MX baseM 比再次改 Stage-2
数学更可证伪：若上板后仍失败，下一步只需导出 Stage-1 BF16 `gmmOut` 对比组件独立 GMM，即可在
一次实验中区分 GMM 与 Situ，不再同时猜两段。

## 4. 代码修改清单

### 4.1 接口和编译配置

- `op_host/grouped_matmul_situ_quant_def.cpp`：OpDef 从三组 dtype 组合缩为唯一 MX 组合；
- `op_graph/grouped_matmul_situ_quant_proto.h`：图原型只声明 FP8/FP4/E8M0；
- `op_api/aclnn_grouped_matmul_situ_quant.cpp/.h`：只接受 MX dtype；
- `op_host/grouped_matmul_situ_quant_infershape.cpp`：5D weight 只按 MX ZN 解释。

### 4.2 kernel 和 tiling

- 删除 `gmsq_gmm_blaze.h`；
- 删除 `gmsq_int4_weight_to_int8_preprocess.h`；
- kernel entry 删除 `ORIG_DTYPE` 编译分支，固定调用 MX adapter；
- tiling data 删除整数 GMM tiling、expanded weight/tile workspace 字段；
- user workspace 只保留 BF16 `M×N` 中间结果；
- 新增 MX 专用 `SelectMxBaseM`，m-tail 选择 M64，大 prefill 保持 M256；
- host UT 覆盖 M=1024→64、M=300/E2→64、M=21504→256。

### 4.3 Torch 和测试

- 删除 `prepack_int8_nz_weight` 及导出；
- C++/Python wrapper 删除 INT carrier 判断，只保留 native MX dtype 或 uint8 raw carrier；
- 删除旧 INT C++ example，防止继续示范已经不支持的 ABI；
- ST 重写为纯 MX，raw uint8 carrier 避开 dtype 293 在部分 torch_npu 版本上的 view/shape 问题；
- 增加统一 suite 和所有业务 shape。

## 5. 一键验证

边界精度：

```bash
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --suite regression
```

其中包括：single row、empty experts、uneven groups、`mx_m_tail_baseM`、`linear_beta=0`、
activate-right。

全部业务 shape：

```bash
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --suite all-business
```

覆盖：

```text
E=14, K=3584, N=6144
M=1, 128, 512, 1024, 21504, 25600, 516096, 512000
```

边界加全部业务：

```bash
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py --suite all
```

pytest：

```bash
GMSQ_MX_SUITE=all-business pytest -sv \
  matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py
```

性能：

```bash
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --only business_m1024 --benchmark --warmup 20 --repeats 100
```

## 6. 当前限制和下一步

1. **M-tail 修复尚缺 950 板端闭环。** 当前结论有明确代码证据和对照 tile，但不能把未运行的结果写成已通过。
2. **仍有完整 BF16 workspace 和全核 barrier。** 大 M 时 workspace 是 `M×N×2 B`；Stage-2 无法与 GMM
   按 tile 重叠。下一阶段若继续压 1024，可考虑复用 ops-tensor activation-quant epilogue 或做 tile-level
   Situ，但这会明显扩大组件改动和同步复杂度。
3. **测试业务大 shape 成本高。** 516096/512000 会申请数 GiB x、输出和 workspace；`all-business` 应在
   大内存 950 环境执行，不适合作为每次提交的默认 CI。
4. **ST 的业务输入使用 identity E8M0 scale。** 它能强验证布局、expert offset、M/N tile 覆盖和最终 Situ，
   但对非 identity scale 的动态范围覆盖仍可增加一个独立小 case。
5. **uint8 是 Torch carrier，不是算子数学 dtype。** C++ wrapper 创建 ACL tensor 时会赋真实
   FLOAT8_E4M3FN/FLOAT4_E2M1/FLOAT8_E8M0；直接绕过 wrapper 调 aclnn 时必须传真实 ACL dtype。
6. **与 A3 基线不是同一算法合同。** A3 279 us 是原 INT W4A8 基线；当前 140 us 是 MXFP8×MXFP4，
   输入量化格式、scale 和数值误差合同都不同，不能只按耗时认为“同一实现更快”。

上板后的判定顺序：先跑 `--only mx_m_tail_baseM`；通过后跑 `--suite regression`；再跑
`--only business_m1024 --benchmark` 确认 M64 策略未回退 140 us；最后按内存条件跑
`--suite all-business`。若 m-tail 仍失败，不继续盲改 baseM，而是在 kernel 增加只用于调试的 Stage-1
BF16 输出对比点，与 ops-tensor 独立 MX GMM 做逐 tile 比较。
