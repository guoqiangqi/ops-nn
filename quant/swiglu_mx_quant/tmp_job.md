# 临时工作流程定义

**重要**：在此文件中追加记录每一步的错误原因，修改方案，修改文件清单

## 精度验证

### 步骤一 执行以下命令来验证精度：
``` bash
source /mnt/workspace/gitCode/cann/cheng-ziyang2/Ascend/cann/set_env.sh && cd /mnt/workspace/gitCode/cann/cheng-ziyang2/opstest-master/ttk && bash run.sh swiglu_mx_quant.csv -s=false -d=true -c=false -b=false --pc=1 --overflow-mode=1 --no-memory-check --1982model=esl -t=swiglu_mx_quant_test0
```

### 步骤二 若存在精度问题则定位代码原因：
**注意**：遵守以下原则：1、golden是正确的，不要尝试修改golden；2、修改范围仅限 /mnt/workspace/gitCode/cann/cheng-ziyang2/ops-nn/quant/swiglu_mx_quant 算子路径下的文件，不要修改其它文件；

### 步骤三 确认代码

**注意**:
1、如果修改的文件位于op_kernel/arch35目录下，则直接将修改的文件复制到 CANN 包的算子代码目录下，不需要重新编译。
例：
``` bash
# 修改了swiglu_mx_quant_swiglu_vf.h文件，则：
chmod -R 755 /mnt/workspace/gitCode/cann/cheng-ziyang2/Ascend && cp quant/swiglu_mx_quant/op_kernel/arch35/swiglu_mx_quant_swiglu_vf.h /mnt/workspace/gitCode/cann/cheng-ziyang2/Ascend/cann-9.0.0/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/swiglu_mx_quant/arch35/
```

2、如果修改的文件不在op_kernel/arch35目录下，则重新编译、安装
``` bash
cd /mnt/workspace/gitCode/cann/cheng-ziyang2/ops-nn && bash build.sh --soc=ascend950 --jit
# 编译完成后
cd /mnt/workspace/gitCode/cann/cheng-ziyang2/ops-nn/build_out && ./cann-950-ops-nn_9.0.0_linux-aarch64.run --full --quiet --nox11 --install-path=/mnt/workspace/gitCode/cann/cheng-ziyang2/Ascend
# ops-nn包安装完成后
cd /mnt/workspace/gitCode/cann/cheng-ziyang2 && ./Ascend-cann-toolkit_9.0.0_linux-aarch64.run --install --force --install-path=/mnt/workspace/gitCode/cann/cheng-ziyang2/Ascend
```

### 步骤四 循环执行步骤一验证

---

## 调试记录

### Round 1: y=23%, scale=87.5%

**现象**: SwigluVF 使用 `DIST_UNPACK_B16` 加载 + `Cast<bf16,float,SWIGLU_CAST_B32_TO_BF16>` + `DIST_PACK_B32` 存储。y 有 77% 错误，值错位但非全 0。scale 有 12.5% off-by-one（±1 exponent level）。

**已排除的方案**:
1. ~~去掉 Cast，直接用 `(RegTensor<bf16>&)fp32Reg` 传给 DIST_PACK_B32~~ → 精度更差（0.26%）,reinterpret_cast 不对
2. ~~SwigluVF 输出 fp32，Compute 中 Cast 回 bf16~~ → 设计方案不允许修改

**待分析**: `Cast<bf16,float> + DIST_PACK_B32` 组合是否正确？参考 dequant_swiglu_quant 的 SwiGLU 直接存 fp32（`DataCopy(float_dst, fp32Reg, mask)`），不做 bf16 转换。我们的算子设计要求 bf16 中间结果，需要找到正确的 fp32→bf16→UB 存储方式。

**修改文件**: `op_kernel/arch35/swiglu_mx_quant_swiglu_vf.h`, `op_kernel/arch35/swiglu_mx_quant_regbase.h`

### Round 2: 重构 VF 架构

**方案**: 直接复用 DynamicMxQuant 的 VF 代码，不再自己实现 MxQuant VF。

**具体步骤**:
1. 复制 `dynamic_mx_quant_tail_axis.h`、`dynamic_mx_quant_tail_axis_fp8.h`、`dynamic_mx_quant_common.h`、`dynamic_mx_quant_post.h` 到 swiglu_mx_quant/op_kernel/arch35/ ✅已完成
2. 重写 `swiglu_mx_quant_regbase.h`:
   - Init: buffer 分配按 DynamicMxQuant 模式（swigluBuffer, maxExpBuffer_, maxhalfScaleBuffer_, outBuffer_, mxScaleQueue_ as uint16_t）
   - Compute: SwigluVF 先执行，结果写回 swigluBuffer。然后直接调用复制过来的 DynamicMxQuant VF 函数序列（ComputeMaxExp→ComputeScale→ComputeData）
   - CopyIn/CopyOut: 保持不变
3. 重写 `swiglu_mx_quant_swiglu_vf.h`:
   - SwigluVF 输入 gate/up 从 inLocal，**输出 bf16 写到 swigluBuffer**
   - 使用参考 dequant_swiglu_quant 的 DIST_UNPACK_B16 + Cast + 计算 + DataCopy(fp32_dst, fp32_reg, mask) 模式存 bf16
4. 删除旧的 `swiglu_mx_quant_mxquant_tailaxis_vf.h`、`swiglu_mx_quant_mxquant_vf.h`、`swiglu_mx_quant_fp8.h`（被 dynamic_mx_quant 的代码替代）

**关键设计约束**:
- SwiGLU 中间结果必须是 bf16 类型
- MxQuant VF 100% 复用 DynamicMxQuant 代码（不修改）
- SwigluVF 是唯一新写的 VF