---
name: dynamic-mx-quant
description: Use ONLY when working on the dynamic_mx_quant Ascend C kernel operator. Covers build, install, ttk test, known precision issues (FP32/BF16 Cast fix), verified test cases, and file locations for FP4/FP8 tail-axis kernels.
---

# Dynamic MX Quant Operator Development Skill

## 基本信息
- **算子名称**: `dynamic_mx_quant`
- **目标平台**: Ascend 950PR
- **源CANN环境**: `/home/j00825318/Ascend/cann-9.1.0/set_env.sh`
- **安装路径**: `/home/j00825318/Ascend`
- **测试工具路径**: `/home/j00825318/ops-test-kit`
- **工作目录**: `/home/j00825318/ops-nn`

## 编译流程

### 步骤1: 设置环境并编译
```bash
source /home/j00825318/Ascend/cann-9.1.0/set_env.sh
bash build.sh --pkg --soc=ascend950 --ops=dynamic_mx_quant -j16
```

**编译输出**: `build_out/cann-ops-nn-custom_linux-x86_64.run`

**编译超时**: 不设置超时

## 安装流程

### 步骤2: 安装算子包
```bash
./build_out/cann-ops-nn-custom_linux-x86_64.run --install-path=/home/j00825318/Ascend --quiet
```

### 步骤3: 设置自定义算子环境
```bash
source /home/j00825318/Ascend/vendors/custom_nn/bin/set_env.bash
unset ASCEND_CUSTOM_OPP_PATH
```

## ttk测试流程

### 步骤4: 运行ttk测试
```bash
cd /home/j00825318/ops-test-kit
source /home/j00825318/Ascend/cann-9.1.0/set_env.sh
source /home/j00825318/Ascend/vendors/custom_nn/bin/set_env.bash
unset ASCEND_CUSTOM_OPP_PATH
PYTHONPATH=/home/j00825318/ops-test-kit:$PYTHONPATH TTK_DISABLE_BUILTIN=0 python3 -m ttk kernel -i examples/case_store/kernel/dynamic_mx_quant.csv -t <testcase_name> -b=release -d=false
```

**⚠️ 关键：source set_env.bash 后必须 `unset ASCEND_CUSTOM_OPP_PATH`**

`set_env.bash` 会设置 `ASCEND_CUSTOM_OPP_PATH` 指向 vendor 目录，导致 ttk 把同一配置文件同时当 "vendor" 和 "custom" 加载。"custom" 优先级更高会覆盖 "vendor"，但 "custom" 不带 `custom_nn_` 前缀，import 路径变成 `impl.dynamic` 而非 `custom_nn_impl.dynamic`，报错 `No module named 'impl.dynamic'` → `OPTILING_FAILURE` → `INVALID_TILING`。

替代方案：跳过 `set_env.bash`，直接手动加 LD_LIBRARY_PATH：
```bash
source /home/j00825318/Ascend/cann-9.1.0/set_env.sh
export LD_LIBRARY_PATH=/home/j00825318/Ascend/vendors/custom_nn/op_api/lib/:${LD_LIBRARY_PATH}
```

**关键参数**:
- `TTK_DISABLE_BUILTIN=0`: 启用golden函数
- `-i`: 测试用例CSV文件路径
- `-t`: 指定测试用例名称
- `-b=release`: 直接跑二进制文件，无需编译
- `--pc=4`: 并行跑4个用例
- `--ti=0`: 指定设备0

**测试结果解读**:
- `DYN_GOLD: 100%,100%`: 精度100%通过
- `PRECISION_STATUS: PASS`: 精度测试通过
- `PRECISION_STATUS: FAIL`: 精度测试失败
- `INVALID_TILING`: tiling失败，检查环境变量是否正确（常见于未unset ASCEND_CUSTOM_OPP_PATH）

## 关键代码文件

### FP4算子kernel (tail axis)
- `/home/j00825318/ops-nn/quant/dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_tail_axis.h`

### FP8算子kernel (tail axis)
- `/home/j00825318/ops-nn/quant/dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_tail_axis_fp8.h`

### 高性能非尾轴 kernel (FP4/FP8)
- `/home/j00825318/ops-nn/quant/dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_not_tail_axis_optimize_high_perf_large_tail.h`
- `/home/j00825318/ops-nn/quant/dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_not_tail_axis_optimize_high_perf_small_tail.h`

## 测试用例文件

- **单算子用例**: `examples/case_store/kernel/dynamic_mx_quant.csv`（小shape，覆盖各种dtype/scaleAlg组合）
- **网络级用例**: `examples/case_store/kernel/dynamic_mx_quant_net.csv`（大shape: `[1,65536,1024/2048/4096]`，bf16/fp16/fp32 → fp4/fp8e4m3/fp8e5m2，尾轴量化，scaleAlg=0，blockSize=32）

批跑网络级用例：
```bash
cd /home/j00825318/ops-test-kit
source /home/j00825318/Ascend/cann-9.1.0/set_env.sh
source /home/j00825318/Ascend/vendors/custom_nn/bin/set_env.bash
unset ASCEND_CUSTOM_OPP_PATH
PYTHONPATH=/home/j00825318/ops-test-kit:$PYTHONPATH TTK_DISABLE_BUILTIN=0 \
  python3 -m ttk kernel -i examples/case_store/kernel/dynamic_mx_quant_net.csv \
  -d=false -b=release --pc=4 --ti=0
```

## 常见问题诊断

### 问题1: INVALID_TILING / No module named 'impl.dynamic'
- **最常见原因**: 未 `unset ASCEND_CUSTOM_OPP_PATH`
- `set_env.bash` 设置该变量指向 vendor 目录，ttk 把配置同时当 "vendor" 和 "custom" 加载，"custom" 覆盖 "vendor" 但丢失 `custom_nn_` 前缀
- 修复: source 后立即 `unset ASCEND_CUSTOM_OPP_PATH`

### 问题2: INVALID_TILING（非环境问题）
- 检查算子支持矩阵，某些dtype组合不支持特定scaleAlg

### 问题3: ttk找不到
- 确保PYTHONPATH包含ops-test-kit路径
- 工作目录应该在ops-test-kit下

### 问题4: kernel UT 编译 GCC ICE (Segmentation fault)
- `Reg::Cast<float, bfloat16_t, ...>` 在模板类成员函数内触发 GCC ICE
- 提取到非模板自由函数解决（见"Kernel UT 编写规范"章节）

## 手动复制编译产物到vendors目录

当编译完成但不想走完整安装流程时，可将编译产物直接复制到vendors目录对应位置，跳过步骤2-3。

### 编译产物目录映射

| 编译产物 | 源路径 (ops-nn/build/) | 目标路径 (Ascend/vendors/custom_nn/) |
|---|---|---|
| Kernel headers (.h) | `build/tbe/ascendc/dynamic_mx_quant/arch35/*.h` | `op_impl/ai_core/tbe/custom_nn_impl/ascendc/dynamic_mx_quant/arch35/` |
| Kernel headers (.h, nested) | 同上 | `op_impl/ai_core/tbe/custom_nn_impl/ascendc/dynamic_mx_quant/dynamic_mx_quant/arch35/` |
| Kernel entry (.cpp) | `build/tbe/ascendc/dynamic_mx_quant/dynamic_mx_quant.cpp` | `op_impl/ai_core/tbe/custom_nn_impl/ascendc/dynamic_mx_quant/dynamic_mx_quant.cpp` + `.../dynamic_mx_quant/dynamic_mx_quant.cpp` |
| Kernel binaries (.o+.json) | `build/binary/ascend950/bin/ascend950/dynamic_mx_quant/*.o,*.json` | `op_impl/ai_core/tbe/kernel/ascend950/dynamic_mx_quant/` |
| Tiling source (.cpp,.h) | `quant/dynamic_mx_quant/op_host/arch35/*.cpp,*.h` | `op_impl/ai_core/tbe/op_impl/ascend950/dynamic_mx_quant/op_host/arch35/` |
| Tiling config (.json) | `build/binary/ascend950/bin/config/ascend950/dynamic_mx_quant.json` | `op_impl/ai_core/tbe/kernel/config/ascend950/dynamic_mx_quant.json` |
| Dynamic module (.py) | `build/tbe/dynamic/dynamic_mx_quant.py` | `op_impl/ai_core/tbe/custom_nn_impl/dynamic/dynamic_mx_quant.py` |
| op_impl headers (.h) | `build/tbe/ascendc/dynamic_mx_quant/arch35/` (选取同名6个) | `op_impl/ai_core/tbe/op_impl/ascend950/dynamic_mx_quant/` |

**op_impl中需更新的7个kernel headers**: `dynamic_mx_quant_common.h`, `dynamic_mx_quant_not_tail_axis_optimize.h`, `dynamic_mx_quant_not_tail_axis_optimize_high_perf_large_tail.h`, `dynamic_mx_quant_not_tail_axis_optimize_high_perf_small_tail.h`, `dynamic_mx_quant_struct.h`, `dynamic_mx_quant_tail_axis.h`, `dynamic_mx_quant_tilingdata.h`

### 快速复制脚本

```bash
VENDORS=/home/j00825318/Ascend/vendors/custom_nn/op_impl/ai_core/tbe
BUILD=/home/j00825318/ops-nn/build
SRC=/home/j00825318/ops-nn/quant/dynamic_mx_quant

# 1. Kernel headers → ascendc (两层目录)
cp -v $BUILD/tbe/ascendc/dynamic_mx_quant/arch35/*.h $VENDORS/custom_nn_impl/ascendc/dynamic_mx_quant/arch35/
cp -v $BUILD/tbe/ascendc/dynamic_mx_quant/arch35/*.h $VENDORS/custom_nn_impl/ascendc/dynamic_mx_quant/dynamic_mx_quant/arch35/

# 2. Kernel entry .cpp
cp -v $BUILD/tbe/ascendc/dynamic_mx_quant/dynamic_mx_quant.cpp $VENDORS/custom_nn_impl/ascendc/dynamic_mx_quant/dynamic_mx_quant.cpp
cp -v $BUILD/tbe/ascendc/dynamic_mx_quant/dynamic_mx_quant.cpp $VENDORS/custom_nn_impl/ascendc/dynamic_mx_quant/dynamic_mx_quant/dynamic_mx_quant.cpp

# 3. Kernel binaries (.o + .json)
cp -v $BUILD/binary/ascend950/bin/ascend950/dynamic_mx_quant/*.o $BUILD/binary/ascend950/bin/ascend950/dynamic_mx_quant/*.json $VENDORS/kernel/ascend950/dynamic_mx_quant/

# 4. Tiling source (.cpp, .h)
cp -v $SRC/op_host/arch35/*.cpp $SRC/op_host/arch35/*.h $VENDORS/op_impl/ascend950/dynamic_mx_quant/op_host/arch35/

# 5. Tiling config
cp -v $BUILD/binary/ascend950/bin/config/ascend950/dynamic_mx_quant.json $VENDORS/kernel/config/ascend950/dynamic_mx_quant.json

# 6. Dynamic module
cp -v $BUILD/tbe/dynamic/dynamic_mx_quant.py $VENDORS/custom_nn_impl/dynamic/dynamic_mx_quant.py

# 7. op_impl headers (7个)
for h in dynamic_mx_quant_common.h dynamic_mx_quant_not_tail_axis_optimize.h dynamic_mx_quant_not_tail_axis_optimize_high_perf_large_tail.h dynamic_mx_quant_not_tail_axis_optimize_high_perf_small_tail.h dynamic_mx_quant_struct.h dynamic_mx_quant_tail_axis.h dynamic_mx_quant_tilingdata.h; do
  cp -v $BUILD/tbe/ascendc/dynamic_mx_quant/arch35/$h $VENDORS/op_impl/ascend950/dynamic_mx_quant/$h
done
```

### 注意事项
- Kernel headers需复制到**两层**ascendc目录（flat层 + nested `dynamic_mx_quant/dynamic_mx_quant/`层）
- Kernel entry .cpp同理，需复制到两层
- 复制后仍需 `source set_env.bash` 使环境生效
- 若改动了op_proto或op_api，还需复制对应.so文件（本次不涉及）

## 快速修复检查点

### 极速验证（只改kernel .h，跳过编译和安装）

最快速的验证方式——直接复制修改后的 kernel 源文件到 vendors，用 ttk 的 `-d=true` 动态编译：

```bash
# 1. 复制修改后的 kernel .h 到 vendors
cp /home/j00825318/ops-nn/quant/dynamic_mx_quant/op_kernel/arch35/<modified_file>.h \
   /home/j00825318/Ascend/vendors/custom_nn/op_impl/ai_core/tbe/custom_nn_impl/ascendc/dynamic_mx_quant/arch35/

# 2. 运行 ttk（-d=true 动态编译 vendors 源码）
cd /home/j00825318/ops-test-kit
source /home/j00825318/Ascend/cann-9.1.0/set_env.sh
source /home/j00825318/Ascend/vendors/custom_nn/bin/set_env.bash
unset ASCEND_CUSTOM_OPP_PATH
PYTHONPATH=/home/j00825318/ops-test-kit:$PYTHONPATH TTK_DISABLE_BUILTIN=0 \
  python3 -m ttk kernel -i examples/case_store/kernel/dynamic_mx_quant.csv \
  -t <testcase_name> -d=true
```

**辅助调试参数**：
- `--seed=1`：固定随机种子，方便对比复现
- `--dump`：输出 golden/NPU 中间数据到 `ops-test-kit/*.bin`，可用 numpy 解析对比

**注意事项**：
- 仅适用于修改 `op_kernel/arch35/` 下的 `.h` 文件
- 若改动跨文件（如修改了 `common.h` 中的宏），需重新编译安装
- 回退用 `git checkout <file>` 恢复原文件后重测

### 修改后必做步骤
1. 重新编译: `bash build.sh --pkg --soc=ascend950 --ops=dynamic_mx_quant -j16`
2. 重新安装: `./build_out/cann-ops-nn-custom_linux-x86_64.run --install-path=/home/j00825318/Ascend --quiet`
3. 重新测试: `python3 -m ttk kernel -i examples/case_store/kernel/dynamic_mx_quant.csv -t <testcase>`
4. 验证精度: 检查 `DYN_GOLD` 是否为100%

### 快速路径（跳过安装）
1. 重新编译: `bash build.sh --pkg --soc=ascend950 --ops=dynamic_mx_quant -j16`
2. 手动复制到vendors: 执行上方"快速复制脚本"
3. source环境: `source /home/j00825318/Ascend/vendors/custom_nn/bin/set_env.bash && unset ASCEND_CUSTOM_OPP_PATH`
4. 重新测试: `python3 -m ttk kernel -i examples/case_store/kernel/dynamic_mx_quant.csv -t <testcase>`

## Kernel UT 编写规范

### test 文件写法
```cpp
#include "../../../op_kernel/dynamic_mx_quant.cpp"  // 直接 include 源文件，不要用 build/tbe 路径

// ICPU_RUN_KF 必须用 lambda 包装，不能直接传模板函数实例
auto kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workSpace, GM_ADDR tiling) {
    ::dynamic_mx_quant<OPTI, ALG, ROUND, SCALE>(x, y, mxScale, workSpace, tiling);
};
ICPU_RUN_KF(kernel, blockDim, x, y, mxScale, workSpace, tiling);
```

### CMakeLists.txt 编译选项
```cmake
AddOpTestCase(dynamic_mx_quant "ascend950pr_9599" "-DDTYPE_X=float -DDTYPE_Y=fp8_e5m2_t -Dfloat16_t=half")
```
- `-DDTYPE_X=float` 用 float 输入可绕过 half 路径的 GCC ICE
- `-Dfloat16_t=half` 必须保留，否则内核代码中 `float16_t` 未定义

### GCC ICE 规避（Cast 具体类型）
`Reg::Cast<float, bfloat16_t, ...>` 在模板类成员函数内（依赖上下文）会触发 GCC ICE。
解决方案：提取到非模板自由函数：
```cpp
__aicore__ inline void CastBf16ScaleToFloat(
    Reg::RegTensor<float>& dst, Reg::RegTensor<uint16_t>& src, Reg::MaskReg& mask)
{
    static constexpr Reg::CastTrait trait = { ... };
    Reg::Cast<float, bfloat16_t, trait>(dst, (Reg::RegTensor<bfloat16_t>&)src, mask);
}
```
- 类型别名（`using ScaleCastType = bfloat16_t`）无效，GCC 仍会 ICE
- 把 Cast 提到 `if constexpr` 外面也无效，因为仍在依赖上下文中
- 只有非模板自由函数能彻底隔离依赖上下文
