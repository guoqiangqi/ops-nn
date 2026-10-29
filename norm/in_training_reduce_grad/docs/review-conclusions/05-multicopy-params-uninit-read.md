# 检视意见核查结论 05：MultiCopyParams 未初始化读（mSAN initcheck）

- 来源：kernel review + mSan initcheck（`uninitialized read of size 4 on PRIVATE`）
- 对象：`norm/in_training_reduce_grad/op_kernel/arch35/in_training_reduce_grad.h` NDDMA 搬运参数
- 状态：**属实，且已修复**（分支提交 `10427ee75`，含板级验证）

## 问题描述

`MultiCopyParams`（CANN `kernel_struct_data_copy.h:129-132`）为纯聚合、无 NSDMI：

```cpp
template <typename T, uint8_t dim>
struct MultiCopyParams {
    MultiCopyLoopInfo<dim> loopInfo;
    T constantValue;          // 无默认成员初始化
};
```

算子内核声明 `MultiCopyParams` 数组后，Init/Setup 只写 `loopInfo`（loopSize/loopSrcStride/loopDstStride/loopLpSize/loopRpSize），从未写 `constantValue`；而三参 NDDMA 重载 `DataCopy(dst, src, params)`（`kernel_operator_data_copy_intf_impl.h:1879-1883`）**无条件**读取 `params.constantValue`（与 `NdDmaConfig` pad 是否设置无关）→ 确定性未初始化读（UB），mSan initcheck 报 `uninitialized read of size 4 on PRIVATE`。

## 原因分析（因果链）

1. **C++ 层**：纯聚合无 NSDMI → 默认声明（`MultiCopyParams<T, ND> a[2];`）不初始化任何成员；本算子中该数组是 kernel 类的成员（设备侧 PRIVATE 存储），`constantValue` 保持不确定值。
2. **算子层**：`Init/Setup` 逐字段填充 `loopInfo`（`in_training_reduce_grad.h` 原 `:200-213/:225-238` 区域），`constantValue` 无任何写路径——初始导入版本（`6c2f21bb2`）即如此。
3. **框架接口层**：三参重载在进入 impl 前就按值读取 `params.constantValue`（`kernel_operator_data_copy_intf_impl.h:1880-1882`），该读取不感知 pad 配置。
4. **硬件寄存器层**：`dav_3510/kernel_operator_data_copy_impl.h` 的 `DataCopyWithNDDMAImpl` 中 `set_pad_val_nddma(*reinterpret_cast<const uint32_t*>(&constValue))`（b8/b16/b32 分支同理）**无条件执行**，不受 `padCount`/pad config 门控；B64 路径甚至有 `ASCENDC_ASSERT(constValue == 0)`。即不确定值必然被加载并写入 pad 值寄存器。
5. **检测层**：fp32 参数组（`nddmaParamsF_[5]`，float 成员 4 字节，PRIVATE 存储）→ mSAN initcheck 报 `uninitialized read of size 4 on PRIVATE`，报错尺寸与位置完全对应。

**定性**：框架 API 设计陷阱（聚合无 NSDMI + 重载无条件读成员）与算子侧未值初始化叠加；仓内已有多算子踩过同类坑（见下），属系统性问题而非本算子独有。

## 影响评估

- **搬运语义**：本算子 NDDMA pad 关闭（`padCount=0`，loopLp/RpSize 全 0），`constantValue` 写入的 pad 值寄存器不参与搬运结果——**功能上无错误输出风险**。
- **但 UB 就是 UB**：未初始化读属未定义行为，编译器优化不受约束；一旦 pad 配置打开、T 走 8 字节路径（断言 `constValue==0`）或 CANN 后续改变该值用途，即变成真缺陷。mSAN 报警必须消除，不能以"值未用"豁免。

## 处理意见

### 1. 算子侧（已实施，`10427ee75`）

声明处值初始化，一次性消除两类数组共 7 个实例的 UB：

```cpp
// 值初始化消除未初始化读：MultiCopyParams 为纯聚合（constantValue 无 NSDMI），
// 三参 DataCopy 重载无条件读取 params.constantValue；本算子 pad 关闭时该值
// 不参与搬运语义，置零仅消除 UB（mSan initcheck）。
AscendC::MultiCopyParams<T, ND> nddmaParamsT_[2]{};     // dy, x
AscendC::MultiCopyParams<float, ND> nddmaParamsF_[5]{}; // variance, mean, res_gamma, res_beta, gamma
```

选择 `{}` 值初始化而非 Init 内显式置零的理由：声明处一次覆盖全部实例，不依赖 Init 分支齐全性；与仓内范本一致（`bn_training_update.h:338-341` 为 Init 显式置零范本、`batch_norm3d_ra_full_reduce.h:233` 等为调用点聚合初始化范本）。

**验证**（commit 记录）：构建 + UT 29/29；板级 spec31 23 PASS + 8 负向受控拒绝（与基线一致）；Issue#7370 两例 PASS（cvfix_spec31.csv / cvfix_issue1020.csv）。

**mSAN initcheck 复跑闭环（2026-10-28，已执行）**：

| 侧 | 版本 | 结果 |
|---|---|---|
| pre-fix（`f26fb58c5`，10427ee75 父提交） | `build.sh --mssanitizer` 插桩包 + TTK `-b=release` | **21 处 `uninitialized read`**：size 4（float 组）+ size 2（fp16 组），`on PRIVATE`，调用栈回溯至 `arch35/in_training_reduce_grad.h:414/398` 的 NDDMA `DataCopy` 调用点——与原始报告逐字对应 |
| fixed（HEAD `27b157996`） | 同法 | **0 处，`No error detected`** |

证据：`/data/z00825222/tmp/msan-rerun/evidence/initcheck-prefix-unfixed.log`（含完整调用栈）、`initcheck-fixed.log`（干净），复跑须知与目录说明见 `/data/z00825222/tmp/msan-rerun/README.md`。

方法学要点（后续复跑必须遵守）：mssanitizer 快速定界模式（包裹 TTK 动态编译、不配置算子编译选项）**检不出** PRIVATE 未初始化读（A/B 实测两侧均 No error，`.i` 行标记证实 pre-fix 源确实被编译）；必须用 `build.sh --mssanitizer`（`-g --cce-enable-sanitizer`）构建的插桩包并以 `-b=release` 运行预编 binary。另：复制安装目录做 A/B 时须同步改 `set_env.bash` 内嵌绝对路径。

### 2. 上游 CANN 侧（建议反馈，根因归口）

接口级陷阱，建议向 CANN 提交（asc-devkit）：

1. `MultiCopyParams::constantValue` 增加 NSDMI（`T constantValue{};`），或
2. `DataCopyWithNDDMAImpl` 中 `set_pad_val_nddma` 按 pad 配置条件执行（padCount==0 且 pad 配置未设置时不读/不写该值）。

任一改法可让所有使用方默认安全，避免逐算子踩坑。

### 3. 仓内横向排查（已扫，结论）

`norm/` 全目录扫描 `MultiCopyParams`/`NdDmaParams`：

- 绝大多数算子在调用点聚合初始化（`{loopInfo, constValue}` / `{loop, 0}`），安全；
- `bn_training_update`：Init 显式置零，安全；
- **`add_rms_norm_regbase.h:312`：`NdDmaParams<T, NDDMA_DIM> dmaParam_;` 成员声明无 `{}` 且全仓无引用**（死成员）——当前无实际 UB 读，但属同类隐患，建议该算子维护侧删除死成员或补 `{}`（非本 PR 范围，转告即可）。

## 结论

现象属实、机理清晰、算子侧已修复；**mSAN initcheck 复跑已完成 A/B 闭环**（pre-fix 21 处报错复现原始报告 / fixed 0 处，见上文）。剩余动作为上游 CANN 反馈（根因），以及转告 `add_rms_norm` 的死成员清理。
