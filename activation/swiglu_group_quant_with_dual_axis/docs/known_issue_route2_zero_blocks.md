# SwigluGroupQuantWithDualAxis 第二轴量化已知问题

## 快照状态

本文记录当前调试快照的已知问题。该快照可以编译、打包，但 **不是可验收版本**，不能用于精度或性能结论。

当前代码保留了两个临时诊断探针：

- `y2` 的 UB 输出区域在第二轴量化前预填 `0x01`；
- `QuantizeRoute2FromReciprocalVf` 暂时旁路了 `value * reciprocal`，仅验证量化输入的读取、Cast 和 FP8 写出路径。

提交此快照的目的是保存问题现场。修复时必须先运行本探针完成归因，然后移除上述两项临时代码并恢复 reciprocal 乘法。

## 正确数据流

目标 Golden 的核心数据流为：

```text
F = clipped_swiglu(x)
U = (F.float() * weight.float()).to(x.dtype)  # 有 weight 时
U = F                                         # 无 weight 时
y1, scale1 = axis-1 MX quant(U)
y2, scale2 = grouped axis-2 MX quant(U, group_index)
y_origin = F                                  # 可选，乘 weight 前
```

因此两路量化必须消费同一份已经回落到 `x.dtype` 的 `U`；`y_origin` 必须保持为乘 weight 前的激活结果。

## 已知精度问题

稳定复现结果如下：

- `y1`、`scale1`、`scale2` 和 `y_origin` 与 Golden 一致；
- 仅 `y2` 存在错误；
- 错误表现为稀疏的整段 64 元素被写成零，而不是普通舍入误差；
- BF16 且输出 `y_origin` 的路径曾经可以精确对齐；
- FP16 的有/无 `y_origin` 路径均失败；
- BF16 不输出 `y_origin` 的路径失败。

典型差异位置：

| 路径 | 观察到的错误行/区段 |
| --- | --- |
| FP16，不输出 `y_origin` | row 0 全 128、row 1 的 64 元素、row 32 全段、row 33 的 64 元素 |
| FP16，输出 `y_origin` | row 0 全 128、row 1 的 64 元素、row 32 的 64 元素 |
| BF16，不输出 `y_origin` | row 0、31、64 的 192 元素 |
| BF16，输出 `y_origin` | 未观察到差异 |

24 组泛化用例当前不能通过，因为测试同时覆盖有/无 `y_origin` 的 `y2`。

## 已完成的尝试

1. 将 scale2 reciprocal 生成与 route2 量化拆成两个 VF。
2. 将 reciprocal 的加载移到列循环外，BF16 + `y_origin` 路径由此恢复精确一致，但其他路径仍失败。
3. 在 route2 前加入 `LocalMemBar<VEC_STORE, VEC_LOAD>`，结果无变化，已撤销。
4. 使用小算子风格的 FP8 Cast/Pack/Store 替换通用 helper，结果无变化，已撤销。
5. 在 route2 前显式物化 `U.to(x.dtype)`；有 `y_origin` 时复用激活缓冲，无 `y_origin` 时在 prepare 阶段直接生成低精度 `U`。问题仍存在。
6. 尝试小算子风格的 ZERO/ONE layout、BF16 reciprocal scratch 和 reciprocal 位打包，整体问题仍存在。
7. 校验仓库源文件、构建目录中的源码、编译目标文件和安装目标文件的哈希，已排除旧包或旧目标文件未更新。
8. 使用 `0x01` 输出标记探针后，错误区段仍变成零，说明对应位置被 VF 主动写零，不是 CopyOut 漏写。

## 当前待执行探针

当前源码进一步旁路了 reciprocal 乘法，远端已完成编译和打包，但尚未安装和运行该版本。

判定方式：

- 若原错误区段变为非零，问题集中在 reciprocal 的生成、存储、地址或读取；
- 若原错误区段仍为零，问题集中在 `U` 的物化/读取、B16 到 FP32 Cast、寄存器布局或 FP8 写出链路。

远端环境和命令：

```bash
source /home/l00947498/workspace/setenv.sh
source /opt/conda/etc/profile.d/conda.sh
conda activate py311
source /data/l00947498/CANN-0830/cann/set_env.sh
cd /home/l00947498/workspace/swiglu/ops-nn
bash build.sh --pkg --soc=ascend950 --ops=swiglu_group_quant_with_dual_axis -j32
```

安装后运行 `/tmp/route2_diag.py` 做定向检查，再运行 `/tmp/cast_xdtype_precision.py` 做 24 组回归。

## 提交前必须完成

- 移除 `y2` 的 `0x01` 预填标记；
- 恢复 route2 的 `value * reciprocal`；
- 修复整段置零问题；
- 24 组精度回归全部通过；
- 将 `swiglu_group_quant_base.h` 中仅服务于双轴调试的改动迁回双轴算子目录，保持既有单轴逻辑不变；
- 精度通过后再测性能，当前数据不能作为性能结论。
