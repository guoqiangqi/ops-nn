# RmsNormSDynamicMxQuant 问题总结

## 本轮改动概述

对 host tiling 结构体和注册方式进行重构，从臃肿的单一结构体改为按模板分离的精简设计，并修复了一系列编译和运行时问题。

---

## 问题 1：build.sh `--ops` 导致 dependency_parser 报错

**现象**：新算子未注册到 dependency graph，`--ops=rms_norm_s_dynamic_mx_quant` 报 "not exists"。

**分析**：`build.sh --ops=xxx` 会先解析算子依赖关系（`dependency_parser.py`），新算子第一次编译时尚未注册到依赖图中。需要先全量 configure 让 cmake 发现新算子目录。

**修复**：先不加 `--ops` 全量 configure，之后再带 `--ops` 编译。

## 问题 2：`rm -rf build` 导致源码丢失

**现象**：`build.sh` 在 configure 过程中会做 `src_copy`，源文件被拷贝到 build 目录。`rm -rf build` 后原始源文件因为不在 git 中而丢失。

**分析**：新建算子的源码只存在于本地文件系统，未 commit 到 git。build 系统的 `src_copy` target 将源码复制到 build 目录，之后如果删除 build 目录且原始文件也被清理（如编译脚本的清理逻辑），就会造成不可恢复的丢失。

**教训**：**新建算子后必须 `git add` 和 `git commit`，然后再运行 build.sh**。

## 问题 3：安装器不更新 proto/tiling/opapi 库

**现象**：`.run --install-path=$CANN` 输出 `no need to upgrade custom.proto files`，proto 库静默不更新。opapi 和 tiling 库也可能不更新。

**分析**：安装器通过文件比较决定是否更新，但比较逻辑不可靠（可能只比较版本号不比较内容）。即使源码改了、重新编译了，安装器仍可能跳过更新。需要手动同步确保安装目录的库与 build 产物一致。

**修复**：手动复制 build 产物到安装目录：
```bash
cp -f build/libcust_opsproto_rt2.0.so $CANN/opp/vendors/$VENDOR/op_proto/lib/linux/aarch64/
cp -f build/libcust_opmaster_rt2.0.so $CANN/opp/vendors/$VENDOR/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/
cp -f build/libcust_opapi.so $CANN/opp/vendors/$VENDOR/op_api/lib/
```

**验证**：`md5sum` 对比 build 产物和安装目录的 `.so`，必须一致。

## 问题 4：y 输出全零（待排查）

**现象**：cannsim 仿真执行完成，mxscale 有非零值，但 y 输出全零。

**可能原因**：
- kernel 的 regbase 计算逻辑 bug（原始代码问题）
- InferShape 计算的 y shape 与实际内存布局不匹配
- 测试 shape [2, 64] 过小，headNum=2 headDim=64 可能触发边界条件

**状态**：待后续精度调试。

---

## 最终文件清单

```
op_host/
  arch35/
    rms_norm_s_dynamic_mx_quant_tiling_arch35.h   # TilingData (BEGIN_TILING_DATA_DEF) + CompileInfo + RmsNormSDmqFullLoadTiling 类声明
    rms_norm_s_dynamic_mx_quant_base_tiling.cpp    # IMPL_OP_OPTILING 注册 + 入口路由
    rms_norm_s_dynamic_mx_quant_full_load_tiling.cpp # RmsNormSDmqFullLoadTiling 类实现
  config/ascend950/
    rms_norm_s_dynamic_mx_quant_binary.json        # 8 个 binary（4 x/gamma × 2 fp8 输出）
    rms_norm_s_dynamic_mx_quant_simplified_key.ini # default=0
  rms_norm_s_dynamic_mx_quant_def.cpp              # 算子定义（8 组 dtype，mxfp8 only）
  rms_norm_s_dynamic_mx_quant_infershape.cpp       # InferShape + InferDataType
  CMakeLists.txt

op_kernel/
  arch35/
    rms_norm_s_dynamic_mx_quant_common.h           # MX quant 工具函数
    rms_norm_s_dynamic_mx_quant_full_load.h        # KernelRmsNormSDynamicMxQuant 模板类（scaleAlg 运行时判断）
  rms_norm_s_dynamic_mx_quant_apt.cpp              # kernel 入口（DTYPE_Y 编译期确定，TILING_KEY_IS 区分策略）

examples/
  test_aclnn_rms_norm_s_dmq.cpp                    # cannsim 测试用例
  cannsim_exec.sh                                   # cannsim 运行脚本
```

---

## 附录：cannsim 运行时错误码排查记录

### 161001 — GetWorkspaceSize 失败

**含义**：nnopbase 找不到算子的 kernel binary 或注册信息。

**本次遇到的原因及解决**：

| 原因 | 表现 | 解决 |
|------|------|------|
| `ASCEND_CUSTOM_OPP_PATH` 未正确设置 | 手动 export 路径不对，nnopbase 找不到 vendor 目录 | `source $CANN/vendors/$VENDOR/bin/set_env.bash` 自动设置 |
| proto/tiling/opapi 库未更新 | `.run` 安装器输出 `no need to upgrade`，库的 MD5 与 build 产物不一致 | 手动 `cp -f build/libcust_*.so` 到对应安装目录 |
| `opp/vendors/custom_nn` 符号链接断裂 | 安装器重建目录后符号链接丢失 | `ln -sf $CANN/vendors/custom_nn $CANN/opp/vendors/custom_nn` |

**排查流程**：
1. 确认 `binary_info_config.json` 包含算子条目且 `binaryList` 非空
2. 确认 kernel `.o` 文件在 `$CANN/opp/vendors/$VENDOR/op_impl/ai_core/tbe/kernel/ascend950/` 下存在
3. `strings libcust_opsproto_rt2.0.so | grep InferShape.*算子名` 确认 InferShape 已编入 proto 库
4. `md5sum` 对比 build 产物和安装目录的三个 `.so`（opapi、proto、tiling），不一致则手动同步
5. 确认 `ASCEND_CUSTOM_OPP_PATH` 正确（用 `source set_env.bash`）

### 561003 — Tiling Key 不匹配

**含义**：nnopbase 在 `binary_info_config.json` 的 `simplifiedKey` 中找不到与 tiling 设置的 key 匹配的条目。

**本次遇到的原因**：`simplified_key.ini` 从 `default=0` 改成了 `100=100` 等具体值，导致 `simplifiedKeyMode` 从 0 变成了非 0。host tiling 设置 `SetTilingKey(100)`，但 `binary_info_config.json` 中的 `simplifiedKey` 仍是 `d=0` 编码（simplifiedKeyMode=0 时的默认格式），运行时 key=100 与 `d=0` 不匹配。

**解决**：`simplified_key.ini` 保持 `default=0`。`simplifiedKeyMode=0` 下 nnopbase 不通过 `d=` 值做前缀匹配，TilingKey 的具体数值由编译系统在 `.o` 文件名后缀中处理，运行时自动适配。

**关键认知**：`simplified_key.ini` 中 `default=0` 的含义是 `simplifiedKeyMode=0`（不做 key 前缀匹配），不是"默认 TilingKey 值为 0"。参考算子 `add_rms_norm_cast` 同样用 `default=0`，其 kernel 内部用 `TILING_KEY_IS(100)` ~ `TILING_KEY_IS(103)` 区分策略。

### 161002 — kernel binary 未编译出来（fatbin 链接失败）

**含义**：编译阶段 ccec 生成 `.o` 文件失败，fatbin 链接找不到 `.o`。

**本次遇到的原因**：

| 原因 | 表现 | 解决 |
|------|------|------|
| kernel-side 手写 struct 与 `BEGIN_TILING_DATA_DEF` 自动生成的 `_tiling_data.h` 重复定义 | ccec 报 `redefinition of 'RmsNormSDmqFullLoadTilingData'` | kernel 侧不手写 struct，依赖编译系统自动生成 |
| 多个 `REGISTER_TILING_DATA_CLASS` 映射同一 struct | 自动生成的 `_tiling_data.h` 包含多份 struct 定义 | 只保留一个默认注册 |
| `reinterpret_cast` 从 `__gm__` 指针 cast | ccec 不允许跨地址空间 cast | 使用 `GET_TILING_DATA_WITH_STRUCT` 宏 |

### SEGV（Segmentation Fault，exit code 139）

**本次遇到两次，均非独立问题，是其他错误的连锁反应：**

**第一次：161001 后继续执行导致 SEGV**

- **现象**：cannsim 运行时先报 161001，随后 SEGV
- **原因**：`GetWorkspaceSize` 返回 161001 失败，但测试代码未提前 return，继续调用 `aclnnRmsNormSDynamicMxQuant` 时传入了无效的 `executor`（nullptr）
- **解决**：测试代码在 `GetWorkspaceSize` 失败后立即 return。根因是 161001（见上文）

**第二次：.so 文件混用导致 SEGV**

- **现象**：运行时报 `error while loading shared libraries: libophost_nn.so: cannot open`，随后 SEGV
- **原因**：错误地将 `libophost_nn.so`（build 中间产物）复制为 `libcust_opsproto_rt2.0.so`。该文件的 SONAME 是 `libophost_nn.so`，运行时动态链接器按 SONAME 查找依赖，找不到 `libophost_nn.so` 就崩溃
- **解决**：三个库各有对应的 build 产物，不能混用：

| 安装目标 | 正确的 build 产物 | 用途 |
|---------|-----------------|------|
| `libcust_opsproto_rt2.0.so` | `build/libcust_opsproto_rt2.0.so` | proto（InferShape/InferDataType） |
| `libcust_opmaster_rt2.0.so` | `build/libcust_opmaster_rt2.0.so` | tiling |
| `libcust_opapi.so` | `build/libcust_opapi.so` | aclnn 接口 |

`libophost_nn.so` 是 host 编译的中间产物，**不直接用于安装**。

**排查方法**：`readelf -d xxx.so | grep SONAME` 确认 SONAME 与文件名一致。
