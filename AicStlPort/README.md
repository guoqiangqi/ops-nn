# AicStlPort — aicore_stl_detect 纯 device 环境移植包

将 CANN 包自带的 `diagnose -r aicore_stl_detect`（AICore STL SDC 压测）移植到**无 host、无完整 CANN、不可编译**的纯 device 环境执行。
本工程完全独立：脱离 asys/Python，仅以一个独立可执行 + 200MB 依赖闭包运行，不依赖仓库内任何其它工程。

**已在 Ascend950PR + CANN 9.3.0 + driver 25.7.rc1.10 环境端到端实测（3 轮 PASS，单轮 ~23s）。**

---

## 1. 原理：STL 用例调用链

```
diagnose -r aicore_stl_detect -d=N        ← asys.py, 纯 Python 包装(root/芯片过滤/表格输出)
└─ AmlAicoreStlDetect(device_id)          ★ 唯一实质入口, C 接口 int(int), 本工程直接调用
   │  libaml_aicore_stl.so                 [入口层]
   ├─ aclInit / CreateContext / CreateStream
   ├─ aclrtGetSocName → dladdr 定位子目录 ascend950_aicore_stl/
   ├─ dlopen libaml_stl_ascend950.so       [平台层: 算子注册表 StlOpEntry{name,MakeOpDesc,Launch}]
   │   └─ dlopen libaml_stl_kernel_ascend950.so  [kernel层: 源码仓 ops/*.o 链接产物,
   │        11 个 kernel 二进制内嵌于 .aicore_binary 段, launcher 为 AmlStlLaunch*]
   ├─ 数据生成: 固定值 GenStlTensorHostData / mx.bin(mxfp4/8 输入原始字节)
   ├─ 每 op × 1000 loops:
   │   ├─ H2D 拷贝
   │   ├─ AmlStlLaunch*: aclrtBinaryLoadFromData → GetFunctionByEntry
   │   │                  → aclrtLaunchKernelWithHostArgs   (kernel 直调, 无需 opp/GE/ATC)
   │   └─ aclnnPrecisionCompareV2(libopapi_oam.so)  结果比对
   │       └─ AiCpu 算子: 设备侧预装库 CheckKernelSupported(21001)
   │           → 从 host 上传 libcpu_kernels_v1.0.1.so → AiCpu RunCpuKernel
   └─ 返回 0 / 错误码
```

单轮实测执行内容（950PR，~23s）：
- **AIC 组 3 算子**（blockDim 28）：aic_cube_covery / aic_cube_mxfp4_covery / aic_cube_mxfp8_covery
- **AIV 组 7 算子**（blockDim 56）：aiv_ub_covery、aiv_nddma_covery、simt_atomG/atomS_covery_fp16/fp32、simt_instr_overload
- 每算子 1000 loops，逐算子 verdict 汇总

## 2. 目录说明

| 文件 | 说明 |
|---|---|
| `src/stl_standalone.cpp` | 独立可执行源码（16KB 产物；纯 dlopen，不链接任何 CANN 库，不需 CANN 头文件） |
| `make_bundle.sh` | **在跳板机执行**：从本机 CANN 包组装最小 bundle 到 `./bundle/` |
| `bundle/` | 组装产物（~205MB，已 .gitignore），即迁移单位 |
| `bundle/run.sh` | 目标环境启动脚本（随 bundle 一起拷走） |
| `demo_addop/` | AscendC Add 对照 demo（最简 SIMD kernel 直调），用于目标机环境断层扫描，详见其 README |

## 3. 迁移步骤

**名词**：device 环境 = 需迁移并执行 STL 的目标机器（纯 device，无 host）；跳板机 = 与目标机器兼容、带 host、装有完整 CANN 的打包机；本机 = 仅开发脚本与验证的机器。

### 3.1 跳板机上组装（主流程）

跳板机已装与 device 环境兼容的完整 CANN 时，两步完成：

```bash
# 1. 将本工程拷到跳板机（任一方式）
git clone -b aclnn_test https://gitcode.com/cheng-ziyang2/ops-nn.git
#   或从开发机直接 scp: scp -r <开发机>/ops-nn/AicStlPort user@<跳板机>:~/

# 2. 定位 CANN 安装根目录（含 aarch64-linux/ 或 x86_64-linux/ 的那一层），组装
cd ~/ops-nn/AicStlPort
./make_bundle.sh /usr/local/Ascend/ascend-toolkit/latest    # 按实际安装路径
```

跳板机架构与 CANN 包架构一致时（如 aarch64 主机 + aarch64 CANN），脚本自动用**原生 g++** 编译（glibc 兼容性最佳），
无需任何交叉工具；架构不一致时才走交叉编译链（`CXX` 环境变量 > 系统 `aarch64-linux-gnu-g++` > CANN 自带 `tools/hcc`）。

**架构必须匹配**：`CANN_ROOT` 的 arch（`x86_64-linux/` 或 `aarch64-linux/`）必须与 device 环境 `uname -m` 一致
（aarch64 目标须用 aarch64 CANN 包；本机 cann-9.3.0 为 x86_64，仅供脚本开发验证）。

**无 aarch64 跳板机时的替代**（在 x86 机器上自行准备 aarch64 CANN 目录）：
```bash
# 方式A: run 包免安装解压（注意必须加 --noexec，否则内嵌安装器会报
#        "Scene is neither install nor devel, full, uninstall, upgrade"）
./Ascend-cann-toolkit_9.3.0_linux-aarch64.run --noexec --extract=/home/user/aarch64_cann
# 方式B: rsync 任一台装有同版本 CANN 的 aarch64 主机的整个 CANN 目录
```
注意：toolkit 大包为 combo 组合包（内含 cann-npu-runtime / cann-oam-tools 等 30+ 子 run），
`--extract` 只解开子包不展开内容，如需从子包取文件，对子 run 再次 `--noexec --extract`。
架构无关件（mx.bin、libcpu_kernels_v1.0.1.so、内嵌 kernel）两种架构包内容一致。

- **版本配套**：bundle 内 CANN 运行时须与目标环境驱动/固件版本兼容（TsdClient 有 client/server 版本校验）。

### 3.2 打包传输

```bash
cd ~/ops-nn/AicStlPort
tar czf stl_port.tar.gz bundle/
# scp / u盘 / obc 等任意方式拷到目标环境, 如 /root/stl_port/
```

### 3.3 目标环境执行

目标环境前置条件（一般已满足）：
- 驱动已装：`/dev/davinci0`、`/dev/davinci_manager` 存在，`/usr/local/Ascend/driver/lib64` 存在
- 设备侧 daemon/固件/aicpu 预装库在位
- root 用户执行；`$HOME` 可写（plog 日志落 `~/ascend/log/`）

```bash
cd /root/stl_port
tar zxf stl_port.tar.gz
cd bundle
./run.sh 0            # 单卡检测, 参数=device_id
echo $?               # 0=PASS
```

`run.sh` 内三个环境变量是唯一外部依赖（脚本已自动设置）：
```bash
ASCEND_HOME_PATH=$BUNDLE          # 供运行时读 data/platform_config 等
ASCEND_OPP_PATH=$BUNDLE/opp       # 供 PrecisionCompare 查找 AiCpu kernel
LD_LIBRARY_PATH=$BUNDLE/lib:<驱动lib64 及 common/driver 子目录>
```
若目标环境驱动库不在 `/usr/local/Ascend/driver/lib64`，改 `run.sh` 顶部 `DRIVER_LIB` 即可。

## 4. 执行与判读

| 项 | 说明 |
|---|---|
| 单卡 | `./run.sh <device_id>`，阻塞 ~23s |
| 指定分组 | `./run.sh <device_id> <group>`：`aic` / `aiv` / `mix` / `all`（默认）/ 逗号组合（如 `aic,aiv` 跳过 mix）。分组入口为 `AmlAicoreStl::AmlAicoreStlDetect{Aic,Aiv,Mix}(aclrtContext)`，壳程序复刻主入口流程后仅调指定组 |
| 多卡 | 逐卡 `./run.sh N`（串行）或多个终端并行，每卡一个进程 |
| 循环压测 | 外层循环即可：`for i in $(seq 100); do ./run.sh 0; done`；退出码语义（0=PASS / 非0=Warn）与 `diagnose -r aicore_stl_detect` 对齐，可直接嵌入任意压测/扫描流程 |
| 退出码 | **0 = PASS**；100007 = ACL 初始化失败（查 data/platform_config）；110000 = 算子执行失败（查 opp/aicpu 或设备侧）；2/3 = bundle 自身加载失败（LD_LIBRARY_PATH/文件缺失） |
| 明细日志 | `~/ascend/log/debug/plog/plog-<pid>*.log` 中 `AML` 模块：逐算子 `stl op ... verdict 0` / `total execution time`，组级 `stl group AIC/AIV detect end: N ops, status 0`；比对失败出现 `precision compare failed, possible hardware issues` 即疑似 SDC |
| 设备侧日志 | `~/ascend/log/run/device-<id>/` |
| 输出表 | 原 asys 的表格/`--output` 保存功能不在此入口中；结果以退出码 + plog 为准 |

## 5. 最小依赖清单（make_bundle.sh 自动组装，删除实验逐项验证）

| 组件 | 内容 | 大小 | 必需性 |
|---|---|---|---|
| `stl_standalone` | 独立可执行 | 16KB | 必需 |
| `lib/`（48 个 .so） | runtime/opapi/exe_graph/tsdclient/hccl 等实测加载闭包 | 173MB | 必需 |
| `tools/aml/lib64/aicore_stl/` | 3 个 AML .so + **mx.bin** | 1.2MB | 必需 |
| `data/platform_config/` | 73 个 SoC→芯片类型 ini | 1.2MB | 必需（缺失→100007） |
| `opp/.../aicpu_kernel/` | aicpu_kernel.json + libcpu_kernels_v1.0.1.so | 30MB | 必需（缺失→110000） |

实测可省略（原包中存在但不携带）：`ops/*.o`（kernel 已内嵌进 libaml_stl_kernel_ascend950.so，运行时不读盘）、`plugin/libascend_mix_test.so`、`swFeatureList.json`、`fusion_strategy/`、opp 其余全部（ai_core/tbe 等）。
驱动侧库（libascend_hal/libdsmi/libdcmi 等）由目标环境驱动包提供，不在 bundle 内。

## 6. 验证记录

- 环境：Ascend950PR（131GB HBM）+ CANN 9.3.0 (x86_64) + driver 25.7.rc1.10
- 方法：干净环境（`env -i` 仅 PATH/HOME + 4 个环境变量）下从 bundle 位置执行 `run.sh 0`
- 结果：3 轮 PASS（ret=0）；AIC 组 3 ops / 7402ms、AIV 组 7 ops / 15499ms、每 op 1000 loops、逐 op verdict 0
- 删除实验：去掉 `ops/*.o`+`plugin`+`swFeatureList`+opp 静态库 → PASS；去掉 `opp` → 110000；去掉 `platform_config` → 100007；去掉 `mx.bin` → 110000
