# AfcV475102 @ MC62：服务器 A 编译，服务器 B 执行

这套脚本沿用 FusedConv2d 的单算子路径：ops-nn 构建算子包，ATC 读取
`singleop.json` 生成离线单算子 OM，再用 `aclopLoad + aclopExecuteV2` 在 5102 上执行。
不经过 ONNX parser，也不要求服务器 B 安装 AFC 算子包。

## 服务器 A

服务器 A 是 x86_64，需要 CANN toolkit、ATC、CMake、Python 3 和 NumPy；不需要
AArch64 交叉编译器。先检出本分支并指定真实 CANN 路径：

```bash
git clone git@gitcode.com:pan-boyi/ops-nn.git ops-nn-afc
cd ops-nn-afc
git switch codex/afc-v47-5102

export CANN_ROOT=/home/p84341448/Ascend-52/cann-9.2.0
# 可选；脚本会优先寻找当前 Conda 环境和带 NumPy 的常见 Python 环境
export PYTHON_BIN=/root/miniconda3/envs/py39/bin/python
bash quant/afc_v47_5102/examples/5102/server_a_build_deploy.sh
```

脚本分成九步，分别执行环境检查、MC62 私有 CANN view、数据生成、ops-nn package
构建（其中包含 MC62 kernel）、本地安装、JSON→OM、bundle、scp 和远端执行。关键产物默认在：

```text
output/afc_v47_5102_deploy_out/
├── case/singleop.json
├── case/input_*.bin
├── case/reference_out.bin
├── model/*.om
├── bundle/
└── afc_v47_5102_mc62_bundle.tar.gz
```

只做到 OM/bundle，不连接 B：

```bash
DEPLOY_TO_B=0 bash quant/afc_v47_5102/examples/5102/server_a_build_deploy.sh
```

若服务器 A 的 CANN 已原生支持 `MC62CM12AA`，可设 `USE_CANN_OVERLAY=0`。默认私有 view
只补平台描述和 `m510` AscendC interface，不修改系统 CANN。

## 服务器 B

默认目标已写入脚本：`root@7.207.180.95:/root/afc_v47_5102`。密码不进仓：

```bash
read -s -p 'server B password: ' AFC_REMOTE_PASSWORD
export AFC_REMOTE_PASSWORD
export SERVER_B_CANN_ENV=/usr/local/Ascend/cann/set_env.sh  # 按实际路径修改
bash quant/afc_v47_5102/examples/5102/server_a_build_deploy.sh
```

设置密码时服务器 A 需要 `sshpass`；不设置时使用 SSH key 或由 `ssh/scp` 交互询问密码。
可用 `SERVER_B_HOST`、`SERVER_B_USER`、`SERVER_B_PORT`、`SERVER_B_DIR`、
`SERVER_B_DEVICE` 覆盖默认值。

手工拷贝 bundle 后，也可在 B 上直接运行：

```bash
tar -xzf afc_v47_5102_mc62_bundle.tar.gz
CANN_ENV=/path/to/cann/set_env.sh bash bundle/run.sh
```

B 只需要 CANN runtime 和 Python 3。runner 不依赖 NumPy、torch、EasyASC、编译器或 AFC OPP。

## JSON、OM 和执行 ABI

默认用例为 `K=4096, M=256, A8W2, KG=4`：

- `qwp`: `uint8[16,16384]`
- `xd8`: `int8[128,1024]`
- `sT`, `loT`: `float16[128,256]`
- `xs`: `float32[128,8]`
- `out`: `float32[1,256]`
- 属性：`nch=4, ntile=4, ngrp=1`

`generate_case.py` 同时产生输入、golden、`case.json` 和 `singleop.json`，执行端也从
`case.json` 取 shape、dtype 和属性，避免 OM 与 runtime 参数不一致导致 `100024 /
MatchOpModel fail`。默认相对误差阈值为 `6e-3`。

如 ATC 失败，先看 `output/afc_v47_5102_deploy_out/atc.log`；脚本会保留真实退出码并打印最后
200 行。若失败发生在 package build，则检查 `package_build.log`。脚本还会显式确认
MC62 `.o`、kernel metadata 和本次新生成的 `.run` 包均存在，避免构建脚本吞掉内部错误后
继续执行。
