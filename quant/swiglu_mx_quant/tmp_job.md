# 临时工作流程定义

**重要**：在此文件中追加记录每一步的错误原因，修改方案，修改文件清单

## 精度验证

### 步骤一 执行以下命令来验证精度：
``` bash
source /mnt/workspace/cheng-ziyang2/Ascend/cann/set_env.sh && cd /mnt/workspace/cheng-ziyang2/code/opstest/tbetoolkits && bash run.sh swiglu_mx_quant.csv -s=false -d=true -c=false -b=false --pc=1 --overflow-mode=1 --no-memory-check --1982model=esl -t=swiglu_mx_quant_test0 --seed=1234
```

### 步骤二 若存在精度问题则定位代码原因：
**注意**：遵守以下原则：1、golden是正确的，不要尝试修改golden；2、修改范围仅限 //mnt/workspace/cheng-ziyang2/code/ops-nn/quant/swiglu_mx_quant 算子路径下的文件，不要修改其它文件；

### 步骤三 确认代码

**注意**:
1、如果修改的文件位于op_kernel/arch35目录下，则直接将修改的文件复制到 CANN 包的算子代码目录下，不需要重新编译。
例：
``` bash
# 修改了swiglu_mx_quant_swiglu_vf.h文件，则：
chmod -R 755 /mnt/workspace/cheng-ziyang2/Ascend && cp quant/swiglu_mx_quant/op_kernel/arch35/swiglu_mx_quant_swiglu_vf.h /mnt/workspace/cheng-ziyang2/Ascend/cann-9.0.0/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/swiglu_mx_quant/arch35/
```

2、如果修改的文件不在op_kernel/arch35目录下，则重新编译、安装
``` bash
cd //mnt/workspace/cheng-ziyang2/code/ops-nn && bash build.sh --soc=ascend950 --jit
# 编译完成后
cd //mnt/workspace/cheng-ziyang2/code/ops-nn/build_out && ./cann-950-ops-nn_9.0.0_linux-aarch64.run --full --quiet --nox11 --install-path=/mnt/workspace/cheng-ziyang2/Ascend
# ops-nn包安装完成后
cd /mnt/workspace/cheng-ziyang2/pkg && ./Ascend-cann-toolkit_9.0.0_linux-aarch64.run --install --force --install-path=/mnt/workspace/cheng-ziyang2/Ascend
```

### 步骤四 循环执行步骤一验证

---
 ## 调试记录
swiglu_mx_quant_test
 Tiling Data Parsed Dict: (64, 0, 4, 0, 1, 0, 1, 0, 1, 0, 256, 0, 183, 0, 2, 0, 59, 0, 10, 0, 6, 0, 10, 0, 1, 0, 1, 0, 35, 0, 4, 0, 0, 0, 32, 0, 298, 0, 596, 0, 183, 0, 1, 0, 10, 0, 1, 0, 10, 0, 1, 0, 42, 0, 1830, 0, 1300, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1088421888, 1071242019, 1065353216, 0, 0, 0, 0, 0, 0, 0)