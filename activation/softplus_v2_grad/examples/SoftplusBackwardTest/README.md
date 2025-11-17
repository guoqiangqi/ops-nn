# 概述

通过pybind调用的方式调用SoftplusBackward算子。

# 目录结构介绍

```sh
SoftplusBackwardTest/      
|-- common     
|   -- pytorch_npu_helper.hpp       // 自定义算子调用和下发框架
|-- extension
|   -- custom_op.cpp
|-- get_time.py
|-- init_pybind.sh                 // pybind相关依赖安装脚本
|-- run.sh                         // 执行脚本
|-- setup.py                       // 编译文件
|-- test_op.py                     // 测试主文件 
```

# 环境安装

编译运行此样例前安装pybind所需的依赖：

```
bash init_pybind.sh
```

# 运行样例算子

  **请确保已根据算子包编译部署步骤完成本算子的编译部署动作。**

  - 进入样例代码所在路径

```bash
cd ${git_clone_path}/ops-nn/activation/softplus_v2_grad/examples/SoftplusBackwardTest
```

  - 精度与性能测试

    ```bash
    bash run.sh 1
    ```

# 更新说明

| 时间       | 更新事项     |
| ---------- | ------------ |
| 2025/11/13 | 新增本readme |