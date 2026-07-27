## 开发环境950
1. linux机器，192.168.13.241 用户名：npu_user1，密码：KEueOcOerriTg61y
2. conda 环境 rrh，环境变量：`source /home/npu_user1/r00858213/zhengbao/0625/cann/set_env.sh`

## 开发环境910B
1. HostName 121.37.53.41
  Port 10001
  User root
  IdentityFile ~/.ssh/id_ed25519
  ServerAliveInterval 60
  ServerAliveCountMax 3
  密码： "A#E(8eKqj4"
2. conda 环境 rrh，环境变量：`source /home/npu_user1/r00858213/zhengbao/0625/cann/set_env.sh`

## 任务
1. 任务：在950机器上验证renorm算子性能，先验证D:\code\ops-nn\norm\renorm\tests\perf_renorm.py脚本中case性能，通过后nnnn再泛化验证各种shape场景性能。
2. 性能不通过时，可以再910b机器上运行renorm算子，打开日志，后查看tilingKey信息
export ASCEND_SLOG_PRINT_TO_STDOUT=1
export ASCEND_GLOBAL_LOG_LEVEL=0
3. 找到tilingKey后再D:\code\kernel_meta_Renorm_95ac5fad1a3f15e6199dc2819a15b1a8_high_performance\kernel_meta\Renorm_95ac5fad1a3f15e6199dc2819a15b1a8_high_performance目录下可以看到cce代码实现，也可以在D:\code\canndev\ops\built-in\op_tiling\reduce_tiling_v3.cc中查看tiling策略。
4. 优先保证950算子和910b A2老算子机器tiling策略一致、kernel实现一致。
5. 修改后先调精度，调完之后再验证性能
6. 每次输出分步执行，不要导致输出过长模型挂掉
7. 每次压缩上下文后重新加载此md文件，避免因为压缩导致上下文丢失。