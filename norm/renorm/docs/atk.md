# 环境配置
## 1. 环境信息
Host remote-server-241
  HostName 192.168.13.241
  Port 22
  User npu_user1
  ServerAliveInterval 60
  ServerAliveCountMax 3


## 2. 环境变量配置
```bash
conda activate rrh
source /home/npu_user1/r00858213/zhengbao/0625/cann/set_env.sh
export ASCEND_CUSTOM_OPP_PATH=/home/npu_user1/r00858213/zhengbao/0625/cann/opp
cd /home/npu_user1/r00858213/code/ops-nn
```

## 3. 编译命令
```bash
bash build.sh --pkg --soc=ascend950 --ops=renorm
```

## 3. 说明
1. 本地修改之后，会立刻同步到环境上，不需要手动同步。
<!-- 2. 同一个问题，修改超过三次未解决，需要把问题暴露出来，和我一起讨论。-->

## 4. ATK
1. 在远程环境/home/npu_user1/r00858213/test/renorm目录下，运行ATK。
2. 先运行整体命令：atk task -c result/aclnnRenorm/json/all_aclnnRenorm.json -n nodes.yaml -p gdd_exec_aclnnRenorm.py -e 100
3. 如果整体运行存在用例失败情况，找到精度失败用例，使用atk task -c result/aclnnRenorm/json/all_aclnnRenorm.json -n nodes.yaml -p gdd_exec_aclnnRenorm.py -wl [用例id] --save_data input --save_data output，单独跑失败用例，并且保存结果。
4. 修改D:\code\renorm\test-atk.py脚本，使用atk验证失败用例的输入输出数据。找到错误的位置，再代码中添加对应的日志，使用atk验证，读取打屏数据(如果重定向到文件，会出现日志部分丢失问题)，分析数据和标杆对应位置结果进行比较，找到错误代码并修改验证。
5. ATK单个任务三分钟跑不完就停掉重新跑

