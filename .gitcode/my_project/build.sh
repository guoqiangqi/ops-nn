#!/bin/bash
# 1. 编译源文件，生成目标文件 (.o)
#sleep 1000000s
/tmp/codearts/nextbuild/remote_proxy gcc -c src/main.c -I include -o main.o

# 2. 链接目标文件，生成最终可执行文件
/tmp/codearts/nextbuild/remote_proxy gcc main.o -o hello