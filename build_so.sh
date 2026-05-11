#!/bin/bash

bash build.sh --opapi --soc=ascend950

rm /home/developer/Ascend/cann-9.0.0/x86_64-linux/lib64/libopapi_nn.so

cp build/libopapi_nn.so /home/developer/Ascend/cann-9.0.0/x86_64-linux/lib64/libopapi_nn.so

