#!/bin/bash

bash build.sh --ophost --soc=ascend950

rm /home/developer/Ascend/cann-9.0.0/opp/built-in/op_impl/ai_core/tbe/op_host/lib/linux/x86_64/libophost_nn.so

cp build/libophost_nn.so /home/developer/Ascend/cann-9.0.0/opp/built-in/op_impl/ai_core/tbe/op_host/lib/linux/x86_64/libophost_nn.so
