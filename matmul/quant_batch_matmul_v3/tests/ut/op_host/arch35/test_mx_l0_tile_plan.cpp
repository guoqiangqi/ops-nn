/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <cstddef>

#include "matmul/quant_batch_matmul_v3/op_host/op_tiling/arch35/mx_l0_tile_plan.h"
#include "matmul/quant_batch_matmul_v3/op_host/op_tiling/arch35/mx_l1_three_buffer_plan.h"
TEST(MxL0TilePlan, SelectsMOrNAndRespectsResources) {
    using optiling::SelectMxL0TilePlan;
    auto choose=[](unsigned m,unsigned n,unsigned k,bool ta=false,bool tb=true) {
        return SelectMxL0TilePlan(m,n,k,65536,65536,262144,ta,tb);
    };
    auto p=choose(128,128,256); ASSERT_TRUE(p.madM==128 && p.madN==128 && p.madK==128);
    p=choose(256,256,256); ASSERT_TRUE(p.madM==256 && p.madN==128 && p.madK==128);
    p=choose(256,144,256); ASSERT_TRUE(p.madM==128 && p.madN==144 && p.madK==128);
    p=choose(256,256,64); ASSERT_TRUE(p.madK==64);
    ASSERT_TRUE(choose(0,128,256).madM==0);
    ASSERT_TRUE(choose(512,512,256).madM==0);
    ASSERT_TRUE(choose(256,256,63).madM==0);
    ASSERT_TRUE(SelectMxL0TilePlan(256,256,256,1024,1024,262144,false,true).madM==0);
    unsigned count=0,splitM=0,splitN=0;
    for(bool ta:{false,true}) for(bool tb:{false,true})
    for(unsigned m=16;m<=512;m+=16) for(unsigned n=16;n<=512;n+=16)
    for(unsigned k:{64,128,192,256,384,512,768,1024}) {
        p=choose(m,n,k,ta,tb); if(!p.madM) {ASSERT_TRUE(!p.madN && !p.madK);continue;}
        ++count; splitM+=p.madM<m; splitN+=p.madN<n;
        ASSERT_TRUE(m%p.madM==0 && n%p.madN==0 && k%p.madK==0);
        ASSERT_TRUE((m/p.madM)*(n/p.madN)<=2);
        ASSERT_TRUE(p.madM*p.madN*4<=131072);
        ASSERT_TRUE(p.madM*p.madK<=32768 && p.madN*p.madK<=32768);
        ASSERT_TRUE(p.madM%(ta?32:16)==0 && p.madN%(tb?16:32)==0);
        ASSERT_TRUE(p.madK%64==0);
    }
    uint64_t sk=6144;
    ASSERT_TRUE(optiling::TryComputeMxThreeBufferScaleKL1(524288,256,256,256,6144,sk) && sk==4096);
    ASSERT_TRUE(count>0 && splitM>0 && splitN>0);

}
