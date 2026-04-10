/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "register/op_impl_registry.h"
#include "infer_shape_context_faker.h"
#include "../../../op_graph/unsorted_segemnt_min_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"

class unsorted_segment_min_infershape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "unsorted_segment_min_infershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "unsorted_segment_min_infershape TearDown" << std::endl;
    }
};

TEST_F(unsorted_segment_min_infershape, unsorted_segment_min_infershape_950_fp32_int32_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("UnsortedSegmentMin")->infer_shape;

    gert::Shape input_shape_x = {6, 3};
    gert::Shape input_shape_segment_ids = {6};
    gert::Shape input_shape_num_segments = {1};
    gert::Shape output_shape_y = {2, 3};

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(3, 1)
                    .IrInstanceNum({1, 1, 1})
                    .InputShapes({&input_shape_x, &input_shape_segment_ids, &input_shape_num_segments})
                    .OutputShapes({&output_shape_y})
                    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();
    
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(unsorted_segment_min_infershape, unsorted_segment_min_infershape_fp16_int32_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("UnsortedSegmentMin")->infer_shape;

    gert::Shape input_shape_x = {6, 3};
    gert::Shape input_shape_segment_ids = {6};
    gert::Shape input_shape_num_segments = {1};
    gert::Shape output_shape_y = {2, 3};

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(3, 1)
                    .IrInstanceNum({1, 1, 1})
                    .InputShapes({&input_shape_x, &input_shape_segment_ids, &input_shape_num_segments})
                    .OutputShapes({&output_shape_y})
                    .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();
    
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(unsorted_segment_min_infershape, unsorted_segment_min_infershape_int32_int32_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("UnsortedSegmentMin")->infer_shape;

    gert::Shape input_shape_x = {6, 3};
    gert::Shape input_shape_segment_ids = {6};
    gert::Shape input_shape_num_segments = {1};
    gert::Shape output_shape_y = {2, 3};

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(3, 1)
                    .IrInstanceNum({1, 1, 1})
                    .InputShapes({&input_shape_x, &input_shape_segment_ids, &input_shape_num_segments})
                    .OutputShapes({&output_shape_y})
                    .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();
    
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(unsorted_segment_min_infershape, unsorted_segment_min_infershape_fp32_int64_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("UnsortedSegmentMin")->infer_shape;

    gert::Shape input_shape_x = {6, 3};
    gert::Shape input_shape_segment_ids = {6};
    gert::Shape input_shape_num_segments = {1};
    gert::Shape output_shape_y = {2, 3};

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(3, 1)
                    .IrInstanceNum({1, 1, 1})
                    .InputShapes({&input_shape_x, &input_shape_segment_ids, &input_shape_num_segments})
                    .OutputShapes({&output_shape_y})
                    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();
    
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(unsorted_segment_min_infershape, unsorted_segment_min_infershape_3d_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("UnsortedSegmentMin")->infer_shape;

    gert::Shape input_shape_x = {8, 4, 3};
    gert::Shape input_shape_segment_ids = {8};
    gert::Shape input_shape_num_segments = {1};
    gert::Shape output_shape_y = {3, 4, 3};

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(3, 1)
                    .IrInstanceNum({1, 1, 1})
                    .InputShapes({&input_shape_x, &input_shape_segment_ids, &input_shape_num_segments})
                    .OutputShapes({&output_shape_y})
                    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();
    
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(unsorted_segment_min_infershape, unsorted_segment_min_infershape_2d_segment_ids_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("UnsortedSegmentMin")->infer_shape;

    gert::Shape input_shape_x = {6, 8, 3};
    gert::Shape input_shape_segment_ids = {6, 2};
    gert::Shape input_shape_num_segments = {1};
    gert::Shape output_shape_y = {3, 3};

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(3, 1)
                    .IrInstanceNum({1, 1, 1})
                    .InputShapes({&input_shape_x, &input_shape_segment_ids, &input_shape_num_segments})
                    .OutputShapes({&output_shape_y})
                    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();
    
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(unsorted_segment_min_infershape, unsorted_segment_min_infershape_bf16_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("UnsortedSegmentMin")->infer_shape;

    gert::Shape input_shape_x = {6, 3};
    gert::Shape input_shape_segment_ids = {6};
    gert::Shape input_shape_num_segments = {1};
    gert::Shape output_shape_y = {2, 3};

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(3, 1)
                    .IrInstanceNum({1, 1, 1})
                    .InputShapes({&input_shape_x, &input_shape_segment_ids, &input_shape_num_segments})
                    .OutputShapes({&output_shape_y})
                    .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();
    
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(unsorted_segment_min_infershape, unsorted_segment_min_infershape_uint32_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("UnsortedSegmentMin")->infer_shape;

    gert::Shape input_shape_x = {6, 3};
    gert::Shape input_shape_segment_ids = {6};
    gert::Shape input_shape_num_segments = {1};
    gert::Shape output_shape_y = {2, 3};

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(3, 1)
                    .IrInstanceNum({1, 1, 1})
                    .InputShapes({&input_shape_x, &input_shape_segment_ids, &input_shape_num_segments})
                    .OutputShapes({&output_shape_y})
                    .NodeInputTd(0, ge::DT_UINT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_UINT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();
    
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(unsorted_segment_min_infershape, unsorted_segment_min_infershape_uint64_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("UnsortedSegmentMin")->infer_shape;

    gert::Shape input_shape_x = {6, 3};
    gert::Shape input_shape_segment_ids = {6};
    gert::Shape input_shape_num_segments = {1};
    gert::Shape output_shape_y = {2, 3};

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(3, 1)
                    .IrInstanceNum({1, 1, 1})
                    .InputShapes({&input_shape_x, &input_shape_segment_ids, &input_shape_num_segments})
                    .OutputShapes({&output_shape_y})
                    .NodeInputTd(0, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();
    
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}