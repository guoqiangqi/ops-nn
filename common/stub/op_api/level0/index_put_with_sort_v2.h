/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file index_put_with_sort_v2.h
 * \brief
 */
#ifndef PTA_NPU_OP_API_INC_LEVEL0_OP_INDEX_PUT_WITH_SORT_V2_OP_H_
#define PTA_NPU_OP_API_INC_LEVEL0_OP_INDEX_PUT_WITH_SORT_V2_OP_H_

#include "opdev/op_executor.h"

namespace l0op {
const aclTensor *IndexPutWithSortV2(const aclTensor *self, const aclTensor *linearIndex, const aclTensor *posIdx,
                                    const aclTensor *values, const aclIntArray* indexed_sizes, const bool accumulate, 
                                    aclTensor *out, aclOpExecutor *executor);

}
#endif // PTA_NPU_OP_API_INC_LEVEL0_OP_INDEX_PUT_WITH_SORT_V2_OP_H_

