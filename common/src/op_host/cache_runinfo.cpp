/**	 
  * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.	 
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

#include "cache_runinfo.h"

using namespace std;
using namespace gert;

namespace optiling {
const int MAX_TILING_DATA_SIZE = 64 * 1024;

CacheTilingContext::CacheTilingContext() {}

CacheTilingContext::~CacheTilingContext() {}

bool CacheTilingContext::Save(TilingContext& context)
{
    tilingKey = context.GetTilingKey();
    numBlocks = context.GetBlockDim();
    atomicCleanFlag = context.NeedAtomic();
    tilingCond = context.GetTilingCond();
    workspaceNum = context.GetWorkspaceNum();

    const TilingData* td = context.GetRawTilingData();
    if (!td) {
        return false;
    }
    int64_t size = td->GetDataSize();
    if (size > MAX_TILING_DATA_SIZE) {
        return false;
    }
    const void* ptr = td->GetData();
    if (!ptr) {
        return false;
    }
    tilingData = std::shared_ptr<char>(new (std::nothrow) char[size], default_delete<char[]>());
    if (!tilingData) {
        return false;
    }
    if (memcpy_s(tilingData.get(), size, ptr, size) != EOK) {
        return false;
    }
    tilingDataSize = size;

    if (workspaceNum > 0) {
        workspace = std::shared_ptr<size_t>(new (std::nothrow) size_t[workspaceNum], default_delete<size_t[]>());
        if (!workspace) {
            return false;
        }
        size_t* ge_workspace = context.GetWorkspaceSizes(workspaceNum);
        if (!ge_workspace) {
            return false;
        }
        if (memcpy_s(workspace.get(), workspaceNum * sizeof(size_t), ge_workspace, workspaceNum * sizeof(size_t)) !=
            EOK) {
            return false;
        }
    }
    return true;
}

bool CacheTilingContext::Load(TilingContext& context) const
{
    context.SetTilingKey(tilingKey);
    context.SetBlockDim(numBlocks);
    context.SetNeedAtomic(atomicCleanFlag);
    context.SetTilingCond(tilingCond);

    TilingData* td = context.GetRawTilingData();
    if (!td) {
        return false;
    }
    void* ptr = td->GetData();
    if (!ptr) {
        return false;
    }
    int64_t cap = td->GetCapacity();
    if (memcpy_s(ptr, cap, tilingData.get(), tilingDataSize) != EOK) {
        return false;
    }
    td->SetDataSize(tilingDataSize);
    if (workspaceNum > 0) {
        size_t* ge_workspace = context.GetWorkspaceSizes(workspaceNum);
        if (!ge_workspace) {
            return false;
        }
        if (memcpy_s(ge_workspace, workspaceNum * sizeof(size_t), workspace.get(), workspaceNum * sizeof(size_t)) !=
            EOK) {
            return false;
        }
    }
    return true;
}

CacheTilingContext& CacheTilingContext::operator=(const CacheTilingContext& rhs)
{
    tilingKey = rhs.tilingKey;
    numBlocks = rhs.numBlocks;
    atomicCleanFlag = rhs.atomicCleanFlag;
    tilingCond = rhs.tilingCond;
    tilingDataSize = rhs.tilingDataSize;
    tilingData = rhs.tilingData;
    workspaceNum = rhs.workspaceNum;
    workspace = rhs.workspace;
    return *this;
}

CacheTilingContext::CacheTilingContext(const CacheTilingContext& rhs)
{
    tilingKey = rhs.tilingKey;
    numBlocks = rhs.numBlocks;
    atomicCleanFlag = rhs.atomicCleanFlag;
    tilingCond = rhs.tilingCond;
    tilingDataSize = rhs.tilingDataSize;
    tilingData = rhs.tilingData;
    workspaceNum = rhs.workspaceNum;
    workspace = rhs.workspace;
}
} // namespace optiling
