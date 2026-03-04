/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fixpipe/fixpipe_platform_adapter.h"
#include "common/inc/error_util.h"

namespace ge {
namespace fixpipe {

PlatformAdapter& PlatformAdapter::Instance() {
  static PlatformAdapter instance;
  return instance;
}

PlatformAdapter::PlatformAdapter() : initialized_(false), npu_arch_(NpuArch::DAVDAV_RESV) {}

PlatformAdapter::~PlatformAdapter() {
  Finalize();
}

Status PlatformAdapter::Initialize() {
  if (initialized_) {
    return ge::SUCCESS;
  }
  
  if (fe::PlatformInfoManager::Instance().InitializePlatformInfo() != 0) {
    return ge::FAILED;
  }
  
  if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(
          platform_infos_, optional_infos_) != 0) {
    return ge::FAILED;
  }
  
  std::string soc_version = optional_infos_.GetSocVersion();
  std::string arch_str;
  if (platform_infos_.GetPlatformRes("SoCInfo", "NpuArch", arch_str)) {
    npu_arch_ = static_cast<NpuArch>(std::stoi(arch_str));
    OPS_LOG_I("Fixpipe", "NpuArch: %d", static_cast<int>(npu_arch_));
  }
  
  initialized_ = true;
  return ge::SUCCESS;
}

Status PlatformAdapter::Finalize() {
  if (!initialized_) {
    return ge::SUCCESS;
  }
  
  fe::PlatformInfoManager::Instance().Finalize();
  initialized_ = false;
  return ge::SUCCESS;
}

NpuArch PlatformAdapter::GetNpuArch() const {
  return npu_arch_;
}

std::string PlatformAdapter::GetSocVersion() const {
  return optional_infos_.GetSocVersion();
}

} // namespace fixpipe
} // namespace ge
