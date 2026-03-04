/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FIXPIPE_PLATFORM_ADAPTER_H
#define FIXPIPE_PLATFORM_ADAPTER_H

#include <string>
#include <atomic>
#include "platform/platform_info.h"
#include "platform/platform_info_def.h"
#include "platform/platform_infos_def.h"
#include "platform/soc_spec.h"

namespace ge {
namespace fixpipe {

class PlatformAdapter {
 public:
  static PlatformAdapter& Instance();
  
  NpuArch GetNpuArch() const;
  std::string GetSocVersion() const;
  
  Status Initialize();
  Status Finalize();

 private:
  PlatformAdapter();
  ~PlatformAdapter();
  
  fe::PlatFormInfos platform_infos_;
  fe::OptionalInfos optional_infos_;
  bool initialized_;
  NpuArch npu_arch_;
};

} // namespace fixpipe
} // namespace ge

#endif
